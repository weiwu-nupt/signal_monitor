"""Use the KU115 vendor FIFO reader for 4 MiB, header-stripped IQ frames."""
from collections import deque
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time

import numpy as np

from fpga_closed_loop import IQ_BYTES


CHANNEL_FILE = re.compile(r"ch(\d+)_file(\d+)\.bin")
BUNDLED_RECORDER = Path(__file__).resolve().parent.parent / "rec_fifo_128ch"
DEFAULT_BUNDLED_CAPTURE_MODE = 1
# This recorder waits up to one second for each 4 MiB SDK notification.
CAPTURE_QUIET_S = 1.25
CAPTURE_DRAIN_TIMEOUT_S = 10.0
# After a successful disable ACK and an idle writer, allow a small tail from
# the retired lanes. Continued traffic is a fault, not part of the new batch.
MAX_LATE_FILES_PER_LANE = 2


def recorder_runtime_dir(executable):
    """Accept the packaged root-level recorder and vendor SDK bin/ layouts."""
    directory = Path(executable).parent
    return directory.parent if directory.name == "bin" else directory


def validate_capture_environment(executable, scratch, sudo):
    if not sys.platform.startswith("linux"):
        raise OSError("XDMA 采集需要 Linux")
    if not Path(executable).is_file() or not os.access(executable, os.X_OK):
        raise OSError(f"采集程序不存在或不可执行：{executable}")
    if not Path(scratch).is_dir() or not os.access(scratch, os.W_OK | os.X_OK):
        raise OSError(f"临时 IQ 目录不可写：{scratch}")
    if any(char.isspace() for char in str(scratch)):
        raise ValueError("采集目录路径不能含空格")
    if shutil.which("stdbuf") is None or (sudo and shutil.which("sudo") is None):
        raise OSError("Linux 找不到 stdbuf 或配置要求的 sudo")


class XdmaCapture:
    def __init__(self, executable, directory, mode, sudo, cancelled):
        self.executable = Path(executable).resolve()
        self.directory = Path(directory)
        self.mode = mode
        self.sudo = sudo
        self.cancelled = cancelled
        self.process = None
        self.reader = None
        self.ready = threading.Event()
        self.log = deque(maxlen=8)
        self.startup_log = []
        self._high_water = {}

    def start(self):
        validate_capture_environment(self.executable, self.directory, self.sudo)
        kit = recorder_runtime_dir(self.executable)
        libraries = str(kit / "lib")
        existing = os.environ.get("LD_LIBRARY_PATH")
        if existing:
            libraries += os.pathsep + existing
        prefix = ["sudo", "-n"] if self.sudo else []
        cmd = [*prefix, "env", f"LD_LIBRARY_PATH={libraries}",
               "stdbuf", "-oL", "-eL", str(self.executable)]
        self.process = subprocess.Popen(cmd, cwd=kit, stdin=subprocess.PIPE,
                                        stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.reader = threading.Thread(target=self._read_log, daemon=True)
        self.reader.start()
        prefix = "" if self.mode is None else f"{self.mode}\n"
        try:
            # 0: one file per physical frame. Fixed-size rotation can combine
            # two payloads if one frame is partial at a batch boundary.
            self.process.stdin.write(f"{prefix}{self.directory}\n0\n".encode())
            self.process.stdin.flush()
        except BrokenPipeError as error:
            raise self._exit_error() from error
        deadline = time.monotonic() + 20
        while not self.ready.wait(.05):
            self._check()
            if time.monotonic() >= deadline:
                raise TimeoutError("XDMA 采集程序未确认启动。检查采集版本及权限。"+self._log_tail())

    def _read_log(self):
        for line in self.process.stdout:
            text = line.decode("utf-8", errors="replace").strip()
            if text:
                self.log.append(text)
                if not self.ready.is_set() and len(self.startup_log) < 32:
                    self.startup_log.append(text)
            if "连续采集已启动" in text:
                self.ready.set()

    def _log_tail(self):
        return " " + " | ".join(self.log.copy())

    def _exit_error(self):
        # On early sudo failure, stdout may still be draining as poll returns.
        if self.reader is not None:
            self.reader.join(timeout=.2)
        messages = self.startup_log + list(self.log.copy())
        if self.sudo and any(
            "sudo:" in line.lower() and any(word in line.lower() for word in
                ("需要密码", "需要一个密码", "password is required", "terminal is required"))
            for line in messages
        ):
            return RuntimeError("XDMA 采集需要 sudo 授权。请在 Linux 终端运行 sudo -v，"
                                "通过验证后从同一个终端启动软件。")
        cause = next((line for line in messages if any(
            marker in line.lower() for marker in ("失败", "错误", "不存在", "找不到", "error", "not found",
                                                   "cannot", "permission denied"))), "")
        return RuntimeError("XDMA 采集程序已退出。" + (f" {cause}" if cause else self._log_tail()))

    def _check(self):
        if self.cancelled.is_set():
            raise InterruptedError("XDMA 采集已取消")
        if self.process.poll() is not None:
            raise self._exit_error()

    def _files(self):
        files = {}
        for path in self.directory.glob("ch*_file*.bin"):
            match = CHANNEL_FILE.fullmatch(path.name)
            if match:
                lane, index = map(int, match.groups())
                try:
                    stat = path.stat()
                except FileNotFoundError:
                    continue
                files[lane, index] = (path, stat.st_size, stat.st_mtime_ns)
                self._high_water[lane] = max(self._high_water.get(lane, 0), index)
        return files

    def begin_batch(self, quiet_s=CAPTURE_QUIET_S, timeout=CAPTURE_DRAIN_TIMEOUT_S):
        """After the FPGA stop ACK, drain trailing disk writes and snapshot per-lane cursors."""
        start = time.monotonic()
        quiet_since = start
        previous = None
        while True:
            self._check()
            files = self._files()
            now = time.monotonic()
            if files != previous:
                previous = files
                quiet_since = now
            if now - quiet_since >= quiet_s:
                self._discard_completed(files)
                return self._high_water.copy()
            if now - start >= timeout:
                raise TimeoutError("FPGA 已关断，但上一批 XDMA 文件仍在写入，未下发下一批")
            self.cancelled.wait(min(.05, quiet_s))

    def _discard_completed(self, files):
        # Only completed frames in this run's private directory. An incomplete
        # file may still have an open writer and must remain visible.
        for path, size, _ in files.values():
            if size == IQ_BYTES:
                path.unlink(missing_ok=True)

    def discard_completed(self):
        self._discard_completed(self._files())

    def wait_for_frames(self, channels, timeout, *, after=None, skip_first=(), retired_channels=()):
        channels = set(channels)
        after = {} if after is None else after
        skip_first = set(skip_first)
        late_files = {lane: set() for lane in set(retired_channels) - channels}
        deadline = time.monotonic() + timeout
        while True:
            self._check()
            new_frames = {lane: [] for lane in channels}
            for (lane, index), (path, size, _) in self._files().items():
                if index <= after.get(lane, 0):
                    continue
                if lane not in channels:
                    if lane not in late_files:
                        raise RuntimeError(
                            f"XDMA 收到非本批、也非上一批物理通道 ch{lane} 的新文件，已停止以避免跨批混用")
                    late_files[lane].add(index)
                    if len(late_files[lane]) > MAX_LATE_FILES_PER_LANE:
                        raise RuntimeError(
                            f"上一批的物理通道 ch{lane} 在关断后仍持续写入 IQ，已停止以避免跨批混用")
                    # File remains private to this run and is cleaned up
                    # separately; it must never count toward any target.
                    continue
                if size > IQ_BYTES:
                    raise ValueError(f"{path.name} 超过 4 MiB，检查采集程序是否按帧保存")
                new_frames[lane].append((index, path, size))
            complete = {}
            for lane, frames in new_frames.items():
                keep = int(lane in skip_first)
                frames.sort()
                if len(frames) > keep:
                    _, path, size = frames[keep]
                    if size == IQ_BYTES:
                        complete[lane] = path
            if len(complete) == len(channels):
                return complete
            if time.monotonic() >= deadline:
                missing = ", ".join(f"ch{lane}" for lane in sorted(channels - complete.keys()))
                late = ", ".join(f"ch{lane}×{len(indices)}"
                                 for lane, indices in sorted(late_files.items()) if indices)
                detail = f"；已隔离上一批迟到文件：{late}" if late else ""
                raise TimeoutError(f"等待完整 4 MiB IQ 超时，缺少 {missing}{detail}")
            self.cancelled.wait(.05)

    def close(self):
        if self.process is None:
            return
        process = self.process
        if process.poll() is None:
            try:
                process.stdin.write(b"q\n")
                process.stdin.flush()
            except BrokenPipeError:
                pass
            try:
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                try:
                    process.terminate()
                except PermissionError:
                    if not self.sudo:
                        raise
                    subprocess.run(["sudo", "-n", "kill", "-TERM", str(process.pid)],
                                   check=True, timeout=2)
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=3)
        try:
            process.stdin.close()
        except BrokenPipeError:
            pass
        if self.reader is not None:
            self.reader.join(timeout=1)
        process.stdout.close()


def read_captured_iq(path):
    with Path(path).open("rb") as stream:
        raw = stream.read(IQ_BYTES + 1)
    if len(raw) != IQ_BYTES:
        raise ValueError(f"{Path(path).name} 没有完整的 4 MiB IQ")
    return np.frombuffer(raw, dtype="<i2").reshape(-1, 2).astype(np.int16, copy=True)
