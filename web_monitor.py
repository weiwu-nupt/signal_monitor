"""Self-hosted browser edition. Hardware and Qt event handling stay on the server."""
from argparse import ArgumentParser
from concurrent.futures import Future, TimeoutError as FutureTimeout
from contextlib import closing
from datetime import datetime, timezone
from functools import lru_cache
from hmac import compare_digest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import IPv4Address
import json
import math
import os
from pathlib import Path
import re
import signal
import threading
from urllib.parse import parse_qs, urlsplit

import numpy as np
from PyQt6 import QtCore

from fpga_closed_loop import TargetFilter
from iq_file_source import power_to_dbfs, replay_peak_spectrum, spectrum_power
from receiver.controller import FFMConfig, FFM_SPANS_MHZ, RECEIVER_DBUV_TO_DBM_OFFSET, ReceiverController, RxMode, ffm_steps_khz
from receiver.fpga_recognition import DEFAULT_NARROW_PEAK_DB, FPGARecognitionConfig, ReceiverSpectrum, plan_live_batches
from receiver.kudp_protocol import NB
from receiver.kudp_receiver import FINE_CONFIRMATION_FRAMES
from receiver.manual_targets import baseband_targets, parse_targets
from receiver.recognition_history import iq_wav_bytes, query_history_page
from receiver.rx_config import RxConfig
from receiver.rx_protocol import SpectrumStitcher
from recognition_store import RecognitionStore, database_url


STATIC = Path(__file__).resolve().parent / "webui"
STATIC_FILES = {"/": ("index.html", "text/html; charset=utf-8"),
                "/app.css": ("app.css", "text/css; charset=utf-8"),
                "/app.js": ("app.js", "text/javascript; charset=utf-8")}


def web_password(address, configured=None):
    if configured and not all(33 <= ord(c) <= 126 for c in configured):
        raise ValueError("SIGNAL_MONITOR_WEB_TOKEN 只允许无空白的 ASCII 字符")
    if not address.is_loopback and (not configured or len(configured) < 16):
        raise ValueError("局域网监听前请设置至少 16 字符的 SIGNAL_MONITOR_WEB_TOKEN")
    return configured or "njupt"


def trace_points(x, y, low=None, high=None, maximum=1800):
    """Slice before downsampling and preserve each pixel group's strongest peak."""
    lo = 0 if low is None else int(np.searchsorted(x, low))
    hi = len(x) if high is None else int(np.searchsorted(x, high, side="right"))
    x, y = x[lo:hi], y[lo:hi]
    if len(x) > maximum:
        ends = np.linspace(0, len(x), maximum+1, dtype=np.intp)
        indices = [a + int(np.argmax(y[a:b])) for a, b in zip(ends[:-1], ends[1:])]
        x, y = x[indices], y[indices]
    return np.column_stack((x, y)).tolist()


class WebMonitor(QtCore.QObject):
    request = QtCore.pyqtSignal(object)

    def __init__(self, model_dir, rx, board, listen, ack_port=None, controller=None):
        super().__init__()
        self.controller = controller or ReceiverController(self)
        self.model_dir = Path(model_dir).resolve()
        self.rx, self.board, self.listen, self.ack_port = rx, board, listen, ack_port
        self.config = FFMConfig()
        self.source = "receiver"
        self.suppress_dc = True
        self.status, self.recognition_status = "未连接", "未启动"
        self.loaded_model = None
        self.paused = self.busy = self.manual = False
        self.disconnect_pending = False
        self.recorder = None
        self.trace = None
        self.revision = self.frame_number = 0
        self.rows = []
        self.stitcher = SpectrumStitcher()
        self.stitcher.configure(*self.band)
        self.filter = TargetFilter()
        self.narrow_peak = DEFAULT_NARROW_PEAK_DB
        self.request.connect(self._execute, QtCore.Qt.ConnectionType.QueuedConnection)
        self.controller.spectrumReady.connect(self._receiver_frame)
        self.controller.fpgaSpectrumReady.connect(self._fpga_frame)
        self.controller.fpgaRfChanged.connect(lambda _ready: self._clear_spectrum())
        self.controller.statusMessage.connect(self._status)
        self.controller.errorOccurred.connect(self._status)
        self.controller.connectedChanged.connect(self._connected)

    @property
    def band(self):
        return self.config.center_mhz*1e6, self.config.span_khz*1000

    def _status(self, message):
        self.status = message

    def _connected(self, connected):
        self.status = "已连接" if connected else "未连接"
        if not connected:
            self._clear_spectrum()

    def _clear_spectrum(self):
        self.trace = None
        self.rows = []
        self.revision += 1
        self.stitcher.configure(*self.band)

    def call(self, operation, arguments):
        reply = Future()
        self.request.emit((operation, arguments, reply))
        try:
            return reply.result(timeout=6)
        except FutureTimeout:
            reply.cancel()
            raise

    @QtCore.pyqtSlot(object)
    def _execute(self, call):
        operation, arguments, reply = call
        if not reply.set_running_or_notify_cancel():
            return
        try:
            reply.set_result(self.state(**arguments) if operation == "state" else self.command(operation, arguments))
        except Exception as exc:
            reply.set_exception(exc)

    def _models(self):
        if not self.model_dir.is_dir():
            return []
        return sorted(p.name for p in self.model_dir.iterdir() if
                      p.suffix.lower() in {".pt", ".pth"} and p.is_file() and p.resolve().parent == self.model_dir)

    def state(self, revision=None, low=None, high=None):
        center, span = self.band
        baseband_only = self.controller.fpga_baseband_only
        axis_center = 0 if baseband_only else center
        filters = {"peak": self.narrow_peak}
        for key, limit in (("minimum", self.filter.bandwidth_min_hz), ("maximum", self.filter.bandwidth_max_hz)):
            filters[key] = None if limit is None else limit/1e6
        response = dict(connected=self.controller.is_connected(), running=self.controller.running,
                        source=self.source, status=self.status, recognition=self.recognition_status,
                        recognizing=self.recorder is not None, frozen=self.busy, paused=self.paused,
                        centerMHz=self.config.center_mhz, spanMHz=span/1e6, revision=self.revision,
                        low=axis_center-span/2, high=axis_center+span/2, basebandOnly=baseband_only,
                        targets=[dict(row) for row in self.rows],
                        models=self._models(), spans=FFM_SPANS_MHZ, stepKHz=self.config.step_khz,
                        steps={span: ffm_steps_khz(span*1000) for span in FFM_SPANS_MHZ},
                        loadedModel=self.loaded_model, filters=filters,
                        unit="dB" if self.source == "fpga" else "dBm")
        if self.trace is not None:
            x = self.trace[0]
            response["binHz"] = (x[-1]-x[0])/(len(x)-1)
        if revision != self.revision:
            response["trace"] = trace_points(*self.trace, low, high) if self.trace is not None else []
        return response

    def command(self, operation, data):
        ctl = self.controller
        if operation == "connect":
            if self.recorder is not None:
                raise ValueError("请先停止识别，再切换频谱来源")
            source = data.get("source")
            if source not in ("receiver", "fpga"):
                raise ValueError("请选择频谱来源")
            if source == "fpga":
                mask = int(data.get("mask", 2))
                if mask not in (1, 2, 3):
                    raise ValueError("请选择粗谱、细谱或两者")
            ctl.disconnect_receiver()
            self.source, self.paused = source, False
            self._clear_spectrum()
            if source == "fpga":
                endpoint = (self.rx.receiver_ip, self.rx.tcp_port)
                if not ctl.connect_fpga_udp(self.board, self.listen, receiver_endpoint=endpoint,
                                            mask=mask, board_tx_port=self.ack_port):
                    raise ValueError(self.status)
                self.suppress_dc = bool(data.get("suppress_dc", True))
                ctl.set_fpga_narrow_dc_filter(self.suppress_dc)
                ctl.apply_mode(RxMode.FFM, self.config)
            else:
                ctl.connect_receiver(self.rx.receiver_ip, self.rx.local_ip, self.rx.tcp_port)
        elif operation == "configure":
            if self.recorder is not None:
                raise ValueError("识别过程中不能更改频段")
            span = float(data["span"])*1000
            if span not in {s*1000 for s in FFM_SPANS_MHZ}:
                raise ValueError("无效的频谱带宽")
            config = FFMConfig(center_mhz=float(data["center"]), span_khz=span,
                               step_khz=float(data.get("step", ffm_steps_khz(span)[0])))
            config.validate()
            if ctl.fpga_udp_active:
                if not ctl.apply_mode(RxMode.FFM, config):
                    self._clear_spectrum()
                    raise ValueError(self.status)
            self.config = config
            self._clear_spectrum()
            if ctl.is_connected() and not ctl.fpga_udp_active:
                ctl.apply_mode(RxMode.FFM, config)
                ctl.start()
        elif operation == "pause":
            self.paused = not self.paused
            self.stitcher.configure(*self.band)
        elif operation == "stop":
            self.paused = False
            if self.recorder is not None:
                self.disconnect_pending = True
                self.recorder.cancelled.set()
                self.recognition_status = "正在停止识别和 XDMA 采集…"
            else:
                ctl.disconnect_receiver()
        elif operation == "apply-filters":
            peak = _finite(data["peak"])
            if not 4 <= peak <= 40:
                raise ValueError("检测门限为 4～40 dB")
            limits = [None if data.get(key) in (None, "") else _finite(data[key])*1e6
                      for key in ("minimum", "maximum")]
            selected_filter = TargetFilter(*limits)
            self.filter, self.narrow_peak = selected_filter, peak
            if not self.manual:
                self.rows = [row for row in self.rows if selected_filter.allows_bandwidth(row['bandwidth'])]
        elif operation == "recognize":
            self._start_recognition(data)
        elif operation == "stop-recognition":
            if self.recorder is not None:
                self.recorder.cancelled.set()
                self.recognition_status = "正在停止识别和 XDMA 采集…"
        else:
            raise ValueError("未知操作")
        return {"ok": True}

    def _start_recognition(self, data):
        if self.recorder is not None:
            raise ValueError("已有识别任务")
        name = data.get("model")
        if name not in self._models():
            raise ValueError("请选择服务器 models 目录内的模型")
        requests = None
        mode = data.get("mode", "automatic")
        if mode not in ("automatic", "manual"):
            raise ValueError("无效的识别方式")
        if mode == "manual":
            rows = data.get("targets") or []
            if not isinstance(rows, list) or len(rows) > 256:
                raise ValueError("指定信号最多 256 条")
            requests = parse_targets(rows)
            checked, batches = plan_live_batches(baseband_targets(requests, *self.band), TargetFilter())
            errors = [state for _, _, state in checked if state != "待下发"]
            if errors or not batches:
                raise ValueError(errors[0] if errors else "没有可下发的指定信号")
        cfg = FPGARecognitionConfig(self.model_dir / name, manual_rf_targets=requests,
                                    board=self.board, listen=self.listen, board_tx_port=self.ack_port)
        try:
            worker = self.controller.create_fpga_recognition(cfg)
        except (OSError, RuntimeError) as error:
            raise ValueError(str(error)) from error
        self.recorder, self.manual, self.paused, self.busy = worker, requests is not None, False, False
        self.rows, self.recognition_status = [], "正在启动识别…"
        self.loaded_model = None
        self.controller.freeze_recognition_spectrum(False)
        self.stitcher.configure(*self.band)
        worker.status.connect(self._recognition_status)
        worker.model_ready.connect(self._model_ready)
        worker.targets.connect(self._targets)
        worker.row_changed.connect(self._row_changed)
        worker.round_done.connect(self._round_done)
        worker.stopped.connect(self._stopped)
        worker.stopped.connect(worker.deleteLater)
        if self.manual:
            worker.submit(None, *self.band, None)
        worker.thread.start()

    @QtCore.pyqtSlot(str)
    def _recognition_status(self, message):
        self.recognition_status = message

    @QtCore.pyqtSlot(str, str)
    def _model_ready(self, filename, digest):
        self.loaded_model = {"name": Path(filename).name, "sha256": digest}

    @QtCore.pyqtSlot(object)
    def _targets(self, rows):
        center, _ = self.band
        self.rows = [dict(id=i, center=center+t.center_hz, bandwidth=t.bandwidth_hz,
                          kind=t.target_type, status=status) for i, t, status in rows
                     if self.manual or self.filter.allows(t)]

    @QtCore.pyqtSlot(int, str)
    def _row_changed(self, identifier, status):
        for row in self.rows:
            if row["id"] == identifier:
                row["status"] = status
                break

    @QtCore.pyqtSlot()
    def _round_done(self):
        if self.recorder is not None and not self.recorder.cancelled.is_set() and not self.manual:
            self.busy, self.recognition_status = False, "本帧完成，等待下一帧"
            self.stitcher.configure(*self.band)
            self.controller.freeze_recognition_spectrum(False)

    @QtCore.pyqtSlot(str)
    def _stopped(self, error):
        self.recorder, self.busy = None, False
        self.stitcher.configure(*self.band)
        if self.disconnect_pending:
            self.disconnect_pending = False
            self.controller.disconnect_receiver()
        elif self.controller.running and error and not self.controller.fpga_udp_active:
            self.controller.freeze_recognition_spectrum(False)
        self.recognition_status = f"识别停止：{error}" if error else "实时识别已停止"

    @QtCore.pyqtSlot(object)
    def _receiver_frame(self, data):
        if self.source != "receiver" or self.paused or self.busy or self.controller.current_mode != RxMode.FFM:
            return
        complete = self.stitcher.add(data)
        if complete is not None:
            self.frame_number += 1
            self._frame(self.frame_number, complete.freq_axis_hz, complete.levels_db, None)

    @QtCore.pyqtSlot(object)
    def _fpga_frame(self, frame):
        if self.source != "fpga" or self.paused or self.busy:
            return
        if frame.kind == NB and frame.narrow_dc_filter != self.suppress_dc:
            return
        center, span = self.band
        if self.controller.fpga_baseband_only:
            center = 0
        a, b = np.searchsorted(frame.frequencies_hz, [-span/2, span/2])
        if b-a >= 2:
            auto = self.recorder is not None and not self.manual and not self.recorder.cancelled.is_set()
            fine_auto = auto and frame.kind == NB
            confirmed = frame.confirmed_levels_db if fine_auto else None
            warming = fine_auto and confirmed is None
            levels = confirmed if confirmed is not None else frame.levels_db
            if warming:
                self.rows = []
                self.recognition_status = f"细谱确认 {frame.confirmation_count}/{FINE_CONFIRMATION_FRAMES} 帧，等待下一帧"
            self._frame(frame.message_id, center+frame.frequencies_hz[a:b], levels[a:b],
                        "fine" if frame.kind == NB else "coarse", allow_recognition=not warming,
                        detection=(center+frame.frequencies_hz, confirmed) if confirmed is not None else None)

    def _frame(self, identifier, freq, levels, kind, *, allow_recognition=True, detection=None):
        if len(freq) < 2 or not np.isfinite(levels).all():
            return
        self.trace = (freq, levels if kind else levels-RECEIVER_DBUV_TO_DBM_OFFSET)
        self.revision += 1
        if allow_recognition and self.recorder is not None and not self.manual and not self.recorder.cancelled.is_set():
            self.busy, self.rows = True, []
            self.controller.freeze_recognition_spectrum(True)
            detail = "（已拼接整帧，3 帧中位数）" if kind == "fine" else ""
            self.recognition_status = f"频谱 #{identifier} 已冻结{detail}，正在检测…"
            axis, raw = detection if detection is not None else (freq, levels)
            frame = ReceiverSpectrum(identifier, raw, axis[0], (axis[-1]-axis[0])/(len(axis)-1),
                                     narrow_peak_db=self.narrow_peak, spectrum_kind=kind)
            self.recorder.submit(frame, *self.band, self.filter)


class WebHistory:
    def __init__(self, database=None):
        self.database = database

    def query(self, args):
        bounds = {}
        for name in ("start", "end"):
            if args.get(name):
                bounds[name] = datetime.fromisoformat(args[name]).astimezone(timezone.utc).isoformat()
        for name in ("low", "high"):
            if args.get(name):
                frequency = _finite(args[name])*1e6
                if frequency < 0:
                    raise ValueError("查询频率不能小于 0")
                bounds[name+"_hz"] = frequency
        if bounds.get("low_hz", 0) > bounds.get("high_hz", math.inf):
            raise ValueError("起始频率不能大于终止频率")
        if "start" in bounds and "end" in bounds and datetime.fromisoformat(bounds["start"]) > datetime.fromisoformat(bounds["end"]):
            raise ValueError("开始时间不能晚于结束时间")
        before = int(args["before"]) if args.get("before") else None
        with closing(RecognitionStore(self.database, read_only=True)) as store:
            rows = query_history_page(store, **bounds, before_id=before, limit=51)
        for row in rows:
            row.pop("session_id", None)
            row["model_path"] = str(row["model_path"]).replace(chr(92), "/").rsplit("/", 1)[-1]
            if isinstance(row["created_utc"], datetime):
                row["created_utc"] = row["created_utc"].isoformat()
        return {"rows": rows[:50], "next": rows[49]["id"] if len(rows) > 50 else None}

    @staticmethod
    @lru_cache(maxsize=3)
    def _record(database, identifier):
        with closing(RecognitionStore(database, read_only=True)) as store:
            rows = store.query("SELECT id,center_hz,bandwidth_hz FROM packets WHERE id=?", (identifier,))
            if not rows:
                raise LookupError("记录不存在")
            iq, rate = store.load_iq(identifier)
        if not len(iq) or rate <= 0:
            raise ValueError("记录没有有效 IQ 或采样率")
        return rows[0], iq, rate

    def get(self, identifier, operation, args):
        record, iq, rate = self._record(self.database or database_url(), identifier)
        if operation == "iq.wav":
            name = (f"record-{identifier}_fc{record['center_hz']/1e6:.6f}MHz"
                    f"_bw{record['bandwidth_hz']/1e6:.6f}MHz_fs{rate}Hz.wav")
            return name, iq_wav_bytes(iq, rate)
        size = max(1, round(rate*.01))
        count = (len(iq)+size-1)//size
        index = min(max(0, int(args.get("frame", 0))), count-1)
        peak_view = args.get("view") == "peak"
        power = (replay_peak_spectrum(iq, size) if peak_view else
                 spectrum_power(iq[index*size:(index+1)*size]))
        center = record["center_hz"]
        freq = center + np.fft.fftshift(np.fft.fftfreq(len(power), 1/rate))
        return dict(trace=trace_points(freq, power_to_dbfs(power)),
                    low=center-rate/2, high=center+rate/2, frame=index, count=count,
                    sampleRate=rate, binHz=rate/len(power), center=center, bandwidth=record["bandwidth_hz"],
                    peakView=peak_view, durationMs=len(iq)/rate*1000,
                    unit="dBFS/bin")


def _finite(value):
    result = float(value)
    if not math.isfinite(result):
        raise ValueError("需要有限数值")
    return result


def web_handler(monitor, history, token):
    class Handler(BaseHTTPRequestHandler):
        def log_request(self, code="-", size="-"):
            pass  # Frequent polling is normal; avoid filling the terminal.

        def setup(self):
            super().setup()
            self.connection.settimeout(10)

        def _send(self, code, content_type, content, **headers):
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'; object-src 'none'")
            for name, value in headers.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(content)

        def _json(self, code, value):
            content = json.dumps(value, default=str, ensure_ascii=False, allow_nan=False).encode()
            self._send(code, "application/json; charset=utf-8", content)

        def _authorized(self):
            if compare_digest(self.headers.get("Authorization", "").encode(), ("Bearer " + token).encode()):
                return True
            self._json(401, {"error": "请输入正确的登录密码"})
            return False

        def _dispatch(self, action):
            try:
                action()
            except FutureTimeout:
                self._json(503, {"error": "硬件服务响应超时"})
            except (ValueError, TypeError, KeyError) as exc:
                self._json(400, {"error": str(exc)})
            except LookupError as exc:
                self._json(404, {"error": str(exc)})
            except (BrokenPipeError, ConnectionResetError):
                pass
            except Exception:
                self._json(503, {"error": "读取失败，请检查服务器数据库或采集状态"})

        def do_GET(self):
            path = urlsplit(self.path)
            if path.path in STATIC_FILES:
                name, mime = STATIC_FILES[path.path]
                self._send(200, mime, (STATIC / name).read_bytes())
                return
            if not self._authorized():
                return

            def run():
                params = {key: values[-1] for key, values in parse_qs(path.query).items()}
                if path.path == "/api/state":
                    args = {name: _finite(params[name]) for name in ("low", "high") if name in params}
                    if "rev" in params:
                        args["revision"] = int(params["rev"])
                    self._json(200, monitor.call("state", args))
                elif path.path == "/api/history":
                    self._json(200, history.query(params))
                elif match := re.fullmatch(r"/api/history/(\d{1,18})/(spectrum|iq\.wav)", path.path):
                    data = history.get(int(match[1]), match[2], params)
                    if match[2] == "iq.wav":
                        name, payload = data
                        self._send(200, "audio/wav", payload, **{"Content-Disposition": f'attachment; filename="{name}"'})
                    else:
                        self._json(200, data)
                else:
                    self._json(404, {"error": "功能不存在"})
            self._dispatch(run)

        def do_POST(self):
            if not self._authorized():
                return

            def run():
                if self.path != "/api/command":
                    self._json(404, {"error": "功能不存在"})
                    return
                size = int(self.headers.get("Content-Length", 0))
                if not 0 < size <= 65536 or self.headers.get_content_type() != "application/json":
                    raise ValueError("无效的操作请求")
                body = json.loads(self.rfile.read(size))
                if (not isinstance(body, dict) or not isinstance(body.get("action"), str)
                        or not isinstance(body.get("data", {}), dict) or body["action"] == "state"):
                    raise ValueError("无效的操作请求")
                self._json(200, monitor.call(body["action"], body.get("data", {})))
            self._dispatch(run)

    return Handler


def main():
    parser = ArgumentParser(description="Signal Monitor – self-hosted browser edition")
    parser.add_argument("--listen", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--model-dir", type=Path, default=Path(__file__).resolve().parent / "models")
    parser.add_argument("--board-ip", type=IPv4Address, default=IPv4Address("192.168.5.20"))
    parser.add_argument("--board-port", type=int, default=1234)
    parser.add_argument("--udp-port", type=int, default=8080)
    parser.add_argument("--ack-port", type=int)
    parser.add_argument("--receiver-ip", type=IPv4Address)
    parser.add_argument("--receiver-local-ip", type=IPv4Address)
    args = parser.parse_args()
    address = IPv4Address(args.listen)
    try:
        token = web_password(address, os.getenv("SIGNAL_MONITOR_WEB_TOKEN"))
    except ValueError as error:
        parser.error(str(error))
    rx = RxConfig.load()
    if args.receiver_ip:
        rx.receiver_ip = str(args.receiver_ip)
    if args.receiver_local_ip:
        rx.local_ip = str(args.receiver_local_ip)
    app = QtCore.QCoreApplication([])
    monitor = WebMonitor(args.model_dir, rx, (str(args.board_ip), args.board_port),
                         ("0.0.0.0", args.udp_port), args.ack_port)
    with ThreadingHTTPServer((str(address), args.port), web_handler(monitor, WebHistory(), token)) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        print(f"Local: http://{address}:{server.server_port}", flush=True)
        stopping = threading.Event()
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_: stopping.set())
        timer = QtCore.QTimer()

        def check_shutdown():
            if stopping.is_set():
                if monitor.controller.fpga_recognizing:
                    monitor.controller.stop()
                else:
                    monitor.controller.disconnect_receiver()
                    app.quit()
        timer.timeout.connect(check_shutdown)
        timer.start(200)
        try:
            return app.exec()
        finally:
            server.shutdown()
            thread.join()


if __name__ == "__main__":
    raise SystemExit(main())
