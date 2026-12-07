"""Completion-driven live KU115 recognition using UDP control and XDMA IQ."""
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path
from queue import Empty, Queue
import tempfile
import threading

import numpy as np
from PyQt6 import QtCore

from fpga_closed_loop import EnergyDetector, SYSTEM_SAMPLE_RATE_HZ, TargetFilter
from recognition_pipeline import PacketRecognitionPipeline
from recognition_store import RecognitionStore
from . import ku115_targets as hardware
from .manual_targets import baseband_targets
from .xdma_capture import (
    BUNDLED_RECORDER, DEFAULT_BUNDLED_CAPTURE_MODE, XdmaCapture,
    read_captured_iq, validate_capture_environment,
)


DEFAULT_NARROW_PEAK_DB = 10.0
DEFAULT_CENTER_IGNORE_HZ = 300_000


@dataclass(frozen=True)
class FPGARecognitionConfig:
    checkpoint: Path
    recorder: Path = BUNDLED_RECORDER
    scratch: Path = Path("/tmp")
    capture_mode: int | None = DEFAULT_BUNDLED_CAPTURE_MODE
    sudo: bool = True
    board: tuple[str, int] = ("192.168.5.20", 1234)
    listen: tuple[str, int] = ("0.0.0.0", 8080)
    board_tx_port: int | None = None
    manual_rf_targets: tuple[tuple[int, int], ...] | None = None


@dataclass(frozen=True)
class ReceiverSpectrum:
    message_id: int
    levels_db: np.ndarray
    first_bin_hz: float
    bin_spacing_hz: float
    narrow_peak_db: float = DEFAULT_NARROW_PEAK_DB
    center_ignore_hz: float = DEFAULT_CENTER_IGNORE_HZ
    spectrum_kind: str | None = None


def detect_receiver_spectrum(detector, frame, rf_center_hz):
    levels = np.asarray(frame.levels_db, dtype=np.float64)
    if levels.size < 2 or not np.all(np.isfinite(levels)):
        raise ValueError("接收机频谱含无效数据")
    power = 10 ** ((levels - levels.max()) / 10)
    bandwidth = frame.bin_spacing_hz * len(power)
    # The detector places bin 0 at center - bandwidth/2; SpectrumData's
    # frequency axis includes both endpoints, so N * spacing is deliberate.
    baseband_center = (frame.first_bin_hz - rf_center_hz) + bandwidth / 2
    targets = detector.detect(power, baseband_center, bandwidth, "narrow", len(power),
                              narrow_peak_gate=(hardware.NB_MAX_BW_HZ, frame.narrow_peak_db),
                              receiver_profile=True)
    if frame.center_ignore_hz <= 0:
        return targets
    # Exclude only narrow candidates fully contained in the DC guard. A
    # signal crossing the guard's edge is not cut or narrowed.
    return [target for target in targets
            if target.bandwidth_hz > hardware.NB_MAX_BW_HZ
            or abs(target.center_hz) + target.bandwidth_hz / 2 > frame.center_ignore_hz]


def classify_live_targets(targets, span_hz):
    return sorted(
        (replace(target, target_type="narrow" if target.bandwidth_hz <= hardware.NB_MAX_BW_HZ else "wide")
         for target in targets if -span_hz / 2 <= target.center_hz < span_hz / 2),
        key=lambda target: (target.center_hz, target.bandwidth_hz),
    )


def plan_live_batches(targets, bandwidth_filter):
    """Group candidates that fit the board and have similar capture times."""
    rows = []
    candidates = []
    seen = set()
    for identifier, target in enumerate(targets, 1):
        state = "待下发"
        key = (target.target_type, target.center_hz, target.bandwidth_hz)
        if not bandwidth_filter.allows(target):
            state = "超出识别范围"
        elif key in seen:
            state = "重复检测"
        else:
            seen.add(key)
            try:
                # Required wire field: for narrow targets request BW, so the
                # actual output is 4 * BW. Wide targets use board decimation.
                requested = (target.bandwidth_hz if target.target_type == "narrow"
                             else hardware.calc_wb_output_rate_hz(target.bandwidth_hz))
                record = hardware.make_target(target.target_type, 0, target.center_hz,
                                              target.bandwidth_hz, requested)
                entry, = hardware.predict_ddc_batch_plan([record])["entries"]
                if not entry["accepted"]:
                    raise ValueError(entry["reject_reason"])
            except ValueError as error:
                state = f"硬件不支持：{error}"
            else:
                candidates.append((entry["output_rate_hz"], identifier, record))
        rows.append((identifier, target, state))

    batches = []
    records = []
    ids = []
    plan = None
    slowest_rate = 0
    slots = {"narrow": 0, "wide": 0}
    for rate, identifier, record in sorted(candidates):
        kind = record["target_type"]
        record["sequence"] = slots[kind]
        prospective = hardware.predict_ddc_batch_plan([*records, record])
        # Avoid writing many fast-lane frames while waiting for a slow lane.
        if records and (rate > 2 * slowest_rate or len(prospective["accepted"]) != len(records) + 1):
            batches.append((hardware.build_batch(records), tuple(zip(ids, plan["accepted"]))))
            records, ids = [], []
            slots = {"narrow": 0, "wide": 0}
            record["sequence"] = 0
            prospective = hardware.predict_ddc_batch_plan([record])
        if not records:
            slowest_rate = rate
        records.append(record)
        ids.append(identifier)
        slots[kind] += 1
        plan = prospective
    if records:
        batches.append((hardware.build_batch(records), tuple(zip(ids, plan["accepted"]))))
    return rows, batches


class FPGARecognitionWorker(QtCore.QObject):
    ready = QtCore.pyqtSignal()
    model_ready = QtCore.pyqtSignal(str, str)
    targets = QtCore.pyqtSignal(object)
    row_changed = QtCore.pyqtSignal(int, str)
    status = QtCore.pyqtSignal(str)
    round_done = QtCore.pyqtSignal()
    stopped = QtCore.pyqtSignal(str)

    def __init__(self, stream, config, parent=None, *, spectrum_source="receiver_ffm"):
        super().__init__(parent)
        self.stream = stream
        self.config = config
        self.spectrum_source = spectrum_source
        self.cancelled = threading.Event()
        self.jobs = Queue(maxsize=1)
        self.thread = threading.Thread(target=self._run, name="fpga-recognition")
        self._empty_batch = hardware.build_batch([hardware.canonical_empty_target()])
        self._previous_channels = None

    def submit(self, frame, center_hz, span_hz, bandwidth_filter):
        self.jobs.put_nowait((frame, center_hz, span_hz, bandwidth_filter))

    def _run(self):
        store = None
        capture = None
        resources = ExitStack()
        error = ""
        try:
            validate_capture_environment(self.config.recorder, self.config.scratch, self.config.sudo)
            import torch
            from gpu_iq_recognizer import SigRecGpuRecognizer

            self.status.emit("正在加载识别模型并连接识别记录库…")
            from recognition_store import model_digest

            manual = getattr(self.config, "manual_rf_targets", None)
            task_mode = "manual" if manual is not None else "automatic"
            digest = model_digest(self.config.checkpoint)
            recognizer = SigRecGpuRecognizer.from_checkpoint(self.config.checkpoint, allow_v6=True)
            if self.cancelled.is_set():
                return
            self.model_ready.emit(str(self.config.checkpoint), digest)
            store = RecognitionStore()
            model_settings = {}
            if getattr(recognizer, "preprocessing_id", None):
                model_settings = dict(preprocessing_id=recognizer.preprocessing_id,
                                      window_samples=recognizer.window_samples,
                                      prediction_policy="map_top1",
                                      raw_classes=list(recognizer.raw_class_names))
            session_id = store.start_session(
                f'{"FPGA UDP" if self.spectrum_source == "fpga_udp" else "接收机 FFM"} / '
                f'KU115 {self.stream.board[0]}:{self.stream.board[1]}',
                self.config.checkpoint,
                {"wide_threshold_hz": hardware.NB_MAX_BW_HZ,
                 "source_sample_rate_hz": SYSTEM_SAMPLE_RATE_HZ,
                 "classes": list(recognizer.class_names), "iq_source": "XDMA",
                 "spectrum_source": self.spectrum_source, "task_mode": task_mode,
                 "spectrum_detector": "adaptive_receiver_v2" if manual is None else None,
                 **model_settings},
                model_sha256=digest,
            )
            pipeline = PacketRecognitionPipeline(recognizer, store, session_id)
            fpga_udp = self.spectrum_source == "fpga_udp"
            detector = EnergyDetector(smoothing=0, track_fft_noise_floor=fpga_udp)
            self.ready.emit()
            round_number = 0
            fixed_plan = None
            while not self.cancelled.is_set():
                if fixed_plan is None:
                    try:
                        frame, center, span, selected_filter = self.jobs.get(timeout=.1)
                    except Empty:
                        continue
                    if manual is not None:
                        targets = baseband_targets(manual, center, span)
                        rows, batches = plan_live_batches(targets, TargetFilter())
                        self.targets.emit(rows)
                        if not batches:
                            raise ValueError("指定列表没有可下发的信号")
                        fixed_plan = (center, batches)
                    else:
                        targets = classify_live_targets(detect_receiver_spectrum(detector, frame, center), span)
                        if fpga_udp:
                            targets = [target for target in targets if target.bandwidth_hz <= hardware.WB_MAX_BW_HZ]
                        rows, batches = plan_live_batches(targets, selected_filter)
                        self.targets.emit(rows)
                else:
                    center, batches = fixed_plan
                round_number += 1
                phase = f"指定识别 · 第 {round_number} 轮" if fixed_plan else "频谱冻结"
                if batches and capture is None:
                    self.status.emit(f"{phase} · 启动 XDMA 采集")
                    capture = self._open_capture(resources)
                for number, (payload, lanes) in enumerate(batches, 1):
                    self.status.emit(f"{phase} · 第 {number}/{len(batches)} 批 · 准备下发")
                    files, commit = self._collect_batch(payload, lanes, capture)
                    self.status.emit(f"{phase} · 第 {number}/{len(batches)} 批 · 正在送入 GPU 识别")
                    for identifier, entry in lanes:
                        if self.cancelled.is_set():
                            raise InterruptedError()
                        host_iq = torch.from_numpy(read_captured_iq(files[entry["c2h_channel"]]))
                        iq = host_iq.to(getattr(recognizer, "iq_device", recognizer.device))
                        self.row_changed.emit(identifier, "IQ 已采集，模型识别中")
                        result, packet_id = pipeline.recognize_iq(
                            iq, entry["output_rate_hz"],
                            dict(signal_id=identifier, frame=round_number, batch=number,
                                 spectrum_snapshot_id=frame.message_id if frame else None, board_commit_count=commit,
                                 spectrum_kind=frame.spectrum_kind if frame else None,
                                 task_mode=task_mode,
                                 narrow_peak_threshold_db=frame.narrow_peak_db if frame else None,
                                 center_ignore_hz=frame.center_ignore_hz if frame else None,
                                 channel_type=entry["target_type"], channel_slot=entry["c2h_channel"],
                                 center_hz=center + entry["center_hz"], rf_center_hz=center,
                                 baseband_center_hz=entry["center_hz"], bandwidth_hz=entry["bandwidth_hz"]),
                            cancelled=self.cancelled.is_set,
                        )
                        self.row_changed.emit(identifier, f"{result.class_name} {result.confidence:.1%} · 记录 {packet_id}")
                    capture.discard_completed()
                self.round_done.emit()
        except InterruptedError as exc:
            if not self.cancelled.is_set():
                error = str(exc) or "识别中断"
        except Exception as exc:
            error = str(exc)
        finally:
            try:
                resources.close()
            except Exception as exc:
                error = f"{error}；关闭 XDMA 失败：{exc}" if error else f"关闭 XDMA 失败：{exc}"
            finally:
                try:
                    if store:
                        store.close()
                finally:
                    self.stopped.emit(error)

    def _open_capture(self, resources):
        directory = resources.enter_context(tempfile.TemporaryDirectory(prefix="ku115-", dir=self.config.scratch))
        capture = XdmaCapture(self.config.recorder, directory, self.config.capture_mode,
                              self.config.sudo, self.cancelled)
        resources.callback(capture.close)
        capture.start()
        try:
            self.stream.send_target_result(self._empty_batch, self.cancelled)
        except InterruptedError:
            raise
        except (RuntimeError, OSError) as error:
            raise RuntimeError(f"清空 FPGA 旧任务失败：{error}") from error
        return capture

    def _collect_batch(self, payload, lanes, capture):
        channels = {entry["c2h_channel"] for _, entry in lanes}
        after = capture.begin_batch()
        previous = set(after) if self._previous_channels is None else self._previous_channels
        # An SDK notification may leave up to one frame straddling the last
        # 4 MiB transfer. On reused lanes discard the first unseen file.
        skip_first = channels & previous
        available_seconds = max(entry["frame_seconds"] * (1 + (entry["c2h_channel"] in skip_first))
                                for _, entry in lanes)
        # A 4 MiB IQ payload plus its headers can straddle SDK notifications.
        # Budget an extra notification at the combined throughput of this batch.
        notification_seconds = 1 / sum(1 / entry["frame_seconds"] for _, entry in lanes)
        self._previous_channels = channels
        primary_error = None
        try:
            commit = self.stream.send_target_result(payload, self.cancelled)
            for identifier, entry in lanes:
                self.row_changed.emit(identifier, f"FPGA 已确认 · 采集 4 MiB · ch{entry['c2h_channel']}")
            files = capture.wait_for_frames(channels, available_seconds + notification_seconds + 15,
                                            after=after, skip_first=skip_first,
                                            retired_channels=previous - channels)
            return files, commit
        except Exception as exc:
            primary_error = exc
            raise
        finally:
            try:
                # Keep the writer draining while the board closes the batch,
                # even if the user cancelled or the RESULT ACK was lost.
                self.stream.send_target_result(
                    self._empty_batch, threading.Event(), busy_timeout=available_seconds + 5)
            except (RuntimeError, OSError) as exc:
                detail = f"关断 FPGA 当前任务失败：{exc}"
                if primary_error and not isinstance(primary_error, InterruptedError):
                    detail = f"{primary_error}；{detail}"
                raise RuntimeError(detail) from exc
