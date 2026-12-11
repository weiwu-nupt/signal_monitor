"""Completion-driven live KU115 recognition using UDP control and XDMA IQ."""
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
from pathlib import Path
from queue import Empty, Queue
import tempfile
import threading

import numpy as np
from PyQt6 import QtCore

from fpga_closed_loop import (EnergyDetector, NARROW_CHANNELS, NARROW_DISPLAY_POINTS_PER_CHANNEL,
                              SYSTEM_SAMPLE_RATE_HZ, TargetFilter)
from recognition_pipeline import PacketRecognitionPipeline
from recognition_store import RecognitionStore
from storage_layout import DataVolume, configured_data_root
from . import ku115_targets as hardware
from .manual_targets import baseband_targets
from .xdma_capture import (
    BUNDLED_RECORDER, DEFAULT_BUNDLED_CAPTURE_MODE, XdmaCapture,
    read_captured_iq, validate_capture_environment,
)


DEFAULT_NARROW_PEAK_DB = 10.0
IQ_CAPTURE_TIMEOUT_S = 1200.0
AUTO_FIXED_WIDE_THRESHOLD_HZ = 6_250_000
# A reused lane can need two blocks before one is accepted. Bound the
# estimated extra traffic caused by speed differences over that interval.
MAX_BATCH_EXTRA_IQ_BYTES = 512 * 1024 * 1024


@dataclass(frozen=True)
class FPGARecognitionConfig:
    checkpoint: Path
    recorder: Path = BUNDLED_RECORDER
    data_root: Path = field(default_factory=configured_data_root)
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
    spectrum_kind: str | None = None


def _remove_repeated_subband_response(levels_db):
    """Remove only the response shared by many channels, on an already stitched axis."""
    bins = NARROW_DISPLAY_POINTS_PER_CHANNEL
    half = bins // 2
    # The Nyquist subband is split across the two ends of the panorama.
    # Align the retained passbands only to learn their common response
    # versus bin position; detections themselves keep the continuous RF axis.
    channels = np.roll(levels_db, half).reshape(NARROW_CHANNELS, bins)
    medians = np.median(channels, axis=1)
    quiet = np.argsort(medians)[:NARROW_CHANNELS // 2]
    profile = np.median(channels[quiet] - medians[quiet, None], axis=0)
    # Use a smooth common shape, retaining sharp positive features only
    # where the quiet-channel median itself shows a repeatable spur.
    width = 17
    windows = np.lib.stride_tricks.sliding_window_view(np.pad(profile, width//2, mode="edge"), width)
    smooth = np.median(windows, axis=1)
    response = np.maximum(smooth, profile - 1.5)
    response -= np.median(response)
    # Do not extrapolate a large gain correction in attenuated bins.
    response = np.maximum(response, -6.0)
    return levels_db - np.roll(np.tile(response, NARROW_CHANNELS), -half)


def detect_receiver_spectrum(detector, frame, rf_center_hz):
    levels = np.asarray(frame.levels_db, dtype=np.float64)
    if levels.size < 2 or not np.all(np.isfinite(levels)):
        raise ValueError("接收机频谱含无效数据")
    fine_bins = NARROW_CHANNELS * NARROW_DISPLAY_POINTS_PER_CHANNEL
    stitched = (frame.spectrum_kind == "fine" and len(levels) == fine_bins
                and frame.bin_spacing_hz == SYSTEM_SAMPLE_RATE_HZ / fine_bins
                and abs(frame.first_bin_hz - rf_center_hz + SYSTEM_SAMPLE_RATE_HZ/2) < .5)
    if stitched:
        levels = _remove_repeated_subband_response(levels)
    power = 10 ** ((levels - levels.max()) / 10)
    bandwidth = frame.bin_spacing_hz * len(power)
    # The detector places bin 0 at center - bandwidth/2; SpectrumData's
    # frequency axis includes both endpoints, so N * spacing is deliberate.
    baseband_center = (frame.first_bin_hz - rf_center_hz) + bandwidth / 2
    options = {"stitched_profile": True} if stitched else {}
    return detector.detect(power, baseband_center, bandwidth, "narrow", len(power),
                           narrow_peak_gate=(hardware.NB_MAX_BW_HZ, frame.narrow_peak_db),
                           receiver_profile=True, **options)


def classify_live_targets(targets, span_hz):
    return sorted(
        (replace(target, target_type="narrow" if target.bandwidth_hz <= hardware.NB_MAX_BW_HZ else "wide")
         for target in targets if -span_hz / 2 <= target.center_hz < span_hz / 2),
        key=lambda target: (target.center_hz, target.bandwidth_hz),
    )


class _PendingLiveBatch:
    def __init__(self):
        self.ids = []
        self.records = []
        self.accepted = []
        self.slots = {"narrow": 0, "wide": 0}
        self.min_rate = self.total_rate = 0

    def try_add(self, rate, identifier, record):
        kind = record["target_type"]
        limit = hardware.NB_MAX_TARGETS if kind == "narrow" else hardware.WB_MAX_TARGETS
        if self.slots[kind] >= limit:
            return False
        min_rate = min(self.min_rate, rate) if self.records else rate
        total_rate = self.total_rate + rate
        count = len(self.records) + 1
        # Equivalent to two IQ blocks times (sum of per-lane rates/slowest
        # rate minus channel count). Compare integers; no rounded seconds.
        # This estimates excess bytes over equal-rate capture, not its total.
        extra_scaled = 2 * hardware.C2H_DEFAULT_BLOCK_BYTES * (total_rate - count * min_rate)
        if extra_scaled > MAX_BATCH_EXTRA_IQ_BYTES * min_rate:
            return False
        proposed = record | {"sequence": self.slots[kind]}
        accepted = hardware.predict_ddc_batch_plan([*self.records, proposed])["accepted"]
        if len(accepted) != count:
            return False
        self.records.append(proposed)
        self.ids.append(identifier)
        self.accepted = accepted
        self.slots[kind] += 1
        self.min_rate, self.total_rate = min_rate, total_rate
        return True

    def payload(self):
        return hardware.build_batch(self.records), tuple(zip(self.ids, self.accepted))


def plan_live_batches(targets, bandwidth_filter, *, automatic=False):
    """Filter and publish measured bands; plan DDC using the requested capture widths."""
    rows = []
    candidates = []
    seen = set()
    for identifier, target in enumerate(filter(bandwidth_filter.allows, targets), 1):
        state = "待下发"
        bandwidth = target.bandwidth_hz
        if automatic and target.target_type == "wide" and bandwidth > AUTO_FIXED_WIDE_THRESHOLD_HZ:
            bandwidth = hardware.WB_MAX_BW_HZ
        key = (target.target_type, target.center_hz, bandwidth)
        if target.target_type == "wide" and bandwidth > hardware.WB_MAX_BW_HZ:
            state = f"超出硬件采集上限 {hardware.WB_MAX_BW_HZ/1e6:g} MHz，不下发"
        elif target.target_type == "narrow" and bandwidth < hardware.NB_MIN_BW_HZ:
            state = f"硬件不支持：低于最小采集带宽 {hardware.NB_MIN_BW_HZ/1000:g} kHz，不下发"
        elif key in seen:
            state = "重复检测"
        else:
            seen.add(key)
            try:
                # Required wire field: for narrow targets request BW, so the
                # actual output is 4 * BW. Wide targets use board decimation.
                requested = bandwidth if target.target_type == "narrow" else hardware.calc_wb_output_rate_hz(bandwidth)
                record = hardware.make_target(target.target_type, 0, target.center_hz, bandwidth, requested)
                entry, = hardware.predict_ddc_batch_plan([record])["entries"]
                if not entry["accepted"]:
                    raise ValueError(entry["reject_reason"])
            except ValueError as error:
                state = f"硬件不支持：{error}"
            else:
                if bandwidth != target.bandwidth_hz:
                    state = f"待下发 · 采集 {bandwidth/1e6:g} MHz"
                    if bandwidth < target.bandwidth_hz:
                        state += "（未覆盖全带宽）"
                candidates.append((entry["output_rate_hz"], identifier, record))
        rows.append((identifier, target, state))

    batches = []
    for rate, identifier, record in sorted(candidates):
        for batch in batches:
            if batch.try_add(rate, identifier, record):
                break
        else:
            batch = _PendingLiveBatch()
            if not batch.try_add(rate, identifier, record):
                raise RuntimeError("单路任务未能通过批次规划")
            batches.append(batch)
    return rows, [batch.payload() for batch in batches]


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
            data_volume = DataVolume.open(self.config.data_root)
            validate_capture_environment(self.config.recorder, data_volume.capture_directory(), self.config.sudo)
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
            store = RecognitionStore(data_volume=data_volume)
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
                        rows, batches = plan_live_batches(targets, selected_filter, automatic=True)
                        self.targets.emit(rows)
                    measured_bandwidths = {identifier: target.bandwidth_hz for identifier, target, _ in rows}
                else:
                    center, batches = fixed_plan
                round_number += 1
                phase = f"指定识别 · 第 {round_number} 轮" if fixed_plan else "频谱冻结"
                if batches and capture is None:
                    self.status.emit(f"{phase} · 启动 XDMA 采集")
                    capture = self._open_capture(resources, data_volume)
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
                                 channel_type=entry["target_type"], channel_slot=entry["c2h_channel"],
                                 center_hz=center + entry["center_hz"], rf_center_hz=center,
                                 baseband_center_hz=entry["center_hz"], bandwidth_hz=measured_bandwidths[identifier],
                                 capture_bandwidth_hz=entry["bandwidth_hz"]),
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

    def _open_capture(self, resources, data_volume):
        directory = resources.enter_context(tempfile.TemporaryDirectory(prefix="ku115-", dir=data_volume.capture_directory()))
        data_volume.require_path(directory, "XDMA 本轮采集目录")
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
        self._previous_channels = channels
        primary_error = None
        try:
            commit = self.stream.send_target_result(payload, self.cancelled)
            for identifier, entry in lanes:
                self.row_changed.emit(identifier, f"FPGA 已确认 · 采集 4 MiB · ch{entry['c2h_channel']}")
            # Start this budget only after the board confirms the batch.
            files = capture.wait_for_frames(channels, IQ_CAPTURE_TIMEOUT_S,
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
