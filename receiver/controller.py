"""
模式控制器
===========
把 TCP(SCPI) + UDP(数据) 串起来, 对外提供:
    - connect_receiver(ip, local_ip, port)
    - apply_mode(mode, config)   下发 SCPI 并打开对应 UDP 端口
    - start() / stop()           TRAC ON/OFF
    - 信号: spectrumReady / scanReady / fastScanReady / levelReady /
            audioReady / ddcReady / statusMessage / errorOccurred

5 种模式与端口/命令的对应 (依据配置文档 + SCPI 手册):
    FFM   : MODE FIXed ; UDP 8000(MEAS) 8004(IF) ; MED SPECtrum
            （IQ 数据由 IF 通道输出）
    PSCAN : MODE PSCan ; PSCan:MODE NORMal ; UDP 8002(SCAN) ; MED SCAN
    FPSCAN: MODE PSCan ; PSCan:MODE FAST   ; UDP 8012(SCAN) ; MED SCAN
    FSCAN : MODE SWEep ; UDP 8008(SCAN) 8000 8001 ; MED SCAN
    MSCAN : MODE MSCan ; 频点表 MEMory:CONTents ; UDP 8010 8000 8001 ; MED SCAN
    DDC   : MODE FIXed + DDC:CONTents ; UDP 8020(DDC) 8030 8000 ; MED ...
"""

from __future__ import annotations

from concurrent.futures import Future
from dataclasses import dataclass, field
from enum import Enum
import math
from threading import Event, Thread
import time
from typing import List, Optional

from PyQt6 import QtCore

from . import scpi
from .tcp_control import TcpControl, send_control_commands
from .udp_receiver import UdpManager
from .rx_protocol import (
    SpectrumData, ScanData, FastScanData, LevelData, AudioData, DDCData,
)


# ============================================================
# 模式枚举
# ============================================================

class RxMode(Enum):
    FFM = "FFM"
    PSCAN = "PSCAN"
    FPSCAN = "FPSCAN"
    FSCAN = "FSCAN"
    MSCAN = "MSCAN"
    DDC = "DDC"


# ============================================================
# 各模式配置 dataclass
# ============================================================

# 用户确认的实际接收机频谱带宽档位（MHz）。
FFM_SPANS_MHZ = (2, 5, 10, 20, 40, 80, 160, 320)
FFM_MIN_STEP_KHZ = {
    320: 25.0, 160: 12.5, 80: 6.25, 40: 3.125,
    20: 1.5625, 10: .78125, 5: .390625, 2: .390625,
}
FFM_STEPS_KHZ = tuple(sorted(set(FFM_MIN_STEP_KHZ.values()) | {50., 100., 200.}))


def ffm_steps_khz(span_khz):
    minimum = FFM_MIN_STEP_KHZ[span_khz / 1000]
    return tuple(step for step in FFM_STEPS_KHZ if step >= minimum)


RECEIVER_DBUV_TO_DBM_OFFSET = 107  # 50 Ω receiver; hardware data stays in dBµV.
FFM_DEFAULT_REFERENCE_DBM = -20
FFM_DEFAULT_LEVEL_INTERVAL = 10
FPGA_RECEIVER_CHECK_INTERVAL_S = 3.0
FPGA_RECEIVER_SETTLE_S = .25


@dataclass
class FFMConfig:
    # 射频控制参数
    center_mhz: float = 2000.0
    span_khz: float = 320000.0
    step_khz: float = FFM_MIN_STEP_KHZ[320]
    bandwidth_khz: float = 500.0
    ref_level_dbuv: float = FFM_DEFAULT_REFERENCE_DBM + RECEIVER_DBUV_TO_DBM_OFFSET
    level_span_db: float = FFM_DEFAULT_LEVEL_INTERVAL
    xdb_band_db: float = 26.0
    beta_band_pct: float = 0.0
    demod: str = "FM"
    squelch_on: bool = False
    att_auto: bool = False
    if_att_db: float = 0.0
    rf_att_db: float = 0.0
    rf_mode: str = "NORMal"
    measure_time_us: int = 500
    detector: str = "POSitive"
    # 本地显示刷新间隔。
    dpx_refresh_ms: int = 100

    def validate(self):
        """Device bounds from SCPI 2.2; validate before stopping/reconfiguring hardware."""
        bounds = (
            ("中心频率（MHz）", self.center_mhz, 0, 8000),
            ("频谱带宽（kHz）", self.span_khz, 0, 320_000),
            ("解调带宽（kHz）", self.bandwidth_khz, 1.5, 500),
            ("参考电平（dBµV）", self.ref_level_dbuv, -256, 256),
            ("电平跨度（dB/格）", self.level_span_db, 1, 50),
            ("XdB 带宽（dB）", self.xdb_band_db, 0, 100),
            ("β% 带宽（%）", self.beta_band_pct, 0, 99.9),
            ("射频衰减（dB）", self.rf_att_db, 0, 50),
            ("中频衰减（dB）", self.if_att_db, 0, 50),
            ("测量时间（µs）", self.measure_time_us, 0, 10_000_000),
        )
        for label, value, low, high in bounds:
            if not math.isfinite(value) or not low <= value <= high:
                raise ValueError(f"{label}范围为 {low:g}～{high:g}")
        if self.span_khz not in tuple(mhz * 1000 for mhz in FFM_SPANS_MHZ):
            raise ValueError("频谱带宽仅支持 2、5、10、20、40、80、160、320 MHz")
        if self.step_khz not in ffm_steps_khz(self.span_khz):
            raise ValueError(f"频谱步进不在 {self.span_khz / 1000:g} MHz 带宽的可选档位内")
        if self.span_khz > 0 and self.bandwidth_khz > self.span_khz:
            raise ValueError("解调带宽不能大于频谱带宽")


@dataclass
class PScanConfig:
    start_mhz: float = 88.0
    stop_mhz: float = 108.0
    step_khz: float = 25.0
    ref_level_dbuv: float = 80.0
    level_span_db: float = 10.0
    if_att_db: float = 0.0
    rf_att_db: float = 0.0
    rf_mode: str = "NORMal"
    att_auto: bool = True
    fast: bool = False           # True -> FPSCAN


@dataclass
class FScanConfig:
    start_mhz: float = 88.0
    stop_mhz: float = 108.0
    step_khz: float = 25.0
    bandwidth_khz: float = 120.0
    ref_level_dbuv: float = 80.0
    level_span_db: float = 10.0
    threshold_dbuv: float = 10.0
    dwell_s: float = 0.1
    if_att_db: float = 0.0
    rf_att_db: float = 0.0
    demod: str = "FM"


@dataclass
class MScanChannel:
    idx: int
    freq_mhz: float
    bw_khz: float
    demod: str = "FM"


@dataclass
class MScanConfig:
    channels: List[MScanChannel] = field(default_factory=list)
    ref_level_dbuv: float = 80.0
    level_span_db: float = 10.0
    threshold_dbuv: float = 10.0
    dwell_s: float = 0.1
    if_att_db: float = 0.0
    rf_att_db: float = 0.0


@dataclass
class DDCChannel:
    idx: int
    freq_mhz: float
    bw_khz: float
    demod: str = "FM"
    media: List[str] = field(default_factory=lambda: ["LEV", "SPECtrum", "AUDio"])


@dataclass
class DDCConfig:
    center_mhz: float = 101.7
    span_khz: float = 1000.0
    channels: List[DDCChannel] = field(default_factory=list)
    ref_level_dbuv: float = 80.0
    level_span_db: float = 10.0


# ============================================================
# 模式 -> UDP 端口
# ============================================================

MODE_PORTS = {
    RxMode.FFM:    [8000, 8004],
    RxMode.PSCAN:  [8002],
    RxMode.FPSCAN: [8012],
    RxMode.FSCAN:  [8008, 8000, 8001],
    RxMode.MSCAN:  [8010, 8000, 8001],
    RxMode.DDC:    [8020, 8030, 8000],
}


# ============================================================
# 控制器
# ============================================================

class ReceiverController(QtCore.QObject):
    # 数据信号
    spectrumReady = QtCore.pyqtSignal(object)    # SpectrumData
    scanReady = QtCore.pyqtSignal(object)        # ScanData
    fastScanReady = QtCore.pyqtSignal(object)    # FastScanData
    levelReady = QtCore.pyqtSignal(object)       # LevelData
    audioReady = QtCore.pyqtSignal(object)       # AudioData
    ddcReady = QtCore.pyqtSignal(object)         # DDCData

    # 状态信号
    connectedChanged = QtCore.pyqtSignal(bool)
    modeChanged = QtCore.pyqtSignal(object)      # RxMode
    runningChanged = QtCore.pyqtSignal(bool)
    statusMessage = QtCore.pyqtSignal(str)
    errorOccurred = QtCore.pyqtSignal(str)
    recognitionFilterChanged = QtCore.pyqtSignal(object)
    recognitionTargetsReady = QtCore.pyqtSignal(object)
    fpgaSpectrumReady = QtCore.pyqtSignal(object)
    fpgaStreamChanged = QtCore.pyqtSignal(bool)
    fpgaRfChanged = QtCore.pyqtSignal(bool)

    def __init__(self, parent: Optional[QtCore.QObject] = None):
        super().__init__(parent)
        self.tcp = TcpControl(self)
        self.udp = UdpManager(parent=self)

        self._local_ip = "192.168.0.120"
        self._tcp_port = 5025
        self._mode: Optional[RxMode] = None
        self._running = False
        from fpga_closed_loop import TargetFilter
        self.recognition_filter = TargetFilter()
        self.recognition_rate_multiplier = 4.0
        self._recognition_source = None
        self._fpga_udp = None
        self._fpga_receiver_endpoint = None
        self._fpga_receiver_config = None
        self._fpga_receiver_job = None
        self._fpga_receiver_cancelled = Event()
        self._fpga_next_check = 0.0
        self._fpga_settle_until = None
        self._fpga_rf_configured = False
        self._fpga_tune_error = None
        self._fpga_control = None
        self._fpga_worker = None
        self._fpga_stop_requested = False
        self._fpga_wait_since = None
        self._fpga_timer = QtCore.QTimer(self)
        self._fpga_timer.setInterval(25)
        self._fpga_timer.timeout.connect(self._poll_fpga_udp)

        self.tcp.connected.connect(lambda: self.connectedChanged.emit(True))
        self.tcp.disconnected.connect(self._on_receiver_disconnected)
        self.tcp.errorOccurred.connect(self.errorOccurred)
        self.tcp.responseReceived.connect(
            lambda s: self.statusMessage.emit(f"[RX响应] {s}"))

        self.udp.dataReceived.connect(self._on_udp_data)
        self.udp.errorOccurred.connect(self.errorOccurred)

    def set_recognition_filter(self, selected_filter):
        self.recognition_filter = selected_filter
        if self._recognition_source is not None:
            self._recognition_source.set_bandwidth_filter(
                selected_filter.bandwidth_min_hz, selected_filter.bandwidth_max_hz)
        self.recognitionFilterChanged.emit(selected_filter)

    def bind_recognition_source(self, source):
        """Bind an existing FPGA owner; never open a second set of DMA readers."""
        self._recognition_source = source
        self.set_recognition_filter(self.recognition_filter)
        self.set_recognition_rate_multiplier(self.recognition_rate_multiplier)

    def set_recognition_rate_multiplier(self, multiplier):
        self.recognition_rate_multiplier = multiplier
        source = self._recognition_source
        if source is not None and hasattr(source, 'set_iq_rate_multiplier'):
            source.set_iq_rate_multiplier(multiplier)

    # -------- 连接 --------

    def connect_receiver(self, ip: str, local_ip: str,
                         tcp_port: int = 5025) -> None:
        if self._fpga_worker is not None:
            self.errorOccurred.emit("请先停止 FPGA 识别，再切换接收机连接")
            return
        if self.fpga_udp_active:
            self.disconnect_receiver()
        self._local_ip = local_ip
        self._tcp_port = tcp_port
        self.statusMessage.emit(f"连接接收机 {ip}:{tcp_port} ...")
        self.tcp.connect_to(ip, tcp_port)

    def disconnect_receiver(self) -> None:
        self.stop()
        self.udp.close_all()
        self.tcp.close()

    @QtCore.pyqtSlot()
    def _on_receiver_disconnected(self):
        if not self.fpga_udp_active:
            self.stop()
            self.connectedChanged.emit(False)

    def is_connected(self) -> bool:
        return self.fpga_udp_active or self.tcp.is_connected()

    @property
    def fpga_udp_active(self) -> bool:
        return self._fpga_udp is not None

    @property
    def fpga_baseband_only(self) -> bool:
        return self._fpga_receiver_config is not None and not self._fpga_rf_configured

    @property
    def fpga_rf_configured(self) -> bool:
        return self._fpga_rf_configured

    def connect_fpga_udp(self, board, listen, *, receiver_endpoint, mask=3, board_tx_port=None) -> bool:
        from .kudp_receiver import KudpSpectrumReceiver

        if self._fpga_worker is not None:
            self.errorOccurred.emit("请先停止 FPGA 识别，再更改连接")
            return False
        self.disconnect_receiver()
        try:
            self._fpga_udp = KudpSpectrumReceiver(board, listen, mask=mask, board_tx_port=board_tx_port)
        except OSError as error:
            self.errorOccurred.emit(f"FPGA UDP 启动失败：{error}")
            return False
        self._fpga_receiver_endpoint = receiver_endpoint
        self._fpga_rf_configured = False
        self._fpga_udp.freeze_spectra(True)
        self._mode = RxMode.FFM
        self._running = True
        self.fpgaStreamChanged.emit(True)
        self.connectedChanged.emit(True)
        self.runningChanged.emit(True)
        self.statusMessage.emit(f"已订阅 FPGA {board[0]}:{board[1]}，等待接收机调谐")
        self._fpga_timer.start()
        return True

    def _poll_fpga_udp(self):
        stream = self._fpga_udp
        if stream is None:
            return
        if stream.error is not None:
            if self._fpga_stop_requested:
                return
            self._stop_internal()
            self.errorOccurred.emit(f"FPGA UDP 接收失败：{stream.error}")
            return
        now = time.monotonic()
        self._poll_fpga_receiver(now)
        if self._fpga_settle_until is not None and now >= self._fpga_settle_until:
            self._fpga_settle_until = None
            self._fpga_rf_configured = self._fpga_tune_error is None
            stream.freeze_spectra(False)
            self._fpga_wait_since = now
            if self._fpga_rf_configured:
                self.fpgaRfChanged.emit(True)
        if stream.spectra_frozen:
            return
        frame = stream.take_frame()
        if frame is not None:
            if self._fpga_wait_since is not None:
                self.statusMessage.emit(self._fpga_tune_error or "正在接收 FPGA UDP 频谱")
            self._fpga_wait_since = None
            self._fpga_last_frame = now
            self.fpgaSpectrumReady.emit(frame)
        elif self._fpga_wait_since is None and now - self._fpga_last_frame > 2:
            self._fpga_wait_since = now
            self.statusMessage.emit("FPGA UDP 暂无完整频谱，检查网络和监听端口")
        elif self._fpga_wait_since is not None and now - self._fpga_wait_since > 2:
            self._fpga_wait_since = now
            self.statusMessage.emit("FPGA UDP 尚未收到完整频谱，检查网络和监听端口")

    def set_fpga_narrow_dc_filter(self, enabled):
        if self._fpga_udp is not None:
            self._fpga_udp.suppress_narrow_dc = enabled

    @property
    def fpga_recognizing(self):
        return self._fpga_worker is not None

    def create_fpga_recognition(self, config):
        from .fpga_recognition import FPGARecognitionWorker
        from .kudp_receiver import KudpSpectrumReceiver

        if self._fpga_worker is not None:
            raise RuntimeError("已有识别任务")
        if not self.is_connected() or self._mode != RxMode.FFM or not self._running:
            raise RuntimeError("请先连接接收机或订阅 FPGA UDP 频谱")
        stream = self._fpga_udp
        if stream is not None:
            if not self._fpga_rf_configured:
                raise RuntimeError("FPGA UDP 尚未完成接收机调谐，请应用配置并等待频谱")
            # Use the active subscription's socket and session for RESULT/ACK.
            worker = FPGARecognitionWorker(stream, config, self, spectrum_source="fpga_udp")
            stream.defer_detection = True
            stream.confirm_narrow = config.manual_rf_targets is None
        else:
            # RF receiver mode still uses a dedicated FPGA control-only session.
            control = KudpSpectrumReceiver(config.board, config.listen, mask=1,
                                           board_tx_port=config.board_tx_port, control_only=True)
            try:
                worker = FPGARecognitionWorker(control, config, self)
            except Exception:
                control.close()
                raise
            self._fpga_control = control
        self._fpga_worker = worker
        worker.stopped.connect(self._fpga_recognition_stopped)
        return worker

    def freeze_receiver_spectrum(self, frozen):
        self.udp.freeze_spectra(frozen)

    def freeze_recognition_spectrum(self, frozen):
        if self._fpga_udp is not None:
            self._fpga_udp.freeze_spectra(frozen)
            if not frozen:
                self._fpga_wait_since = time.monotonic()
        else:
            self.freeze_receiver_spectrum(frozen)

    @QtCore.pyqtSlot(str)
    def _fpga_recognition_stopped(self, error):
        self._fpga_worker = None
        control, self._fpga_control = self._fpga_control, None
        if control is not None:
            control.close()
        if self._fpga_stop_requested:
            self._fpga_stop_requested = False
            self._stop_internal()
        elif self._fpga_udp is not None:
            self._fpga_udp.defer_detection = False
            self._fpga_udp.confirm_narrow = False
            self.freeze_recognition_spectrum(False)
        elif not error:
            self.freeze_receiver_spectrum(False)

    @property
    def current_mode(self) -> Optional[RxMode]:
        return self._mode

    # -------- 模式下发 --------

    def apply_mode(self, mode: RxMode, config) -> bool:
        if self._fpga_worker is not None:
            self.errorOccurred.emit("请先停止实时识别，再应用接收机配置")
            return False
        if mode == RxMode.FFM:
            try:
                config.validate()
            except ValueError as error:
                self.errorOccurred.emit(str(error))
                return False
        if not self.is_connected():
            self.errorOccurred.emit("未连接接收机, 无法切换模式")
            return False

        if self.fpga_udp_active:
            if mode != RxMode.FFM:
                self.errorOccurred.emit("FPGA UDP 仅支持定频监视")
                return False
            self._fpga_receiver_config = config
            self._fpga_receiver_cancelled.set()
            self._fpga_rf_configured = False
            self._fpga_tune_error = None
            self._fpga_settle_until = None
            self._fpga_next_check = 0.0
            self._fpga_udp.freeze_spectra(True)
            self.statusMessage.emit("正在配置接收机定频测量")
            return True

        # 切模式前停止当前业务
        self._stop_internal()
        self.tcp.send(scpi.trace_udp_delete_all())

        # 端口差量处理: 关掉新模式不用的, 保留共用的, 打开新增的
        new_ports = set(MODE_PORTS[mode])
        for p in self.udp.active_ports():
            if p not in new_ports:
                self.udp.close_port(p)
        self.udp.open_ports(sorted(new_ports))

        if mode == RxMode.FFM:
            self._apply_ffm(config)
        elif mode in (RxMode.PSCAN, RxMode.FPSCAN):
            self._apply_pscan(mode, config)
        elif mode == RxMode.FSCAN:
            self._apply_fscan(config)
        elif mode == RxMode.MSCAN:
            self._apply_mscan(config)
        elif mode == RxMode.DDC:
            self._apply_ddc(config)

        self._mode = mode
        self.modeChanged.emit(mode)
        self.statusMessage.emit("已应用接收机配置" if mode == RxMode.FFM else f"已切换到 {mode.value} 模式")
        return True

    @classmethod
    def _check_fpga_receiver(cls, endpoint, config: FFMConfig, *, tune: bool, cancelled):
        # A cold receiver needs the same setup and measurement start as FFM.
        commands = [scpi.trace_off(), *cls._ffm_commands(config), scpi.trace_on()] if tune else ()
        readback = send_control_commands(endpoint, commands, cancelled=cancelled,
                                         queries=(scpi.freq_center_query(), scpi.freq_span_query()))
        try:
            center_hz, span_hz = map(float, readback)
        except ValueError as error:
            raise OSError(f"接收机频段读回格式无效：{readback!r}") from error
        requested_center_hz = round(config.center_mhz * 1e6)
        requested_span_hz = round(config.span_khz * 1e3)
        if (not math.isclose(center_hz, requested_center_hz, rel_tol=0, abs_tol=1)
                or not math.isclose(span_hz, requested_span_hz, rel_tol=0, abs_tol=1)):
            raise OSError(f"接收机读回中心 {center_hz / 1e6:.6f} MHz、跨度 {span_hz / 1e6:.6f} MHz，"
                          f"与设置的 {requested_center_hz / 1e6:.6f} MHz、"
                          f"{requested_span_hz / 1e6:.6f} MHz 不一致")

    def _poll_fpga_receiver(self, now):
        stream, config = self._fpga_udp, self._fpga_receiver_config
        endpoint = self._fpga_receiver_endpoint
        if self._fpga_receiver_job is not None:
            future, job_stream, job_config, tune = self._fpga_receiver_job
            if not future.done():
                return
            self._fpga_receiver_job = None
            if (job_stream is stream and job_config is config and not self._fpga_stop_requested
                    and not self._fpga_receiver_cancelled.is_set()):
                self._fpga_next_check = now + FPGA_RECEIVER_CHECK_INTERVAL_S
                try:
                    future.result()
                except Exception as error:
                    message = (f"接收机调谐未确认（{endpoint[0]}:{endpoint[1]}），"
                               f"自动重试中：{error}")
                    if message != self._fpga_tune_error:
                        first_failure = self._fpga_tune_error is None
                        self._fpga_tune_error = message
                        self._fpga_rf_configured = False
                        if first_failure:
                            self._fpga_settle_until = now
                            self.fpgaRfChanged.emit(False)
                        if self._fpga_worker is not None:
                            self._fpga_worker.cancelled.set()
                        self.errorOccurred.emit(message)
                else:
                    if tune:
                        self._fpga_tune_error = None
                        # Discard pre-tune spectra and keep the FPGA UDP/ACK session.
                        stream.freeze_spectra(True)
                        self._fpga_settle_until = now + FPGA_RECEIVER_SETTLE_S
                        self.statusMessage.emit(f"接收机已确认中心 {config.center_mhz:g} MHz、"
                                                f"跨度 {config.span_khz / 1000:g} MHz，等待 FPGA 新频谱")
        if config is None or now < self._fpga_next_check or self._fpga_settle_until is not None:
            return
        tune = not self._fpga_rf_configured
        if self._fpga_stop_requested or (tune and self._fpga_worker is not None):
            return

        future = Future()
        cancelled = self._fpga_receiver_cancelled = Event()
        self._fpga_receiver_job = (future, stream, config, tune)

        def check():
            try:
                self._check_fpga_receiver(endpoint, config, tune=tune, cancelled=cancelled)
            except Exception as error:
                future.set_exception(error)
            else:
                future.set_result(None)

        Thread(target=check, name="fpga-receiver-control", daemon=True).start()

    def _udp(self, port: int, channel: str) -> str:
        return scpi.trace_udp(self._local_ip, port, channel)

    # ---- FFM ----
    def _apply_ffm(self, c: FFMConfig) -> None:
        c.validate()
        udp_commands = (self._udp(8000, "MEAS"), self._udp(8004, "IF"))
        self.tcp.send_many(self._ffm_commands(c, udp_commands=udp_commands))

    @staticmethod
    def _ffm_commands(c: FFMConfig, *, udp_commands=()):
        cmds = [
            scpi.freq_mode(scpi.MODE_FIXED),
            scpi.freq_center(c.center_mhz),
            scpi.freq_span(c.span_khz),
            scpi.bandwidth(c.bandwidth_khz),
            scpi.demodulation(c.demod),
            scpi.detector(c.detector),
            scpi.att_auto(c.att_auto),
            scpi.squelch(c.squelch_on),
            scpi.meas_time_auto(False),
            scpi.meas_time(c.measure_time_us / 1000.0),
            scpi.bandwidth_xdb(c.xdb_band_db),
            scpi.bandwidth_beta(c.beta_band_pct),
            # IQ 不属于 TRAC:MED；注册 IF 通道后由 8004 输出。
            *udp_commands,
            scpi.trace_media(["SPECtrum"]),
        ]
        if not c.att_auto:
            cmds += [scpi.att_if(c.if_att_db), scpi.att_rf(c.rf_att_db)]
        cmds.append(scpi.att_rf_mode(c.rf_mode))
        return cmds

    # ---- PSCAN / FPSCAN ----
    def _apply_pscan(self, mode: RxMode, c: PScanConfig) -> None:
        is_fast = (mode == RxMode.FPSCAN) or c.fast
        port = 8012 if is_fast else 8002
        cmds = [
            scpi.freq_mode(scpi.MODE_PSCAN),
            scpi.pscan_submode("FAST" if is_fast else "NORMal"),
            scpi.freq_start(c.start_mhz),
            scpi.freq_stop(c.stop_mhz),
            scpi.freq_step(c.step_khz),
            scpi.att_auto(c.att_auto),
        ]
        if not c.att_auto:
            cmds += [scpi.att_if(c.if_att_db), scpi.att_rf(c.rf_att_db)]
        cmds += [
            scpi.att_rf_mode(c.rf_mode),
            self._udp(port, "SCAN"),
            scpi.trace_media(["SCAN"]),
        ]
        self.tcp.send_many(cmds)

    # ---- FSCAN ----
    def _apply_fscan(self, c: FScanConfig) -> None:
        cmds = [
            scpi.freq_mode(scpi.MODE_SWEEP),
            scpi.freq_start(c.start_mhz),
            scpi.freq_stop(c.stop_mhz),
            scpi.freq_step(c.step_khz),
            scpi.bandwidth(c.bandwidth_khz),
            scpi.demodulation(c.demod),
            scpi.threshold(c.threshold_dbuv),
            scpi.dwell(c.dwell_s),
            scpi.att_if(c.if_att_db),
            scpi.att_rf(c.rf_att_db),
            self._udp(8008, "SCAN"),
            self._udp(8000, "MEAS"),
            self._udp(8001, "AUD"),
            scpi.trace_media(["SCAN", "LEVel", "SPECtrum"]),
        ]
        self.tcp.send_many(cmds)

    # ---- MSCAN ----
    def _apply_mscan(self, c: MScanConfig) -> None:
        cmds = [scpi.freq_mode(scpi.MODE_MSCAN)]
        for ch in c.channels:
            cmds.append(scpi.memory_contents(ch.idx, ch.freq_mhz, ch.bw_khz, ch.demod))
        cmds += [
            scpi.mscan_count(len(c.channels)),
            scpi.threshold(c.threshold_dbuv),
            scpi.dwell(c.dwell_s),
            scpi.att_if(c.if_att_db),
            scpi.att_rf(c.rf_att_db),
            self._udp(8010, "SCAN"),
            self._udp(8000, "MEAS"),
            self._udp(8001, "AUD"),
            scpi.trace_media(["SCAN", "LEVel"]),
        ]
        self.tcp.send_many(cmds)

    # ---- DDC ----
    def _apply_ddc(self, c: DDCConfig) -> None:
        cmds = [
            scpi.freq_mode(scpi.MODE_FIXED),    # DDC 在 FIX 下有效
            scpi.freq_center(c.center_mhz),
            scpi.freq_span(c.span_khz),
            scpi.ddc_close_all(),
        ]
        for ch in c.channels:
            cmds.append(scpi.ddc_contents(
                ch.idx, ch.freq_mhz, ch.bw_khz, ch.demod, ch.media))
        cmds += [
            self._udp(8020, "DDC"),
            self._udp(8030, "DDC"),
            self._udp(8000, "MEAS"),
            scpi.trace_media(["LEVel", "SPECtrum"]),
        ]
        self.tcp.send_many(cmds)

    # -------- 启停 --------

    def start(self) -> None:
        if self.fpga_udp_active:
            return
        if not self.is_connected():
            self.errorOccurred.emit("未连接, 无法开始")
            return
        self.tcp.send(scpi.trace_on())
        self._running = True
        self.runningChanged.emit(True)
        self.statusMessage.emit("业务数据已开始 (TRAC ON)")

    def stop(self) -> None:
        self._stop_internal()

    def _stop_internal(self) -> None:
        if self._fpga_worker is not None:
            self._fpga_stop_requested = True
            self._fpga_worker.cancelled.set()
            self.statusMessage.emit("正在停止 FPGA 识别及 XDMA 采集…")
            return
        if self.fpga_udp_active:
            self._fpga_timer.stop()
            self._fpga_receiver_cancelled.set()
            stream, self._fpga_udp = self._fpga_udp, None
            self._fpga_receiver_endpoint = None
            self._fpga_receiver_config = None
            self._fpga_settle_until = None
            self._fpga_rf_configured = False
            self._fpga_tune_error = None
            stream.close()
            self._running = False
            self.fpgaStreamChanged.emit(False)
            self.runningChanged.emit(False)
            self.connectedChanged.emit(False)
            self.statusMessage.emit("已停止 FPGA UDP 频谱订阅")
            return
        if self.tcp.is_connected():
            self.tcp.send(scpi.trace_off())
        self.freeze_receiver_spectrum(False)
        if self._running:
            self._running = False
            self.runningChanged.emit(False)
            self.statusMessage.emit("业务数据已停止 (TRAC OFF)")

    @property
    def running(self) -> bool:
        return self._running

    # -------- UDP 数据分发 --------

    @QtCore.pyqtSlot(int, object)
    def _on_udp_data(self, port: int, obj) -> None:
        if isinstance(obj, FastScanData):
            self.fastScanReady.emit(obj)
        elif isinstance(obj, ScanData):
            self.scanReady.emit(obj)
        elif isinstance(obj, SpectrumData):
            if self.udp.accepts_spectrum(obj.received_at):
                self.spectrumReady.emit(obj)
        elif isinstance(obj, LevelData):
            self.levelReady.emit(obj)
        elif isinstance(obj, AudioData):
            self.audioReady.emit(obj)
        elif isinstance(obj, DDCData):
            self.ddcReady.emit(obj)
        # RawData 等忽略

    def get_stats(self) -> dict:
        return {
            "connected": self.is_connected(),
            "mode": self._mode.value if self._mode else None,
            "running": self._running,
            "udp_ports": self.udp.active_ports(),
            "udp_stats": self.udp.get_stats(),
        }
