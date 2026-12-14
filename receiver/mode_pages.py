"""
模式专用页面
=============
每个模式一个完整页面: 左侧 pyqtgraph 显示区 + 右侧参数面板.
菜单切换模式时, 主窗口中央 QStackedWidget 切到对应页.

每页:
  - 自带该模式的显示部件 (来自 mode_views)
  - 复用 mode_panels 的参数面板 (右侧)
  - 右侧参数上方有 应用配置 / 暂停 / 停止
  - 订阅 controller 的数据信号, 只处理本模式相关数据
  - get_config() / mode 属性给上层下发用
"""

from __future__ import annotations

from pathlib import Path

from PyQt6 import QtCore, QtGui, QtWidgets

import math
import numpy as np
import pyqtgraph as pg

from .controller import RECEIVER_DBUV_TO_DBM_OFFSET, ReceiverController, RxMode
from .ffm_spectrum import FFMSpectrumPlot, TraceProcessor, constrain_frequency_view, reference_level_for_frame
from .inputs import NumberInput, NoWheelComboBox
from .kudp_protocol import NB
from .theme import APP_STYLE
from .recognition_controls import RecognitionBandwidth
from .mode_panels import (
    FFMPanel, PScanPanel, FScanPanel, MScanPanel, DDCPanel,
)
from .mode_views import (
    SpectrumPlot, WaterfallPlot, ScanPlot, FastScanPlot, ChannelBars,
)
from .rx_protocol import (
    SpectrumData, SpectrumStitcher, ScanData, FastScanData, LevelData, DDCData,
)


PAGE_STYLE = APP_STYLE


class _BasePage(QtWidgets.QWidget):
    """页面基类: 左显示区 + 右侧动作与参数。"""

    mode: RxMode = None
    title: str = ""

    def __init__(self, controller: ReceiverController, parent=None):
        super().__init__(parent)
        self.controller = controller
        self.setObjectName("receiverPage")
        self.setStyleSheet(PAGE_STYLE)

        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(6)

        # 主体: 左显示 | 右侧动作与参数
        split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        self.main_splitter = split
        self.display_area = self._build_display()
        split.addWidget(self.display_area)

        self.right_sidebar = QtWidgets.QWidget()
        self.right_sidebar.setObjectName("receiverSidebar")
        self.right_sidebar.setMinimumWidth(0)
        self.right_sidebar.setMaximumWidth(440)
        right_layout = QtWidgets.QVBoxLayout(self.right_sidebar)
        right_layout.setContentsMargins(0, 0, 0, 0)
        right_layout.setSpacing(8)

        action_bar = QtWidgets.QWidget()
        actions = QtWidgets.QHBoxLayout(action_bar)
        actions.setContentsMargins(8, 0, 8, 0)
        actions.setSpacing(6)
        self.btn_apply = QtWidgets.QPushButton("应用配置")
        self.btn_apply.setObjectName("primary")
        self.btn_pause = QtWidgets.QPushButton("暂停")
        self.btn_pause.setCheckable(True)
        self.btn_stop = QtWidgets.QPushButton("停止")
        self.btn_stop.setObjectName("danger")
        for button in (self.btn_apply, self.btn_pause, self.btn_stop):
            button.setSizePolicy(
                QtWidgets.QSizePolicy.Policy.Fixed,
                QtWidgets.QSizePolicy.Policy.Fixed)
        actions.addWidget(self.btn_apply)
        actions.addWidget(self.btn_pause)
        actions.addWidget(self.btn_stop)
        actions.addStretch(1)

        self.panel = self._build_panel()
        right_layout.addWidget(self._sidebar_content(self._scroll_panel(self.panel), action_bar), 1)
        split.addWidget(self.right_sidebar)
        split.setStretchFactor(0, 4)
        split.setStretchFactor(1, 1)
        split.setSizes([1060, 330])
        split.setCollapsible(0, False)
        split.setCollapsible(1, True)
        root.addWidget(split, 1)

        self._display_paused = False
        self.btn_apply.clicked.connect(self._on_start)
        self.btn_pause.toggled.connect(self._set_display_paused)
        self.btn_stop.clicked.connect(self._stop)

        self._connect_signals()
        self.set_enabled_actions(False)

    @staticmethod
    def _scroll_panel(panel):
        right = QtWidgets.QScrollArea()
        right.setWidgetResizable(True)
        right.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        right.setFrameShape(QtWidgets.QFrame.Shape.NoFrame)
        right.setWidget(panel)
        return right

    def _sidebar_content(self, monitor, action_bar):
        page = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(action_bar)
        layout.addWidget(monitor, 1)
        return page

    # 子类实现
    def _build_display(self) -> QtWidgets.QWidget: ...
    def _build_panel(self) -> QtWidgets.QWidget: ...
    def _connect_signals(self): ...

    def get_config(self):
        return self.panel.get_config()

    def apply_mode(self) -> RxMode:
        """返回实际下发的 mode (PSCAN/FPSCAN 可能由复选覆盖)"""
        return self.mode

    def _on_apply(self):
        self.controller.apply_mode(self.apply_mode(), self.get_config())

    def _on_start(self):
        self._set_display_paused(False)
        applied = self._on_apply()
        if applied is not False and self.controller.is_connected():
            self.controller.start()

    def _stop(self):
        self._set_display_paused(False)
        self.controller.stop()

    def _set_display_paused(self, paused: bool):
        self._display_paused = bool(paused)
        self.btn_pause.blockSignals(True)
        self.btn_pause.setChecked(self._display_paused)
        self.btn_pause.setText("继续" if self._display_paused else "暂停")
        self.btn_pause.blockSignals(False)

    def set_enabled_actions(self, connected: bool):
        self.btn_apply.setEnabled(connected)
        self.btn_pause.setEnabled(False)
        self.btn_stop.setEnabled(False)
        if not connected:
            self._set_display_paused(False)


# ============================================================
# FFM: 频谱 + 瀑布
# ============================================================

class FFMPage(_BasePage):
    mode = RxMode.FFM
    title = ""
    TARGET_COLORS = {"narrow": "#44bfff", "wide": "#ffa64d"}

    def _build_display(self):
        w = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(w)
        layout.setContentsMargins(0, 0, 0, 0)
        toolbar = QtWidgets.QHBoxLayout()
        toolbar.addWidget(QtWidgets.QLabel("迹线"))
        self.trace_mode = NoWheelComboBox()
        self.trace_mode.addItems(TraceProcessor.MODES)
        self.trace_mode.setFixedWidth(128)
        toolbar.addWidget(self.trace_mode)
        self.average_label = QtWidgets.QLabel("平均次数")
        self.average_count = NumberInput(2, 100, 10, name="平均次数", decimals=0)
        self.average_count.setMaximumWidth(75)
        self.average_count.setToolTip("最近 N 帧在线性功率域平均")
        toolbar.addWidget(self.average_label)
        toolbar.addWidget(self.average_count)
        self.average_label.hide()
        self.average_count.hide()
        toolbar.addStretch()
        self.show_recognition = QtWidgets.QCheckBox("显示识别标记")
        self.show_recognition.setToolTip("只切换频谱标记，不影响识别和信号列表")
        toolbar.addWidget(self.show_recognition)
        self.show_waterfall = QtWidgets.QCheckBox("显示瀑布图")
        toolbar.addWidget(self.show_waterfall)
        self.auto_adjust = QtWidgets.QPushButton("自动调整")
        self.auto_adjust.setToolTip("按当前频谱调整参考电平；保持横向缩放、标称间隔和间隔数量")
        toolbar.addWidget(self.auto_adjust)
        for text, step in (("↑", 1), ("↓", -1)):
            button = QtWidgets.QToolButton()
            button.setText(text)
            button.setToolTip("参考电平上调一格" if step > 0 else "参考电平下调一格")
            button.clicked.connect(lambda _checked=False, direction=step: self._shift_reference(direction))
            toolbar.addWidget(button)
        layout.addLayout(toolbar)

        split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        self._ffm_vertical_splitter = split
        self.spectrum = FFMSpectrumPlot()
        self.waterfall = WaterfallPlot(history_rows=200, display_bins=2048)
        self.waterfall.setBackground("#050a11")
        self.waterfall.getAxis("left").setWidth(72)
        self.waterfall.setXLink(self.spectrum)
        split.addWidget(self.spectrum)
        split.addWidget(self.waterfall)
        split.setCollapsible(0, False)
        split.setCollapsible(1, False)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        split.setSizes([450, 300])
        self.fpga_table = QtWidgets.QTableWidget(0, 5)
        self.fpga_table.setHorizontalHeaderLabels(["编号", "射频中心 (MHz)", "带宽 (MHz)", "类型", "进度 / 识别结果"])
        self.fpga_table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.fpga_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.fpga_table.verticalHeader().setVisible(False)
        self.fpga_table.horizontalHeader().setStretchLastSection(True)
        split.addWidget(self.fpga_table)
        split.setStretchFactor(2, 1)
        self.fpga_table.hide()
        self.waterfall.hide()
        self.show_waterfall.toggled.connect(self.waterfall.setVisible)
        layout.addWidget(split, 1)
        self.trace_mode.currentTextChanged.connect(self._trace_mode_changed)
        self.average_count.editingFinished.connect(self._average_changed)
        self.auto_adjust.clicked.connect(self._auto_adjust)
        return w

    def _build_panel(self):
        from recognition_settings import selected_checkpoint
        from .manual_targets import ManualTargetsEditor

        panel = FFMPanel()
        self.recognition_panel = QtWidgets.QWidget()
        layout = QtWidgets.QVBoxLayout(self.recognition_panel)
        self.model_import = QtWidgets.QPushButton("导入模型…")
        self.model_import.clicked.connect(self._import_model)
        self.model_status = QtWidgets.QLabel()
        self.model_status.setWordWrap(True)
        self.model_status.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self.model_status.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        self._checkpoint = selected_checkpoint()
        self._show_checkpoint(self._checkpoint)
        layout.addWidget(self.model_import)
        layout.addWidget(self.model_status)
        mode_row = QtWidgets.QFormLayout()
        self.task_mode = NoWheelComboBox()
        self.task_mode.addItem("自动检测（循环）", False)
        self.task_mode.addItem("指定信号（循环）", True)
        mode_row.addRow("识别方式", self.task_mode)
        layout.addLayout(mode_row)
        self.recognition_bandwidth = RecognitionBandwidth(hardware=True)
        self.recognition_bandwidth.changed.connect(self._apply_live_bandwidth_filter)
        layout.addWidget(self.recognition_bandwidth)
        self.manual_targets = ManualTargetsEditor()
        self.manual_targets.hide()
        layout.addWidget(self.manual_targets)
        self.task_mode.currentIndexChanged.connect(self._recognition_mode_changed)
        self.fpga_dc_filter = QtWidgets.QCheckBox('抑制子通道直流尖峰')
        self.fpga_dc_filter.setToolTip('细频谱出现周期性尖峰时，只修正各子通道的零频点。取消勾选可核对原始谱。')
        self.fpga_dc_filter.toggled.connect(self.controller.set_fpga_narrow_dc_filter)
        self.fpga_dc_filter.hide()
        panel.layout().insertWidget(0, self.fpga_dc_filter)
        self.fpga_stream_info = QtWidgets.QLabel()
        self.fpga_stream_info.setWordWrap(True)
        self.fpga_stream_info.hide()
        layout.addWidget(self.fpga_stream_info)
        self.recognition_status = QtWidgets.QLabel()
        self.recognition_status.setWordWrap(True)
        self.recognition_status.hide()
        layout.addWidget(self.recognition_status)
        self.fpga_recognition_button = QtWidgets.QPushButton("启动实时识别")
        self.fpga_recognition_button.clicked.connect(self._toggle_fpga_recognition)
        self.fpga_recognition_button.setEnabled(False)
        layout.addWidget(self.fpga_recognition_button)
        layout.addStretch(1)
        return panel

    def _sidebar_content(self, monitor, action_bar):
        self.sidebar_tabs = QtWidgets.QTabWidget()
        self.monitor_tab = super()._sidebar_content(monitor, action_bar)
        self.monitor_tab.layout().setContentsMargins(0, 10, 0, 0)
        self.sidebar_tabs.addTab(self.monitor_tab, "监视任务")
        self.sidebar_tabs.addTab(self._scroll_panel(self.recognition_panel), "信号识别")
        return self.sidebar_tabs

    @QtCore.pyqtSlot(str)
    def _set_recognition_status(self, message):
        self.recognition_status.setText(message)
        self.recognition_status.setVisible(bool(message))

    def _recognition_mode_changed(self, _index):
        manual = self.task_mode.currentData()
        self.recognition_bandwidth.setVisible(not manual)
        self.manual_targets.setVisible(manual)
        self.fpga_recognition_button.setText("下发指定任务" if manual else "启动实时识别")

    def _show_checkpoint(self, path, digest=""):
        description = f"已加载：{Path(path).name} · SHA-256 {digest[:12]}…" if digest else (
            f"已选择：{Path(path).name}" if path else "未选择模型")
        self.model_status.setText(description)
        self.model_status.setToolTip(f"{path}\nSHA-256: {digest}" if digest else str(path))

    def _import_model(self):
        from recognition_settings import remember_checkpoint

        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "导入模型", self._checkpoint,
                                                       "PyTorch 权重 (*.pth *.pt)")
        if not path:
            return
        chosen = Path(path)
        if not chosen.is_file() or chosen.suffix.lower() not in {".pt", ".pth"}:
            QtWidgets.QMessageBox.warning(self, "无法导入", "请选择现有的 .pth 或 .pt 权重文件")
            return
        try:
            remember_checkpoint(chosen)
        except OSError as exc:
            QtWidgets.QMessageBox.warning(self, "无法保存模型选择", str(exc))
            return
        self._checkpoint = str(chosen.resolve())
        self._show_checkpoint(self._checkpoint)

    def _connect_signals(self):
        self.controller.spectrumReady.connect(self._on_spectrum)
        self.controller.fpgaSpectrumReady.connect(self._on_fpga_spectrum)
        self.controller.fpgaStreamChanged.connect(self._fpga_stream_changed)
        self.controller.fpgaRfChanged.connect(self._fpga_rf_changed)
        self.controller.connectedChanged.connect(self._connection_changed)
        self._last_ffm_update_ms = 0
        self._last_fpga_trace = None
        self._live_worker = None
        self._live_busy = False
        self._manual_run = False
        self._receiver_snapshot_id = 0
        self._fpga_regions = []
        self._fpga_rows = []
        self.show_recognition.toggled.connect(self._show_recognition_regions)
        self.spectrum.scene().sigMouseClicked.connect(self._spectrum_clicked)
        self._refresh_ms = 100
        self._spectrum_stitcher = SpectrumStitcher()
        self._apply_display_axes(self.get_config())
        self.waterfall.clear_history()
        for editor in (self.panel.ref, self.panel.lvspan, self.panel.interval_count):
            editor.editingFinished.connect(self._update_level_scale)
        self.panel.dpx_refresh.editingFinished.connect(self._update_refresh)

    def _connection_changed(self, connected):
        if self._live_worker is None:
            self.fpga_recognition_button.setEnabled(connected and (
                not self.controller.fpga_udp_active or self.controller.fpga_rf_configured))
            if not self.controller.fpga_udp_active:
                self._set_recognition_status("")
        self.spectrum.clear_trace()
        self.waterfall.clear_history()
        self._clear_fpga_candidates()
        self._spectrum_stitcher.configure(*self._configured_band)
        self._last_ffm_update_ms = 0

    def _fpga_stream_changed(self, enabled):
        self.spectrum.set_fpga_units(enabled)
        self.spectrum.setLabel("bottom", "频率", units="Hz")
        self.spectrum.set_pixel_peak_trace(False)
        self.spectrum.clear_trace()
        self.panel.set_fpga_units(enabled)
        self._update_level_scale()
        self.waterfall.clear_history()
        self._last_ffm_update_ms = 0
        self.fpga_dc_filter.setVisible(enabled)
        self.fpga_stream_info.setVisible(enabled)
        self.fpga_stream_info.setText("FPGA UDP · 等待接收机调谐" if enabled else "")
        self._clear_fpga_candidates()
        self.fpga_table.setVisible(False)
        if enabled:
            self.controller.set_fpga_narrow_dc_filter(self.fpga_dc_filter.isChecked())
        self._set_recognition_status("")
        self._last_fpga_trace = None

    def _fpga_rf_changed(self, ready):
        if self._live_worker is None:
            self.fpga_recognition_button.setEnabled(ready)
        self.spectrum.clear_trace()
        self.waterfall.clear_history()
        self._clear_fpga_candidates()
        self._last_ffm_update_ms = 0
        center, span = self._configured_band
        self._set_frequency_axes(center if ready else 0, span, self._configured_resolution, baseband=not ready)
        self.fpga_stream_info.setText("FPGA UDP · 接收机已确认频段，等待新频谱" if ready else
                                      "FPGA UDP · 等待接收机开机或调谐成功，自动重试")
        self._last_fpga_trace = None

    def _toggle_fpga_recognition(self):
        if self._live_worker is not None:
            self._live_worker.cancelled.set()
            self.fpga_recognition_button.setEnabled(False)
            self._set_recognition_status("正在停止识别和 XDMA 采集…")
            return
        from .fpga_recognition import FPGARecognitionConfig

        checkpoint = Path(self._checkpoint).expanduser()
        if not checkpoint.is_file():
            self._set_recognition_status("未找到模型，请先从「导入模型」选择权重文件。")
            return

        manual = None
        if self.task_mode.currentData():
            from fpga_closed_loop import TargetFilter
            from .fpga_recognition import plan_live_batches
            from .manual_targets import baseband_targets

            try:
                manual = self.manual_targets.values()
                if self.controller.running and self.controller.current_mode == self.mode:
                    center, span = self._configured_band
                else:
                    config = self.get_config()
                    center, span = config.center_mhz * 1e6, config.span_khz * 1e3
                candidates = baseband_targets(manual, center, span)
                rows, _ = plan_live_batches(candidates, TargetFilter())
                problems = [f"{center/1e6 + target.center_hz/1e6:g} MHz：{state}"
                            for _, target, state in rows if state != "待下发"]
                if problems:
                    raise ValueError("\n".join(problems))
            except ValueError as exc:
                QtWidgets.QMessageBox.warning(self, "指定信号无效", str(exc))
                return

        config = FPGARecognitionConfig(checkpoint.resolve(), manual_rf_targets=manual)
        if not self.controller.running or self.controller.current_mode != self.mode:
            self._on_start()
        try:
            worker = self.controller.create_fpga_recognition(config)
        except (OSError, RuntimeError) as error:
            QtWidgets.QMessageBox.warning(self, "无法启动", str(error))
            return
        self._live_worker = worker
        self._live_busy = False
        self._manual_run = manual is not None
        for control in (self.task_mode, self.model_import, self.manual_targets):
            control.setEnabled(False)
        self._receiver_snapshot_id = 0
        self._spectrum_stitcher.configure(*self._configured_band)
        self._set_display_paused(False)
        self.controller.freeze_recognition_spectrum(False)
        if self._manual_run:
            self._clear_fpga_candidates()
            self._set_recognition_status("已锁定指定信号列表，准备循环下发…")
            worker.submit(None, *self._configured_band, None)
        else:
            self._set_recognition_status("正在启动实时识别…")
        self.btn_apply.setEnabled(False)
        self.fpga_recognition_button.setText("停止实时识别")
        self.fpga_table.show()
        worker.ready.connect(self._on_fpga_recognition_ready)
        worker.model_ready.connect(self._show_checkpoint)
        worker.targets.connect(self._on_fpga_targets)
        worker.row_changed.connect(self._on_fpga_row_changed)
        worker.status.connect(self._set_recognition_status)
        worker.round_done.connect(self._on_fpga_round_done)
        worker.stopped.connect(self._on_fpga_recognition_stopped)
        worker.stopped.connect(worker.deleteLater)
        worker.thread.start()

    @QtCore.pyqtSlot()
    def _on_fpga_recognition_ready(self):
        if self._live_worker is not None and not self._live_worker.cancelled.is_set():
            source = "FPGA UDP" if self.controller.fpga_udp_active else "接收机"
            self._set_recognition_status("识别已就绪，准备指定任务…" if self._manual_run else
                                         "识别已就绪，检测冻结帧…" if self._live_busy else
                                         f"识别已就绪，等待{source}完整频谱帧")

    @QtCore.pyqtSlot()
    def _on_fpga_round_done(self):
        if self._live_worker is None or self._live_worker.cancelled.is_set():
            return
        if self._manual_run:
            return
        self._live_busy = False
        self._set_recognition_status("本帧识别已完成，等待下一帧")
        self._spectrum_stitcher.configure(*self._configured_band)
        self.controller.freeze_recognition_spectrum(False)

    @QtCore.pyqtSlot(str)
    def _on_fpga_recognition_stopped(self, error):
        self._live_worker = None
        self._live_busy = False
        self._spectrum_stitcher.configure(*self._configured_band)
        connected = self.controller.is_connected()
        for control in (self.task_mode, self.model_import, self.manual_targets):
            control.setEnabled(True)
        self._recognition_mode_changed(self.task_mode.currentIndex())
        self.fpga_recognition_button.setEnabled(connected and (
            not self.controller.fpga_udp_active or self.controller.fpga_rf_configured))
        self.btn_apply.setEnabled(connected)
        self._set_recognition_status(f"闭环停止：{error}" if error else "实时识别已停止")
        self._manual_run = False

    def _freeze_auto_frame(self):
        if self._live_worker is None or self._manual_run or self._live_worker.cancelled.is_set():
            return False
        self._live_busy = True
        self.controller.freeze_recognition_spectrum(True)
        self._clear_fpga_candidates()
        return True

    def _submit_auto_frame(self, message_id, levels, axis, source, *, kind=None):
        from .fpga_recognition import ReceiverSpectrum

        frame = ReceiverSpectrum(message_id, levels, axis[0], (axis[-1] - axis[0]) / (len(axis) - 1),
                                 narrow_peak_db=self.recognition_bandwidth.narrow_peak_db,
                                 spectrum_kind=kind)
        self._set_recognition_status(f"{source}频谱 #{message_id} 已冻结")
        self._live_worker.submit(frame, *self._configured_band, self.controller.recognition_filter)

    def _clear_fpga_candidates(self):
        for region in self._fpga_regions:
            self.spectrum.removeItem(region)
        self._fpga_regions.clear()
        self._fpga_rows.clear()
        self.fpga_table.setRowCount(0)

    @QtCore.pyqtSlot(object)
    def _apply_live_bandwidth_filter(self, selected_filter):
        self.controller.set_recognition_filter(selected_filter)
        if self._manual_run:
            return
        visible = [row for row in self._fpga_rows if selected_filter.allows(row[1])]
        if len(visible) != len(self._fpga_rows):
            self._on_fpga_targets(visible)
        self.controller.statusMessage.emit("识别筛选已应用 · 范围外不显示，下轮按新条件下发")

    @QtCore.pyqtSlot(bool)
    def _show_recognition_regions(self, visible):
        for region in self._fpga_regions:
            region.setVisible(visible)

    def _spectrum_clicked(self, event):
        if event.button() != QtCore.Qt.MouseButton.LeftButton or not self._fpga_regions:
            return
        view = self.spectrum.getViewBox()
        position = event.scenePos()
        if not view.sceneBoundingRect().contains(position):
            return
        frequency = view.mapSceneToView(position).x()
        tolerance = abs(view.viewPixelSize()[0]) * 3
        hits = []
        for row, region in enumerate(self._fpga_regions):
            lower, upper = region.getRegion()
            distance = max(lower - frequency, frequency - upper, 0.0)
            if distance <= tolerance:
                # Prefer a direct hit and use the narrower band for overlaps.
                hits.append((distance, upper - lower, abs(frequency - (lower + upper) / 2), row))
        if not hits:
            return
        row = min(hits)[-1]
        table = self.fpga_table
        item = table.item(row, 0)
        if item is None:
            return
        table.show()
        sizes = self._ffm_vertical_splitter.sizes()
        minimum = table.horizontalHeader().height() + table.verticalHeader().defaultSectionSize()
        if sizes[-1] < minimum and sizes[0] > 2 * minimum:
            added = min(max(140, sizes[0] // 4), sizes[0] // 2)
            sizes[0] -= added
            sizes[-1] += added
            self._ffm_vertical_splitter.setSizes(sizes)
        table.setCurrentCell(row, 0)
        table.selectRow(row)
        table.scrollToItem(item, QtWidgets.QAbstractItemView.ScrollHint.PositionAtCenter)

    @QtCore.pyqtSlot(object)
    def _on_fpga_targets(self, rows):
        rows = [row for row in rows if self._manual_run or self.controller.recognition_filter.allows(row[1])]
        self._clear_fpga_candidates()
        self._fpga_rows = rows
        self.fpga_table.setRowCount(len(rows))
        rf_center, _ = self._configured_band
        for index, (identifier, target, state) in enumerate(rows):
            center = rf_center + target.center_hz
            width = target.bandwidth_hz / 2
            color = QtGui.QColor(self.TARGET_COLORS[target.target_type])
            color.setAlpha(40)
            region = pg.LinearRegionItem((center-width, center+width), brush=pg.mkBrush(color),
                                         pen=pg.mkPen(self.TARGET_COLORS[target.target_type]), movable=False)
            region.setZValue(-5)
            region.setVisible(self.show_recognition.isChecked())
            self.spectrum.addItem(region, ignoreBounds=True)
            self._fpga_regions.append(region)
            values = (f"S{identifier:03d}", f"{center/1e6:.6f}", f"{target.bandwidth_hz/1e6:.6f}",
                      "窄带" if target.target_type == "narrow" else "宽带", state)
            for column, value in enumerate(values):
                item = QtWidgets.QTableWidgetItem(value)
                if column == 3:
                    item.setForeground(QtGui.QColor(self.TARGET_COLORS[target.target_type]))
                self.fpga_table.setItem(index, column, item)

    @QtCore.pyqtSlot(int, str)
    def _on_fpga_row_changed(self, identifier, state):
        for index, (number, target, _) in enumerate(self._fpga_rows):
            if number == identifier:
                self._fpga_rows[index] = (number, target, state)
                self.fpga_table.item(index, 4).setText(state)
                break

    @QtCore.pyqtSlot(object)
    def _on_fpga_spectrum(self, frame):
        if self._display_paused or self._live_busy:
            return
        if frame.kind == NB and frame.narrow_dc_filter != self.fpga_dc_filter.isChecked():
            return  # Discard frames decoded before the checkbox changed.
        rf_center_hz, span = self._configured_band
        baseband_only = self.controller.fpga_baseband_only
        if baseband_only:
            rf_center_hz = 0
        left, right = frame.frequencies_hz.searchsorted([-span / 2, span / 2])
        if right - left < 2:
            return
        from .kudp_receiver import FINE_CONFIRMATION_FRAMES

        auto = self._live_worker is not None and not self._manual_run and not self._live_worker.cancelled.is_set()
        fine_auto = auto and frame.kind == NB
        confirmed = frame.confirmed_levels_db if fine_auto else None
        warming = fine_auto and confirmed is None
        start_round = not warming and self._freeze_auto_frame()
        levels = (confirmed if start_round and confirmed is not None else frame.levels_db)[left:right]
        if warming:
            if self._fpga_regions:
                self._clear_fpga_candidates()
            self._set_recognition_status(
                f"细谱确认 {frame.confirmation_count}/{FINE_CONFIRMATION_FRAMES} 帧，等待下一帧")
        trace = (frame.kind, frame.narrow_dc_filter)
        if trace != self._last_fpga_trace:
            self.spectrum.clear_trace()
            self.waterfall.clear_history()
            self._last_fpga_trace = trace
            self._last_ffm_update_ms = 0
        # FPGA bins are signed baseband Hz; the receiver setting locates
        # baseband zero on the absolute RF axis for both spectrum types.
        self.spectrum.set_pixel_peak_trace(frame.kind == NB)
        rf_axis_hz = rf_center_hz + frame.frequencies_hz[left:right]
        self.spectrum.update_spectrum(rf_axis_hz, levels, render=False,
                                      use_raw=start_round and confirmed is not None)
        now = QtCore.QDateTime.currentMSecsSinceEpoch()
        if not start_round and now - self._last_ffm_update_ms < self._refresh_ms:
            return
        self._last_ffm_update_ms = now
        self.spectrum.render_trace()
        if self.show_waterfall.isChecked():
            self.waterfall.push_row(levels)
        targets = [target for target in frame.targets if abs(target.center_hz) <= span / 2]
        selected = sum(self.controller.recognition_filter.allows(target) for target in targets)
        kind = "细频谱（64 路拼接）" if frame.kind == NB else "粗频谱"
        dc_status = ""
        if frame.narrow_dc_filter:
            dc_status = f' · 修正 {frame.dc_spurs_removed} 个零频点'
        elif frame.kind == NB:
            dc_status = ' · 原始功率'
        spacing = frame.frequencies_hz[1] - frame.frequencies_hz[0]
        confirmation_status = ("\n检测：整帧拼接谱估计底噪（3 帧中位数）"
                               if start_round and confirmed is not None else "")
        self.fpga_stream_info.setText(
            f'FPGA UDP {kind} #{frame.message_id}\n'
            f'{len(frame.frequencies_hz):,} 点 · {spacing:g} Hz/点{dc_status}{confirmation_status}' +
            ('\n仅显示频偏 · 接收机调谐未成功' if baseband_only else
             f'\n预览检测 {len(targets)} 路 · 符合带宽 {selected} 路' if self._live_worker is None else ""))
        if start_round:
            detection_levels = confirmed if confirmed is not None else levels
            detection_axis = rf_center_hz + frame.frequencies_hz if confirmed is not None else rf_axis_hz
            self._submit_auto_frame(frame.message_id, detection_levels, detection_axis, "FPGA UDP ",
                                    kind="fine" if frame.kind == NB else "coarse")

    def _trace_mode_changed(self, mode):
        self.spectrum.set_trace_mode(mode)
        self.average_label.setVisible(mode == "平均")
        self.average_count.setVisible(mode == "平均")

    def _average_changed(self):
        try:
            self.spectrum.set_average_count(self.average_count.value())
        except ValueError as error:
            QtWidgets.QMessageBox.warning(self, "参数无效", str(error))

    def _update_refresh(self):
        try:
            self._refresh_ms = self.panel.dpx_refresh.value()
        except ValueError as error:
            QtWidgets.QMessageBox.warning(self, "参数无效", str(error))

    def _update_level_scale(self):
        try:
            reference, spacing, divisions = self.panel.display_scale()
        except ValueError as error:
            QtWidgets.QMessageBox.warning(self, "参数无效", str(error))
            return False
        self.spectrum.set_reference_scale(reference, spacing, divisions)
        self.waterfall.set_levels(reference - spacing * divisions, reference)
        return True

    def _shift_reference(self, direction):
        try:
            reference, spacing, _ = self.panel.display_scale()
            reference = min(self.panel.ref.maximum, max(self.panel.ref.minimum, reference + direction * spacing))
            self.panel.ref.setValue(reference)
            self._update_level_scale()
        except ValueError as error:
            QtWidgets.QMessageBox.warning(self, "参数无效", str(error))

    def _auto_adjust(self):
        try:
            _reference, spacing, divisions = self.panel.display_scale()
        except ValueError as error:
            self.controller.statusMessage.emit(str(error))
            return False
        reference = reference_level_for_frame(self.spectrum.rendered_levels, spacing, divisions)
        if reference is None:
            self.controller.statusMessage.emit("尚未收到可用于自动调整的完整频谱")
            return False
        lower = math.ceil(self.panel.ref.minimum / 5) * 5
        upper = math.floor(self.panel.ref.maximum / 5) * 5
        self.panel.ref.setValue(min(upper, max(lower, reference)))
        return self._update_level_scale()

    def _set_frequency_axes(self, center, span, resolution, *, baseband=False):
        # 零跨距仍按 0 下发；坐标保留 1 Hz 的最小显示范围，避免除零。
        display_span = max(1.0, span)
        start, stop = center - display_span / 2, center + display_span / 2
        self.waterfall.set_freq_range(start, stop)
        constrain_frequency_view(self.waterfall, start, stop, resolution)
        self.spectrum.set_frequency_range(start, stop, resolution_hz=resolution)
        self.spectrum.setLabel("bottom", "频偏" if baseband else "频率", units="Hz")
        self._update_level_scale()

    def _apply_display_axes(self, config):
        center = config.center_mhz * 1e6
        span = config.span_khz * 1e3
        self._configured_resolution = config.step_khz * 1e3
        self._set_frequency_axes(center, span, self._configured_resolution)
        self._configured_band = (center, span)
        self._spectrum_stitcher.configure(center, span)

    def _on_apply(self):
        if self._live_worker is not None:
            return False
        try:
            config = self.get_config()
        except ValueError as error:
            QtWidgets.QMessageBox.warning(self, "参数无效", str(error))
            return False
        self.spectrum.clear_trace()
        self.waterfall.clear_history()
        self._clear_fpga_candidates()
        fpga = self.controller.fpga_udp_active
        if fpga:
            if not self.controller.apply_mode(self.mode, config):
                return False
            self.fpga_recognition_button.setEnabled(False)
            self.fpga_stream_info.setText("FPGA UDP · 等待接收机确认频段")
        self._apply_display_axes(config)
        self._spectrum_stitcher.configure(*self._configured_band)
        self._last_ffm_update_ms = 0
        self._refresh_ms = config.dpx_refresh_ms
        if not fpga:
            self.controller.apply_mode(self.mode, config)
        return True

    @QtCore.pyqtSlot(object)
    def _on_spectrum(self, data: SpectrumData):
        if self.controller.current_mode != self.mode or self.controller.fpga_udp_active:
            return
        if self._display_paused or self._live_busy:
            return
        complete = self._spectrum_stitcher.add(data)
        if complete is None:
            return
        # Process every completed frame so peaks/averages survive display throttling.
        axis = complete.freq_axis_hz
        start_round = self._freeze_auto_frame()
        display_levels = complete.levels_db - RECEIVER_DBUV_TO_DBM_OFFSET
        self.spectrum.update_spectrum(axis, display_levels, render=False)
        now = QtCore.QDateTime.currentMSecsSinceEpoch()
        if not start_round and now - self._last_ffm_update_ms < self._refresh_ms:
            return
        self._last_ffm_update_ms = now
        self.spectrum.render_trace()
        if self.show_waterfall.isChecked():
            self.waterfall.push_row(display_levels)
        if start_round:
            self._receiver_snapshot_id += 1
            self._submit_auto_frame(self._receiver_snapshot_id, complete.levels_db, axis, "接收机")


# ============================================================
# PSCAN / FPSCAN: 共用页 (复选切换)
# ============================================================

class PScanPage(_BasePage):
    mode = RxMode.PSCAN
    title = "PSCAN / FPSCAN 全景扫描"

    def _build_display(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        self.scan = ScanPlot()
        self.fast = FastScanPlot()
        self.waterfall = WaterfallPlot(history_rows=200, display_bins=2048)
        split.addWidget(self.scan)
        split.addWidget(self.fast)
        split.addWidget(self.waterfall)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 3)
        split.setStretchFactor(2, 3)
        # 默认按普通全景显示 scan + 瀑布, fast 隐藏
        self.fast.setVisible(False)
        v.addWidget(split)
        return w

    def _build_panel(self):
        p = PScanPanel()
        p.fast.toggled.connect(self._on_fast_toggle)
        return p

    def _on_fast_toggle(self, fast: bool):
        self.fast.setVisible(fast)
        self.scan.setVisible(not fast)
        self.waterfall.setVisible(not fast)

    def apply_mode(self) -> RxMode:
        return RxMode.FPSCAN if self.panel.fast.isChecked() else RxMode.PSCAN

    def _connect_signals(self):
        self.controller.scanReady.connect(self._on_scan)
        self.controller.fastScanReady.connect(self._on_fast)

    @QtCore.pyqtSlot(object)
    def _on_scan(self, d: ScanData):
        if self.controller.current_mode != RxMode.PSCAN:
            return
        if d.scan_kind != "pscan":
            return
        f = d.freq_axis_hz
        self.scan.update_scan(f, d.levels_db)
        self.waterfall.set_freq_range(float(f[0]), float(f[-1]))
        self.waterfall.push_row(d.levels_db)

    @QtCore.pyqtSlot(object)
    def _on_fast(self, d: FastScanData):
        if self.controller.current_mode != RxMode.FPSCAN:
            return
        self.fast.update_fastscan(d.signal_freq_hz, d.signal_db, d.noise_db)


# ============================================================
# FSCAN: 扫频结果 + 当前频谱
# ============================================================

class FScanPage(_BasePage):
    mode = RxMode.FSCAN
    title = "FSCAN 扫频搜索"

    def _build_display(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        self.scan = ScanPlot()
        self.scan.setLabel("top", "扫频结果")
        self.spectrum = SpectrumPlot()
        self.spectrum.setLabel("top", "当前频谱")
        split.addWidget(self.scan)
        split.addWidget(self.spectrum)
        split.setStretchFactor(0, 1)
        split.setStretchFactor(1, 1)
        v.addWidget(split)
        return w

    def _build_panel(self):
        return FScanPanel()

    def _connect_signals(self):
        self.controller.scanReady.connect(self._on_scan)
        self.controller.spectrumReady.connect(self._on_spectrum)

    @QtCore.pyqtSlot(object)
    def _on_scan(self, d: ScanData):
        if self.controller.current_mode != RxMode.FSCAN:
            return
        if d.scan_kind != "fscan":
            return
        self.scan.update_scan(d.freq_axis_hz, d.levels_db)

    @QtCore.pyqtSlot(object)
    def _on_spectrum(self, d: SpectrumData):
        if self.controller.current_mode != RxMode.FSCAN:
            return
        self.spectrum.update_spectrum(d.freq_axis_hz, d.levels_db)


# ============================================================
# MSCAN: 信道柱状 + 频道表 (表在右侧参数里)
# ============================================================

class MScanPage(_BasePage):
    mode = RxMode.MSCAN
    title = "MSCAN 存储信道扫描"

    def _build_display(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)
        self.bars = ChannelBars()
        self.spectrum = SpectrumPlot()
        self.spectrum.setLabel("top", "驻留频谱")
        split.addWidget(self.bars)
        split.addWidget(self.spectrum)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        v.addWidget(split)
        return w

    def _build_panel(self):
        return MScanPanel()

    def _connect_signals(self):
        self.controller.scanReady.connect(self._on_scan)
        self.controller.levelReady.connect(self._on_level)
        self.controller.spectrumReady.connect(self._on_spectrum)
        self._levels = {}

    @QtCore.pyqtSlot(object)
    def _on_scan(self, d: ScanData):
        if self.controller.current_mode != RxMode.MSCAN:
            return
        if d.scan_kind != "mscan":
            return
        # 扫描数据每个点视为一个信道电平
        thr = self.panel.thr.value() if hasattr(self.panel, "thr") else None
        self.bars.update_bars(d.levels_db, threshold=thr)

    @QtCore.pyqtSlot(object)
    def _on_level(self, d: LevelData):
        if self.controller.current_mode != RxMode.MSCAN:
            return
        # 可按频点累积电平 (此处略, 交给扫描数据驱动柱状图)

    @QtCore.pyqtSlot(object)
    def _on_spectrum(self, d: SpectrumData):
        if self.controller.current_mode != RxMode.MSCAN:
            return
        self.spectrum.update_spectrum(d.freq_axis_hz, d.levels_db)


# ============================================================
# DDC: 主通道频谱 + 子通道频谱网格
# ============================================================

class DDCPage(_BasePage):
    mode = RxMode.DDC
    title = "DDC 数字下变频"

    MAX_SUB = 8   # 显示前 8 个子通道

    def _build_display(self):
        w = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(w)
        v.setContentsMargins(0, 0, 0, 0)
        split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Vertical)

        self.main_spectrum = SpectrumPlot()
        self.main_spectrum.setLabel("top", "主通道频谱")
        split.addWidget(self.main_spectrum)

        # 子通道小频谱网格
        sub_w = QtWidgets.QWidget()
        grid = QtWidgets.QGridLayout(sub_w)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setSpacing(3)
        self.sub_plots = []
        for i in range(self.MAX_SUB):
            p = pg_mini_plot(f"DDC{i}")
            self.sub_plots.append(p)
            grid.addWidget(p, i // 4, i % 4)
            p.setVisible(False)
        split.addWidget(sub_w)
        split.setStretchFactor(0, 2)
        split.setStretchFactor(1, 3)
        v.addWidget(split)
        return w

    def _build_panel(self):
        return DDCPanel()

    def _connect_signals(self):
        self.controller.spectrumReady.connect(self._on_spectrum)
        self.controller.ddcReady.connect(self._on_ddc)

    @QtCore.pyqtSlot(object)
    def _on_spectrum(self, d: SpectrumData):
        if self.controller.current_mode != RxMode.DDC:
            return
        self.main_spectrum.update_spectrum(d.freq_axis_hz, d.levels_db)

    @QtCore.pyqtSlot(object)
    def _on_ddc(self, d: DDCData):
        if self.controller.current_mode != RxMode.DDC:
            return
        for i, ch in enumerate(d.channels[:self.MAX_SUB]):
            p = self.sub_plots[i]
            p.setVisible(True)
            import numpy as np
            x = np.arange(len(ch.spectrum_db))
            p.curve.setData(x, ch.spectrum_db)
        # 隐藏多余的
        for i in range(len(d.channels), self.MAX_SUB):
            self.sub_plots[i].setVisible(False)


def pg_mini_plot(title: str):
    import pyqtgraph as pg
    p = pg.PlotWidget()
    p.setTitle(title, color="#8a96a5", size="8pt")
    p.showGrid(x=False, y=True, alpha=0.2)
    p.getAxis("bottom").setStyle(showValues=False)
    p.curve = p.plot(pen=pg.mkPen("#00d4ff", width=1.0))
    p.setMinimumHeight(90)
    return p


# 模式 -> 页面类
PAGE_CLASSES = {
    RxMode.FFM: FFMPage,
    RxMode.PSCAN: PScanPage,     # 同页含 FPSCAN
    RxMode.FSCAN: FScanPage,
    RxMode.MSCAN: MScanPage,
    RxMode.DDC: DDCPage,
}
