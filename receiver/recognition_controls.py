"""Optional recognition bandwidth range, in MHz; blank means unbounded."""
import math
from PyQt6 import QtCore, QtWidgets
from fpga_closed_loop import TargetFilter
from .inputs import NoWheelComboBox, NumberInput


class RecognitionBandwidth(QtWidgets.QGroupBox):
    changed = QtCore.pyqtSignal(object)
    rateMultiplierChanged = QtCore.pyqtSignal(float)

    def __init__(self, parent=None, *, hardware=False):
        super().__init__('识别筛选' if hardware else '识别信号带宽范围', parent)
        layout = QtWidgets.QVBoxLayout(self)
        row = QtWidgets.QGridLayout()
        self.minimum = QtWidgets.QLineEdit()
        self.maximum = QtWidgets.QLineEdit()
        for index, (label, editor) in enumerate((('最小 MHz', self.minimum), ('最大 MHz', self.maximum))):
            editor.setPlaceholderText('不限')
            editor.setMaximumWidth(110)
            row.addWidget(QtWidgets.QLabel(label), index, 0)
            row.addWidget(editor, index, 1)
        self.apply_button = QtWidgets.QPushButton('应用' if hardware else '应用范围')
        row.addWidget(self.apply_button, 0, 2, 3 if hardware else 2, 1)
        if hardware:
            from .fpga_recognition import DEFAULT_NARROW_PEAK_DB

            self.narrow_peak_db = DEFAULT_NARROW_PEAK_DB
            self.narrow_peak = NumberInput(4.0, 40.0, self.narrow_peak_db, name='检测门限 (dB)', decimals=1)
            self.narrow_peak.setMaximumWidth(110)
            row.addWidget(QtWidgets.QLabel('检测门限 (dB)'), 2, 0)
            row.addWidget(self.narrow_peak, 2, 1)
            for editor in (self.minimum, self.maximum, self.narrow_peak):
                editor.returnPressed.connect(self.apply)
        layout.addLayout(row)
        rate_row = QtWidgets.QHBoxLayout()
        rate_label = QtWidgets.QLabel('IQ采样率 / 带宽')
        rate_row.addWidget(rate_label)
        self.rate_multiplier = NoWheelComboBox()
        for value in (3.0, 3.5, 4.0):
            self.rate_multiplier.addItem(f'{value:g} 倍', value)
        self.rate_multiplier.setCurrentIndex(2)
        self.rate_multiplier.setToolTip('默认4倍；按原始采样率限制在3～4倍之间，下轮生效')
        rate_row.addWidget(self.rate_multiplier)
        layout.addLayout(rate_row)
        if hardware:
            rate_label.hide()
            self.rate_multiplier.hide()
        self.rate_multiplier.currentIndexChanged.connect(
            lambda _index: self.rateMultiplierChanged.emit(float(self.rate_multiplier.currentData())))
        self.summary = QtWidgets.QLabel()
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.summary.setVisible(not hardware)
        self.current = TargetFilter()
        self._hardware = hardware
        self._update_summary()
        self.apply_button.clicked.connect(self.apply)

    def _update_summary(self):
        lo, hi = self.current.bandwidth_min_hz, self.current.bandwidth_max_hz
        limit = (
            '未设带宽筛选' if lo is None and hi is None else
            f'已应用：{lo/1e6 if lo is not None else "不限"} ～ '
            f'{hi/1e6 if hi is not None else "不限"} MHz，下轮生效'
        )
        capacity = ('窄带 6.25 kHz–5 MHz，最多 126 路；'
                    '宽带 >5 MHz 至 62.5 MHz，最多 2 路'
                    if self._hardware else '≤20 MHz 窄带 128 路，>20 MHz 宽带 2 路')
        self.summary.setText(f'{limit}。{capacity}，超出分批。')

    def value(self):
        values = []
        for editor in (self.minimum, self.maximum):
            text = editor.text().strip()
            value = float(text)*1e6 if text else None
            if value is not None and (not math.isfinite(value) or value < 0):
                raise ValueError('识别带宽必须是非负有限数值，留空表示不限')
            values.append(value)
        if all(v is not None for v in values) and values[0] > values[1]:
            raise ValueError('最小识别带宽不能大于最大识别带宽')
        return TargetFilter(*values)

    def apply(self):
        try:
            selected_filter = self.value()
            if self._hardware:
                peak = self.narrow_peak.value()
        except ValueError as exc:
            QtWidgets.QMessageBox.warning(self, '识别筛选参数无效', str(exc))
            return
        self.current = selected_filter
        if self._hardware:
            self.narrow_peak_db = peak
        self._update_summary()
        self.changed.emit(self.current)
