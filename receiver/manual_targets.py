"""Editable RF target lists for continuous specified-signal recognition."""
import csv
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP

from PyQt6 import QtWidgets

from fpga_closed_loop import Target
from .ku115_targets import NB_MIN_BW_HZ, NB_MAX_BW_HZ, WB_MAX_BW_HZ


def parse_targets(rows):
    """Convert entered MHz to Hz; report errors against the input row."""
    targets = []
    seen = set()
    for index, (center, width) in enumerate(rows, 1):
        try:
            values = [Decimal(str(value).strip()) for value in (center, width)]
            if not all(v.is_finite() and 0 < v <= 100_000 for v in values):
                raise ValueError
            rf, bandwidth = (int((value * 1_000_000).to_integral_value(rounding=ROUND_HALF_UP))
                             for value in values)
        except (InvalidOperation, ValueError):
            raise ValueError(f"第 {index} 行：中心频率和带宽必须是正数，单位 MHz") from None
        if rf <= 0 or not NB_MIN_BW_HZ <= bandwidth <= WB_MAX_BW_HZ:
            raise ValueError(f"第 {index} 行：带宽须在 0.00625–62.5 MHz 之间")
        if (rf, bandwidth) in seen:
            raise ValueError(f"第 {index} 行：重复的中心频率和带宽")
        seen.add((rf, bandwidth))
        targets.append((rf, bandwidth))
    if not targets:
        raise ValueError("请至少配置一条指定信号")
    return tuple(targets)


def baseband_targets(requests, center_hz, span_hz):
    limits = center_hz - span_hz / 2, center_hz + span_hz / 2
    result = []
    for index, (rf, bandwidth) in enumerate(requests, 1):
        if rf - bandwidth / 2 < limits[0] or rf + bandwidth / 2 > limits[1]:
            raise ValueError(f"第 {index} 行：{rf/1e6:g} MHz 信号超出当前接收机频段")
        kind = "narrow" if bandwidth <= NB_MAX_BW_HZ else "wide"
        result.append(Target(kind, index - 1, int(round(rf - center_hz)), bandwidth, 0))
    return sorted(result, key=lambda target: (target.center_hz, target.bandwidth_hz))


class ManualTargetsEditor(QtWidgets.QGroupBox):
    def __init__(self, parent=None):
        super().__init__("指定信号列表", parent)
        layout = QtWidgets.QVBoxLayout(self)
        self.table = QtWidgets.QTableWidget(0, 2)
        self.table.setHorizontalHeaderLabels(["中心频率 (MHz)", "带宽 (MHz)"])
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.Stretch)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setMinimumHeight(175)
        layout.addWidget(self.table)
        actions = QtWidgets.QHBoxLayout()
        for label, slot in (("添加", self.add_target), ("移除", self.remove_selected), ("导入 CSV", self.import_csv)):
            button = QtWidgets.QPushButton(label)
            button.clicked.connect(slot)
            actions.addWidget(button)
        layout.addLayout(actions)
        self.add_target()

    def add_target(self):
        self._append_row("", "")

    def _append_row(self, center, width):
        row = self.table.rowCount()
        self.table.insertRow(row)
        self.table.setItem(row, 0, QtWidgets.QTableWidgetItem(center))
        self.table.setItem(row, 1, QtWidgets.QTableWidgetItem(width))

    def remove_selected(self):
        for row in sorted({item.row() for item in self.table.selectedItems()}, reverse=True):
            self.table.removeRow(row)

    def values(self):
        rows = (tuple(self.table.item(row, col).text().strip() for col in (0, 1))
                for row in range(self.table.rowCount()))
        return parse_targets(rows)

    def import_csv(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "导入信号列表", "", "CSV (*.csv)")
        if not path:
            return
        try:
            with open(path, encoding="utf-8-sig", newline="") as stream:
                reader = csv.DictReader(stream)
                if not {"center_mhz", "bandwidth_mhz"}.issubset(reader.fieldnames or ()):
                    raise ValueError("CSV 必须包含 center_mhz 和 bandwidth_mhz 两列")
                targets = parse_targets((row["center_mhz"], row["bandwidth_mhz"]) for row in reader)
        except (OSError, UnicodeError, ValueError, csv.Error) as exc:
            QtWidgets.QMessageBox.warning(self, "无法导入信号列表", str(exc))
            return
        self.table.setRowCount(0)
        for center, width in targets:
            self._append_row(f"{center/1e6:.6f}", f"{width/1e6:.6f}")
