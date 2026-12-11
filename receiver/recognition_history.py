"""Query, replay and export persisted recognition data."""
from contextlib import closing
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path
import json
import wave

import numpy as np
import pyqtgraph as pg
from PyQt6 import QtCore, QtWidgets

from iq_file_source import power_to_dbfs, replay_peak_spectrum, spectrum_power
from recognition_store import RecognitionStore
from .ffm_spectrum import FFMSpectrumPlot, level_range_text, reference_level_for_frame
from .inputs import NumberInput


HISTORY_SELECT = """SELECT p.id, p.session_id, p.created_utc, p.signal_id,
    p.center_hz, p.bandwidth_hz, p.sample_rate_hz, p.sample_count, p.class_name,
    p.confidence, p.vote_fraction, p.image_count, p.tied, p.window_ms, p.nfft,
    p.votes_json, s.source, s.settings_json, s.model_path, s.model_sha256
    FROM packets p JOIN sessions s ON s.id=p.session_id"""


def _history_filters(start, end, low_hz, high_hz, before_id=None):
    clauses, values = [], []
    for expression, value in (
        ("p.created_utc >= ?", start), ("p.created_utc <= ?", end),
        ("p.center_hz + p.bandwidth_hz / 2.0 >= ?", low_hz),
        ("p.center_hz - p.bandwidth_hz / 2.0 <= ?", high_hz),
        ("p.id < ?", before_id),
    ):
        if value is not None:
            clauses.append(expression)
            values.append(value)
    return (" WHERE " + " AND ".join(clauses) if clauses else ""), values


def query_history(store, *, start=None, end=None, low_hz=None, high_hz=None, limit=200, offset=0):
    """List detailed metadata for the legacy (test) records dialog."""
    where, values = _history_filters(start, end, low_hz, high_hz)
    return store.query(HISTORY_SELECT + where + " ORDER BY p.id DESC LIMIT ? OFFSET ?",
                       (*values, limit, offset))


def query_history_page(store, *, start=None, end=None, low_hz=None, high_hz=None,
                       before_id=None, limit=151):
    """Read only display columns and join model information after page selection."""
    where, values = _history_filters(start, end, low_hz, high_hz, before_id)
    return store.query(f"""SELECT page.*, s.model_path, s.model_sha256,
            s.settings_json ->> 'task_mode' AS task_mode
        FROM (
            SELECT p.id, p.session_id, p.created_utc, p.center_hz, p.bandwidth_hz,
                   p.class_name, p.confidence
            FROM packets p{where}
            ORDER BY p.id DESC LIMIT ?
        ) page JOIN sessions s ON s.id=page.session_id
        ORDER BY page.id DESC""", (*values, limit))


def iq_wav_bytes(iq, rate):
    """Encode an unchanged SC16 IQ packet as stereo PCM WAVE."""
    iq = np.asarray(iq)
    if (iq.ndim != 2 or iq.shape[1] != 2 or len(iq) == 0
            or iq.dtype.kind != "i" or iq.dtype.itemsize != 2 or rate <= 0):
        raise ValueError("IQ 数据必须是非空的双通道 int16，并带有采样率")
    with BytesIO() as data:
        with wave.open(data, "wb") as wav:
            wav.setparams((2, 2, int(rate), 0, "NONE", "not compressed"))
            wav.writeframes(np.ascontiguousarray(iq, dtype="<i2").tobytes())
        return data.getvalue()


def export_iq_wav(path, iq, rate):
    """Atomically save an unchanged SC16 IQ packet as stereo PCM WAVE."""
    payload = iq_wav_bytes(iq, rate)
    file = QtCore.QSaveFile(str(path))
    if not file.open(QtCore.QIODeviceBase.OpenModeFlag.WriteOnly):
        raise OSError(file.errorString())
    if file.write(payload) != len(payload):
        file.cancelWriting()
        raise OSError(file.errorString())
    if not file.commit():
        raise OSError(file.errorString())


class _HistoryJobSignals(QtCore.QObject):
    finished = QtCore.pyqtSignal(int, str, object, str)


class _HistoryJob(QtCore.QRunnable):
    def __init__(self, generation, operation, run):
        super().__init__()
        self.generation, self.operation, self.run_job = generation, operation, run
        self.signals = _HistoryJobSignals()

    def run(self):
        try:
            self.signals.finished.emit(self.generation, self.operation, self.run_job(), "")
        except Exception as exc:
            message = str(exc).strip() or type(exc).__name__
            self.signals.finished.emit(self.generation, self.operation, None, message)


def _history_read(path, operation, *args, **kwargs):
    # Connections belong to their worker; never open or share one in the UI thread.
    with closing(RecognitionStore(path, read_only=True)) as store:
        return operation(store, *args, **kwargs)


def _download_record(path, record_id, destination, cached):
    iq, rate = cached if cached is not None else _history_read(path, RecognitionStore.load_iq, record_id)
    export_iq_wav(destination, iq, rate)
    return destination, len(iq)


def record_datetime(value):
    date = value if isinstance(value, datetime) else datetime.fromisoformat(value)
    return date.astimezone().strftime("%Y-%m-%d %H:%M:%S")


class RecordedSpectrumDialog(QtWidgets.QDialog):
    """Replay the stored post-DDC IQ spectrum for one recognition record."""
    def __init__(self, record, store, parent=None, *, embedded=False):
        super().__init__(parent)
        if embedded:
            self.setWindowFlags(QtCore.Qt.WindowType.Widget)
        self.record = record
        self.store = store
        self.raw_iq = None
        self.sample_rate = 0
        self.frame_samples = 0
        self.frame_count = 0
        self.peak_power = None
        self.setWindowTitle('记录频谱回放')
        self.resize(1200, 620)
        layout = QtWidgets.QVBoxLayout(self)
        header = QtWidgets.QHBoxLayout()
        self.status = QtWidgets.QLabel("选中历史记录后读取 IQ 频谱")
        self.status.setWordWrap(True)
        header.addWidget(self.status, 1)
        self.peak_button = QtWidgets.QPushButton("整段峰值")
        self.peak_button.setToolTip("显示整条 IQ 记录在每个频点达到的最高值；播放或拖动进度条可回到逐帧")
        self.peak_button.clicked.connect(lambda: self._show_peak())
        header.addWidget(self.peak_button)
        self.auto_adjust_button = QtWidgets.QPushButton("自动调整")
        self.auto_adjust_button.setToolTip("按当前帧调整参考电平；保持横向缩放、标称间隔和间隔数量")
        self.auto_adjust_button.clicked.connect(self.auto_adjust)
        header.addWidget(self.auto_adjust_button)
        layout.addLayout(header)
        scale = QtWidgets.QHBoxLayout()
        self.reference_level = NumberInput(-500, 100, -20, name="参考电平", decimals=0)
        self.level_interval = NumberInput(1, 50, 10, name="标称间隔", decimals=0)
        self.interval_count = NumberInput(5, 10, 10, name="间隔数量", decimals=0)
        for label, editor in (("参考电平 dBFS/bin", self.reference_level),
                              ("标称间隔 dB", self.level_interval), ("间隔数量", self.interval_count)):
            scale.addWidget(QtWidgets.QLabel(label))
            editor.setMaximumWidth(72)
            editor.editingFinished.connect(self._apply_level_scale)
            scale.addWidget(editor)
        scale.addStretch()
        layout.addLayout(scale)
        self.level_range_hint = QtWidgets.QLabel()
        self.level_range_hint.setObjectName("muted")
        layout.addWidget(self.level_range_hint)
        self.plot = FFMSpectrumPlot()
        self.plot.setLabel('bottom', '频率', units='Hz')
        self.plot.set_level_unit('功率', 'dBFS/bin')
        self.plot.setToolTip("滚轮横向缩放，左键拖动平移；双击恢复整段 IQ 的频率范围。")
        self._apply_level_scale()
        self.curve = self.plot.curve
        self.curve.setDownsampling(ds=1, auto=False)
        self.curve.setClipToView(False)
        self.band = pg.LinearRegionItem(movable=False,
            pen=pg.mkPen('#46b4e6', width=1), brush=pg.mkBrush(70, 180, 230, 18))
        self.plot.addItem(self.band)
        layout.addWidget(self.plot, 1)
        navigation = QtWidgets.QHBoxLayout()
        self.previous_button = QtWidgets.QPushButton('上一帧')
        self.play_button = QtWidgets.QPushButton('播放')
        self.play_button.setCheckable(True)
        self.next_button = QtWidgets.QPushButton('下一帧')
        stop = QtWidgets.QPushButton('停止')
        stop.clicked.connect(self._stop_playback)
        self.speed = QtWidgets.QComboBox()
        for label, interval in (('0.5×', 200), ('1×', 100), ('2×', 50), ('4×', 25)):
            self.speed.addItem(label, interval)
        self.speed.setCurrentIndex(1)
        self.frame_slider = QtWidgets.QSlider(QtCore.Qt.Orientation.Horizontal)
        self.frame_label = QtWidgets.QLabel('未加载')
        navigation.addWidget(self.previous_button)
        navigation.addWidget(self.play_button)
        navigation.addWidget(stop)
        navigation.addWidget(self.next_button)
        navigation.addWidget(self.speed)
        navigation.addWidget(self.frame_slider, 1)
        navigation.addWidget(self.frame_label)
        layout.addLayout(navigation)
        if not embedded:
            buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Close)
            refresh = buttons.addButton('重新读取频谱', QtWidgets.QDialogButtonBox.ButtonRole.ActionRole)
            refresh.clicked.connect(self.load_spectrum)
            buttons.rejected.connect(self.reject)
            layout.addWidget(buttons)
        self.frame_slider.valueChanged.connect(self._show_frame)
        self.previous_button.clicked.connect(lambda: self._step_frame(-1))
        self.next_button.clicked.connect(lambda: self._step_frame(1))
        self.play_button.toggled.connect(self._set_playing)
        self.timer = QtCore.QTimer(self)
        self.timer.setInterval(100)
        self.timer.timeout.connect(lambda: self._step_frame(1))
        self.speed.currentIndexChanged.connect(lambda _: self.timer.setInterval(self.speed.currentData()))
        if record is not None:
            self.load_spectrum()
        else:
            self.clear_record()

    def _stop_playback(self):
        self.play_button.setChecked(False)
        self.timer.stop()
        self.frame_slider.setValue(0)

    def clear_record(self):
        self._stop_playback()
        self.record = None
        self.raw_iq = None
        self.frame_count = 0
        self.peak_power = None
        self.plot.clear_trace()
        self.plot.set_frequency_range(0.0, 1.0)
        self.band.hide()
        self.frame_label.setText("未加载")
        self.status.setText("选中历史记录后读取 IQ 频谱")
        for control in (self.previous_button, self.next_button, self.play_button,
                        self.frame_slider, self.auto_adjust_button, self.peak_button):
            control.setEnabled(False)

    def replay_record(self, record, store):
        self.clear_record()
        self.record, self.store = record, store
        self.load_spectrum()

    def load_spectrum(self):
        try:
            iq, rate = self.store.load_iq(self.record['id'])
            self.show_iq(self.record, iq, rate)
        except Exception as exc:
            record = self.record
            self.clear_record()
            self.record = record
            self.status.setText(f'无法回放该记录的频谱：{exc}')

    def show_iq(self, record, iq, rate, peak_power=None):
        if rate <= 0 or iq.ndim != 2 or iq.shape[1] != 2 or not len(iq):
            raise ValueError("该记录没有有效 IQ")
        self.clear_record()
        self.record, self.raw_iq, self.sample_rate = record, iq, rate
        self.frame_samples = max(1, round(rate*.01))
        self.frame_count = (len(iq)+self.frame_samples-1)//self.frame_samples
        self.peak_power = replay_peak_spectrum(iq, self.frame_samples) if peak_power is None else peak_power
        self.frame_slider.blockSignals(True)
        self.frame_slider.setRange(0, self.frame_count-1)
        self.frame_slider.setValue(0)
        self.frame_slider.blockSignals(False)
        half = record['bandwidth_hz']/2
        self.band.setRegion((record['center_hz']-half, record['center_hz']+half))
        self.band.show()
        self._show_peak(reset_range=True)
        for control in (self.previous_button, self.next_button, self.play_button,
                        self.frame_slider, self.auto_adjust_button, self.peak_button):
            control.setEnabled(True)

    def _show_peak(self, reset_range=False):
        if self.peak_power is None:
            return
        self.play_button.setChecked(False)
        self._paint_power(self.peak_power, reset_range)
        self.frame_label.setText(f'整段峰值 · {self.frame_count} 帧')
        self.status.setText(
            f'记录 #{self.record["id"]} · 整段峰值（{len(self.raw_iq)/self.sample_rate*1000:.3f} ms） | '
            f'{self.sample_rate/1e6:.6f} MSps。播放或拖动进度条查看逐帧。蓝色区域为检测带宽。')
        self.auto_adjust()

    def _show_frame(self, index):
        if self.raw_iq is None or not self.frame_count:
            return
        index = max(0, min(int(index), self.frame_count-1))
        start = index*self.frame_samples
        raw = self.raw_iq[start:start+self.frame_samples]
        power = spectrum_power(raw)
        self._paint_power(power)
        end = min(start+len(raw), len(self.raw_iq))
        self.frame_label.setText(f'第 {index+1}/{self.frame_count} 帧')
        self.status.setText(
            f'记录 #{self.record["id"]} · 连续重采样 IQ 回放：{start/self.sample_rate*1000:.3f}–'
            f'{end/self.sample_rate*1000:.3f} ms / 共 {len(self.raw_iq)/self.sample_rate*1000:.3f} ms | '
            f'{self.sample_rate/1e6:.6f} MSps。蓝色区域为检测带宽。')
    def _paint_power(self, power, reset_range=False):
        center = self.record['center_hz']
        axis = center + np.fft.fftshift(np.fft.fftfreq(len(power), 1/self.sample_rate))
        self.plot.update_spectrum(axis, power_to_dbfs(power))
        if reset_range:
            half = self.sample_rate / 2
            self.plot.set_frequency_range(center - half, center + half,
                                          resolution_hz=self.sample_rate / len(power))

    def _display_scale(self):
        return self.reference_level.value(), self.level_interval.value(), self.interval_count.value()

    def _apply_level_scale(self):
        try:
            reference, spacing, divisions = self._display_scale()
        except ValueError as error:
            self.level_range_hint.setText(str(error))
            return False
        self.plot.set_reference_scale(reference, spacing, divisions)
        self.level_range_hint.setText(level_range_text(reference, spacing, divisions, "dBFS/bin"))
        return True

    def auto_adjust(self):
        try:
            _reference, spacing, divisions = self._display_scale()
        except ValueError as error:
            self.level_range_hint.setText(str(error))
            return False
        reference = reference_level_for_frame(self.plot.rendered_levels, spacing, divisions)
        if reference is None:
            self.level_range_hint.setText("尚无可用于自动调整的频谱")
            return False
        self.reference_level.setValue(min(self.reference_level.maximum, max(self.reference_level.minimum, reference)))
        return self._apply_level_scale()

    def _step_frame(self, step):
        if not self.frame_count:
            return
        next_index = (self.frame_slider.value()+step) % self.frame_count
        self.frame_slider.setValue(next_index)

    def _set_playing(self, playing):
        self.play_button.setText('暂停' if playing else '播放')
        if playing and self.frame_count:
            self._show_frame(self.frame_slider.value())
            self.timer.start()
        else:
            self.timer.stop()

    def closeEvent(self, event):
        self.timer.stop()
        super().closeEvent(event)


class RecognitionHistoryDialog(QtWidgets.QDialog):
    def __init__(self, path, parent=None):
        super().__init__(parent)
        self.path = path
        self.store = None
        self.records = []
        self.setWindowTitle('识别记录')
        self.resize(1400, 750)
        layout = QtWidgets.QVBoxLayout(self)
        self.status = QtWidgets.QLabel("正在读取记录…")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.table = QtWidgets.QTableWidget(0, 10)
        self.table.setHorizontalHeaderLabels(['记录', '时间', '信号编号', '中心频率 (MHz)',
            '带宽 (MHz)', 'IQ采样率 (MSps)', '类别', '模型置信度', '多数票占比', '图像数'])
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.verticalHeader().hide()
        layout.addWidget(self.table, 2)
        self.details = QtWidgets.QPlainTextEdit()
        self.details.setReadOnly(True)
        self.details.setPlaceholderText('选择记录查看每张图的识别结果；编号在各次回放会话内有效。')
        layout.addWidget(self.details, 1)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.StandardButton.Close)
        refresh = buttons.addButton('刷新记录', QtWidgets.QDialogButtonBox.ButtonRole.ActionRole)
        self.replay_button = buttons.addButton('频谱回放', QtWidgets.QDialogButtonBox.ButtonRole.ActionRole)
        refresh.clicked.connect(self.refresh)
        self.replay_button.clicked.connect(self.replay_spectrum)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.table.itemSelectionChanged.connect(self.show_details)
        self.refresh()

    def query(self, sql, parameters=()):
        if self.store is None:
            self.store = RecognitionStore(self.path, read_only=True)
        return self.store.query(sql, parameters)

    def refresh(self):
        try:
            if self.store is None:
                self.store = RecognitionStore(self.path, read_only=True)
            records = query_history(self.store)
            self.table.clearSelection()
            self.details.clear()
            self.records = records
            self.table.setRowCount(len(records))
            for index, record in enumerate(records):
                values = [str(record['id']),
                    record_datetime(record['created_utc']),
                    f"S{record['signal_id']:04d}" if record['signal_id'] is not None else '—',
                    f"{record['center_hz']/1e6:.3f}", f"{record['bandwidth_hz']/1e6:.3f}",
                    f"{record['sample_rate_hz']/1e6:.6f}", record['class_name'],
                    f"{record['confidence']:.1%}", f"{record['vote_fraction']:.1%}"+
                    ('（平票）' if record['tied'] else ''), str(record['image_count'])]
                for column, value in enumerate(values):
                    item = QtWidgets.QTableWidgetItem(value)
                    item.setToolTip(value)
                    self.table.setItem(index, column, item)
            self.status.setText(f'最近 {len(records)} 条记录（每个4 MiB包一条）')
        except Exception as exc:
            self.status.setText(f'读取记录失败：{exc}')

    def show_details(self):
        row = self.table.currentRow()
        if not 0 <= row < len(self.records):
            return
        record = self.records[row]
        try:
            windows = self.query('SELECT * FROM windows WHERE packet_id=? ORDER BY image_index', (record['id'],))
            votes = (json.loads(record['votes_json']) if isinstance(record['votes_json'], str)
                     else record['votes_json'])
            text = [f"会话：{record['session_id']}  | 来源：{record['source']}",
                f"模型：{record['model_path']}  | SHA-256：{record['model_sha256']}",
                f"投票：{votes}  | {record['window_ms']:g} ms/图  | FFT：{record['nfft']}",
                '模型置信度为最终类别在所有图上的平均得分；多数票占比为该类别的票数/图像数。']
            rate = record['sample_rate_hz']
            for window in windows:
                start = window['start_sample']/rate*1000
                end = (window['start_sample']+window['sample_count'])/rate*1000
                text.append(f"图 {window['image_index']} | {start:.6f}–{end:.6f} ms | "
                    f"{window['class_name']} {window['confidence']:.1%} | "
                    f"{window['probabilities_json']}")
            self.details.setPlainText('\n'.join(text))
        except Exception as exc:
            self.details.setPlainText(f'读取投票明细失败：{exc}')

    def replay_spectrum(self):
        row = self.table.currentRow()
        if not 0 <= row < len(self.records):
            self.status.setText('请先选择一条识别记录，再进行频谱回放。')
            return
        RecordedSpectrumDialog(self.records[row], self.store, self).exec()

    def closeEvent(self, event):
        if self.store is not None:
            self.store.close()
        super().closeEvent(event)


class RecognitionHistoryPage(QtWidgets.QWidget):
    """Data playback page with background history queries and IQ export."""

    PAGE_SIZE = 150
    return_to_monitor = QtCore.pyqtSignal()

    def __init__(self, path=None, parent=None):
        super().__init__(parent)
        from .inputs import FrequencyInput

        self.path = path
        self.records = []
        self.page = 0
        self.filters = {}
        self.loaded = False
        self._page_starts = [None]
        self._generation = 0
        self._working = False
        root = QtWidgets.QVBoxLayout(self)
        split = QtWidgets.QSplitter(QtCore.Qt.Orientation.Horizontal)
        root.addWidget(split)
        search = QtWidgets.QGroupBox("识别历史查询")
        left = QtWidgets.QVBoxLayout(search)
        go_back = QtWidgets.QPushButton("返回监视任务")
        go_back.clicked.connect(self.return_to_monitor.emit)
        left.addWidget(go_back)
        form = QtWidgets.QFormLayout()
        now = QtCore.QDateTime.currentDateTime()
        self.start = QtWidgets.QDateTimeEdit(now.addDays(-30))
        self.end = QtWidgets.QDateTimeEdit(now.addDays(1))
        for label, widget in (("开始时间", self.start), ("结束时间", self.end)):
            widget.setCalendarPopup(True)
            widget.setDisplayFormat("yyyy-MM-dd HH:mm:ss")
            form.addRow(label, widget)
        self.low = FrequencyInput(None, minimum_hz=0, allow_empty=True)
        self.high = FrequencyInput(None, minimum_hz=0, allow_empty=True)
        for label, widget in (("起始频率", self.low), ("终止频率", self.high)):
            widget.setPlaceholderText("留空不限")
            form.addRow(label, widget)
        left.addLayout(form)
        self.query_button = QtWidgets.QPushButton("查询历史")
        self.query_button.setObjectName("primary")
        self.query_button.clicked.connect(self.refresh)
        left.addWidget(self.query_button)
        self.progress = QtWidgets.QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(False)
        self.progress.setAccessibleName("历史查询与 IQ 读取进度")
        self.progress.hide()
        left.addWidget(self.progress)
        self.status = QtWidgets.QLabel("选择查询条件后读取历史记录")
        self.status.setWordWrap(True)
        self.status.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        left.addWidget(self.status)
        self.table = QtWidgets.QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(["编号", "时间", "中心 MHz", "带宽 MHz", "类别", "置信度", "方式"])
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().hide()
        self.table.itemSelectionChanged.connect(self._select_record)
        self.table.itemDoubleClicked.connect(lambda _: self.load_selected())
        left.addWidget(self.table, 1)
        row = QtWidgets.QHBoxLayout()
        self.previous_page = QtWidgets.QPushButton("上一页")
        self.next_page = QtWidgets.QPushButton("下一页")
        self.load_button = QtWidgets.QPushButton("读取选中记录")
        self.previous_page.clicked.connect(lambda: self._load_page(self.page - 1))
        self.next_page.clicked.connect(lambda: self._load_page(self.page + 1))
        self.load_button.clicked.connect(self.load_selected)
        for button in (self.previous_page, self.next_page, self.load_button):
            button.setEnabled(False)
            row.addWidget(button)
        left.addLayout(row)
        self.download_button = QtWidgets.QPushButton("下载选中 IQ…")
        self.download_button.setToolTip("将整条记录保存为双通道 int16 WAV，保留采样率，不重新采样")
        self.download_button.setEnabled(False)
        self.download_button.clicked.connect(self.download_selected)
        left.addWidget(self.download_button)
        self.model = QtWidgets.QLabel("选择记录查看模型来源")
        self.model.setTextFormat(QtCore.Qt.TextFormat.PlainText)
        self.model.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        self.model.setWordWrap(True)
        left.addWidget(self.model)
        split.addWidget(search)
        self.replay = RecordedSpectrumDialog(None, None, embedded=True)
        split.addWidget(self.replay)
        split.setCollapsible(0, False)
        split.setCollapsible(1, False)
        split.setSizes([510, 850])
        split.setStretchFactor(1, 1)

    def refresh(self):
        if self._working:
            return
        try:
            start, end = (datetime.fromtimestamp(widget.dateTime().toSecsSinceEpoch(), tz=timezone.utc)
                          for widget in (self.start, self.end))
            low, high = self.low.value_hz(), self.high.value_hz()
            if start > end or (low is not None and high is not None and low > high):
                raise ValueError("起始时间或频率不能大于终止值")
        except ValueError as error:
            self.status.setText(str(error))
            return
        filters = dict(start=start.isoformat(), end=end.isoformat(), low_hz=low, high_hz=high)
        self._load_page(0, filters=filters, starts=[None])

    def _load_page(self, page, *, filters=None, starts=None):
        filters = self.filters if filters is None else filters
        starts = self._page_starts if starts is None else starts
        if self._working or not 0 <= page < len(starts):
            return
        path, size = self.path, self.PAGE_SIZE

        def read_page():
            records = _history_read(path, query_history_page, **filters, before_id=starts[page], limit=size+1)
            return page, filters, starts, records

        self._start_job("query", f"正在查询历史 · 第 {page + 1} 页…", read_page)

    def _start_job(self, operation, message, run):
        self._generation += 1
        job = _HistoryJob(self._generation, operation, run)
        job.signals.finished.connect(self._finish_job, QtCore.Qt.ConnectionType.QueuedConnection)
        self.status.setText(message)
        self._set_working(True)
        QtCore.QThreadPool.globalInstance().start(job)

    def _set_working(self, working):
        self._working = working
        self.progress.setVisible(working)
        self.table.setEnabled(not working)
        self.query_button.setEnabled(not working)
        self.previous_page.setEnabled(not working and self.page > 0)
        self.next_page.setEnabled(not working and self.page + 1 < len(self._page_starts))
        self._select_record()

    @QtCore.pyqtSlot(int, str, object, str)
    def _finish_job(self, generation, operation, result, error):
        if generation != self._generation:
            return
        action = {"query": "查询历史", "replay": "读取 IQ", "download": "下载 IQ"}[operation]
        try:
            if error:
                self.status.setText(f"{action}失败：{error}")
            elif operation == "query":
                self._show_page(*result)
            elif operation == "replay":
                record, iq, rate, peak = result
                self.replay.show_iq(record, iq, rate, peak)
                self.status.setText(f"已读取记录 {record['id']} · {len(iq):,} 个复数 IQ 点")
            else:
                destination, count = result
                self.status.setText(f"已保存 {count:,} 个复数 IQ 点：{destination}")
        except Exception as exc:
            self.status.setText(f"{action}失败：{exc}")
        finally:
            self._set_working(False)

    def _show_page(self, page, filters, starts, records):
        self.page = page
        self.filters = filters
        self.loaded = True
        self.records = records[:self.PAGE_SIZE]
        self._page_starts = starts[:page+1]
        if len(records) > self.PAGE_SIZE:
            self._page_starts.append(self.records[-1]["id"])
        self.replay.clear_record()
        blocker = QtCore.QSignalBlocker(self.table)
        self.table.setUpdatesEnabled(False)
        try:
            self.table.clearContents()
            self.table.setRowCount(len(self.records))
            for row, record in enumerate(self.records):
                mode = {"manual": "指定", "automatic": "自动"}.get(record["task_mode"], "—")
                values = (str(record["id"]), record_datetime(record["created_utc"]),
                          f'{record["center_hz"]/1e6:.6f}', f'{record["bandwidth_hz"]/1e6:.6f}',
                          str(record["class_name"]), f'{record["confidence"]:.1%}', mode)
                for column, value in enumerate(values):
                    self.table.setItem(row, column, QtWidgets.QTableWidgetItem(value))
            self.table.clearSelection()
            self.table.setCurrentCell(-1, -1)
        finally:
            self.table.setUpdatesEnabled(True)
            blocker.unblock()
        self.status.setText(f"第 {page + 1} 页 · 本页 {len(self.records)} 条")

    def _selected(self):
        row = self.table.currentRow()
        return self.records[row] if 0 <= row < len(self.records) and self.table.selectedItems() else None

    def _select_record(self):
        record = self._selected()
        for button in (self.load_button, self.download_button):
            button.setEnabled(record is not None and not self._working)
        if record is None:
            self.model.setText("选择记录查看模型来源")
        else:
            self.model.setText(f'模型：{Path(str(record["model_path"]).replace(chr(92), "/")).name}\n'
                               f'SHA-256：{record["model_sha256"] or "未记录"}')
        self.model.setToolTip(str(record["model_path"]) if record else "")

    def load_selected(self):
        record = self._selected()
        if record is None or self._working:
            return
        if self.replay.record and self.replay.record["id"] == record["id"] and self.replay.raw_iq is not None:
            self.replay._stop_playback()
            return
        path = self.path

        def read_iq():
            iq, rate = _history_read(path, RecognitionStore.load_iq, record["id"])
            return record, iq, rate, replay_peak_spectrum(iq, max(1, round(rate*.01)))

        self._start_job("replay", f"正在读取记录 {record['id']} 的 IQ…", read_iq)

    def _iq_save_path(self, record):
        name = (f"record-{record['id']}_fc{record['center_hz']/1e6:.6f}MHz"
                f"_bw{record['bandwidth_hz']/1e6:.6f}MHz.wav")
        dialog = QtWidgets.QFileDialog(self, "下载选中 IQ")
        dialog.setAcceptMode(QtWidgets.QFileDialog.AcceptMode.AcceptSave)
        dialog.setNameFilter("IQ WAV (*.wav)")
        dialog.setDefaultSuffix("wav")
        dialog.selectFile(name)
        return dialog.selectedFiles()[0] if dialog.exec() == QtWidgets.QDialog.DialogCode.Accepted else ""

    def download_selected(self):
        record = self._selected()
        if record is None or self._working:
            return
        destination = self._iq_save_path(record)
        if not destination:
            return
        path, record_id = self.path, record["id"]
        cached = None
        if self.replay.record and self.replay.record["id"] == record_id and self.replay.raw_iq is not None:
            cached = (self.replay.raw_iq, self.replay.sample_rate)
        self._start_job("download", f"正在下载记录 {record_id} 的 IQ…",
                        lambda: _download_record(path, record_id, destination, cached))

    def hideEvent(self, event):
        self.replay._stop_playback()
        super().hideEvent(event)

    def shutdown(self):
        self._generation += 1
        self.replay.clear_record()
        self.loaded = False
        self.records = []
        self.page = 0
        self._page_starts = [None]
        self.table.setRowCount(0)
        self._set_working(False)
