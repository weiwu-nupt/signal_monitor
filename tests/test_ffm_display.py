import unittest
from dataclasses import asdict
from types import SimpleNamespace
from threading import Event
from unittest.mock import Mock, patch

import numpy as np
from PyQt6 import QtCore, QtGui, QtWidgets

from receiver.controller import FFMConfig, RxMode
from receiver.ffm_spectrum import FrequencyAxis, TraceProcessor
from receiver.integrate import _StandaloneWindow
from receiver.kudp_protocol import NB, WB
from receiver.kudp_receiver import KudpSpectrum
from receiver.mode_views import WaterfallPlot
from receiver.rx_protocol import SpectrumData
from fpga_closed_loop import Target


class TraceTests(unittest.TestCase):
    def test_maximum_and_minimum(self):
        for mode, expected in (("最大保持", [30, 40]), ("最小保持", [10, 20])):
            processor = TraceProcessor()
            processor.configure(mode)
            processor.apply([10, 40])
            np.testing.assert_equal(processor.apply([30, 20]), expected)

    def test_average_is_finite_window_linear_power(self):
        processor = TraceProcessor()
        processor.configure("平均", 2)
        processor.apply([0, np.nan])
        result = processor.apply([10, 20])
        np.testing.assert_allclose(result, [10 * np.log10(5.5), 20], atol=1e-5)
        np.testing.assert_allclose(processor.apply([10, 30]), [10, 10 * np.log10(550)], atol=1e-5)
        processor.configure("平均", 3)
        np.testing.assert_allclose(processor.apply([40, 50]), [40, 50])


class WindowTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def setUp(self):
        self.window = _StandaloneWindow()
        self.page = self.window.mgr.pages[RxMode.FFM]
        self.window.ensurePolished()
        self.window.grab()
        self.app.processEvents()

    def tearDown(self):
        self.window.close()
        self.window.deleteLater()
        self.app.processEvents()

    def test_default_config_and_units_preserved(self):
        self.assertEqual(asdict(self.page.get_config()), asdict(FFMConfig()))
        labels = [label.text() for label in self.window.findChildren(QtWidgets.QLabel)]
        self.assertFalse(any("固定频点" in text or "FFM" in text for text in labels))
        self.assertFalse(any("清除保持" in b.text() for b in self.window.findChildren(QtWidgets.QAbstractButton)))
        self.assertEqual([self.page.trace_mode.itemText(i) for i in range(4)], list(TraceProcessor.MODES))
        self.assertEqual(self.page.spectrum.getAxis("left").labelUnits, "dBm")
        self.assertEqual(self.page.spectrum.viewRange()[1], [-120, -20])

    def test_actions_are_in_sidebar_and_apply_starts(self):
        buttons = self.page.findChildren(QtWidgets.QPushButton)
        self.assertNotIn("开始", [button.text() for button in buttons])
        self.assertTrue(self.page.monitor_tab.isAncestorOf(self.page.btn_apply))
        self.assertTrue(self.page.monitor_tab.isAncestorOf(self.page.btn_pause))
        self.assertTrue(self.page.monitor_tab.isAncestorOf(self.page.btn_stop))
        self.assertGreaterEqual(self.page.monitor_tab.layout().contentsMargins().top(), 10)
        self.assertEqual(
            self.page.btn_apply.sizePolicy().horizontalPolicy(),
            QtWidgets.QSizePolicy.Policy.Fixed)
        self.assertLessEqual(
            self.page.btn_apply.width(), self.page.btn_apply.sizeHint().width() + 2)
        self.page.main_splitter.setSizes([1200, 0])
        self.app.processEvents()
        self.assertEqual(self.page.main_splitter.sizes()[1], 0)
        self.page.main_splitter.setSizes([1060, 330])
        with (patch.object(self.page, "_on_apply", return_value=True),
              patch.object(self.page.controller, "is_connected", return_value=True),
              patch.object(self.page.controller, "start") as start):
            self.page._on_start()
        start.assert_called_once_with()

    def test_pause_freezes_display_and_changes_to_continue(self):
        self.page.controller._mode = RxMode.FFM
        self.page._refresh_ms = 0
        first = SpectrumData(
            2_000_000_000, 320_000_000, 0, 3,
            np.array([10, 20, 30], dtype=np.float32))
        second = SpectrumData(
            2_000_000_000, 320_000_000, 0, 3,
            np.array([40, 50, 60], dtype=np.float32))
        self.page._on_spectrum(first)
        self.page._set_display_paused(True)
        self.assertEqual(self.page.btn_pause.text(), "继续")
        self.page._on_spectrum(second)
        np.testing.assert_allclose(self.page.spectrum.values, first.levels_db - 107)
        self.page._set_display_paused(False)
        self.assertEqual(self.page.btn_pause.text(), "暂停")
        self.page._on_spectrum(second)
        np.testing.assert_allclose(self.page.spectrum.values, second.levels_db - 107)

    def test_waterfall_uses_full_width_and_same_frequency_axis(self):
        source = np.arange(6401, dtype=np.float32)
        row = WaterfallPlot._downsample(source, 2048)
        self.assertEqual(row.shape, (2048,))
        self.assertTrue(np.all(np.isfinite(row)))
        self.assertEqual(row[-1], source[-1])
        self.assertIsInstance(self.page.spectrum.getAxis("bottom"), FrequencyAxis)
        self.assertIsInstance(self.page.waterfall.getAxis("bottom"), FrequencyAxis)
        np.testing.assert_allclose(
            self.page.spectrum.viewRange()[0], self.page.waterfall.viewRange()[0])

    def test_fpga_spectra_use_the_applied_rf_center_and_fine_trace_retains_peaks(self):
        self.page.panel.center.setText(750_000_000)
        self.assertTrue(self.page._on_apply())
        self.page._fpga_stream_changed(True)
        spectrum = self.page.spectrum
        for kind, spacing in ((NB, 781.25), (WB, 50_000)):
            offsets = np.arange(-204_800_000, 204_800_000, spacing)
            peak = np.searchsorted(offsets, -6_400_000)
            levels = np.full(len(offsets), 40, dtype=np.float32)
            levels[peak], levels[peak + 1] = 90, 0
            self.page._on_fpga_spectrum(KudpSpectrum(kind, 1, offsets, levels, ()))
            self.assertEqual(spectrum.frequencies[np.argmax(spectrum.values)], 743_600_000)
            self.assertEqual(spectrum.values[np.argmax(spectrum.values) + 1], 0)
            if kind == NB:
                drawn_x, drawn_y = spectrum.curve.getData()
                self.assertLess(len(drawn_x), len(spectrum.frequencies))
                self.assertEqual((np.min(drawn_y), np.max(drawn_y)), (40, 90))
                spectrum.setXRange(743_580_000, 743_620_000, padding=0)
                drawn_x, drawn_y = spectrum.curve.getData()
                self.assertEqual(drawn_x[np.argmax(drawn_y)], 743_600_000)
                self.assertEqual(np.min(drawn_y), 0)

    def test_live_recognition_keeps_t0_plot_and_marks_types_until_round_done(self):
        jobs = []
        page = self.page
        page.controller._mode = RxMode.FFM
        page._live_worker = SimpleNamespace(cancelled=Event(), submit=lambda *job: jobs.append(job))
        freq = np.array([-1e6, 0, 1e6])
        first = SpectrumData(2_000_000_000, 320_000_000, 0, 3, np.array([10, 20, 30]))
        second = SpectrumData(2_000_000_000, 320_000_000, 0, 3, np.array([40, 50, 60]))
        with patch.object(page.controller, "freeze_receiver_spectrum") as freeze:
            page._on_spectrum(first)
            page._on_fpga_targets([
                (1, Target("narrow", 0, -1_000_000, 5_000_000, 0), "待下发"),
                (2, Target("wide", 0, 1_000_000, 5_000_001, 0), "待下发"),
            ])
            page._on_fpga_spectrum(KudpSpectrum(WB, 1, freq, np.array([9, 9, 9]), ()))
            page._on_spectrum(second)
            self.assertEqual(len(jobs), 1)
            freeze.assert_called_once_with(True)
            np.testing.assert_equal(page.spectrum.values, first.levels_db - 107)
            np.testing.assert_equal(jobs[0][0].levels_db, first.levels_db)
            self.assertFalse(page.show_recognition.isChecked())
            self.assertTrue(all(not region.isVisible() for region in page._fpga_regions))
            page.show_recognition.setChecked(True)
            self.assertTrue(all(region.isVisible() for region in page._fpga_regions))
            page.show_recognition.setChecked(False)
            self.assertTrue(all(not region.isVisible() for region in page._fpga_regions))
            self.assertEqual(page.fpga_table.rowCount(), 2)
            self.assertEqual(page.fpga_table.item(0, 3).foreground().color().name(), "#44bfff")
            self.assertEqual(page.fpga_table.item(1, 3).foreground().color().name(), "#ffa64d")
            page.recognition_bandwidth.narrow_peak.setValue(11.5)
            page.recognition_bandwidth.minimum.setText("0.02")
            page.recognition_bandwidth.maximum.setText("10")
            page.recognition_bandwidth.apply_button.click()
            self.assertEqual(jobs[0][0].narrow_peak_db, 10.0)
            self.assertIsNone(jobs[0][3].bandwidth_min_hz)
            page._on_fpga_round_done()
            freeze.assert_called_with(False)
            page._on_spectrum(second)
            self.assertEqual(len(jobs), 2)
            frame, rf_center, span, bandwidth_filter = jobs[1]
            self.assertEqual((frame.message_id, frame.first_bin_hz, frame.bin_spacing_hz, rf_center, span),
                             (2, 1.84e9, 160e6, 2e9, 320e6))
            self.assertEqual(frame.narrow_peak_db, 11.5)
            self.assertEqual((bandwidth_filter.bandwidth_min_hz, bandwidth_filter.bandwidth_max_hz),
                             (20_000, 10_000_000))
            self.assertEqual(page.fpga_table.rowCount(), 0)
            np.testing.assert_equal(page.spectrum.values, second.levels_db - 107)

    def test_fpga_udp_round_uses_frozen_frame_and_actual_rf_center(self):
        from fpga_closed_loop import EnergyDetector
        from receiver.fpga_recognition import detect_receiver_spectrum

        page, jobs = self.page, []
        page.panel.center.setText(750_000_000)
        page._apply_display_axes(page.get_config())
        stream = Mock()
        page.controller._fpga_udp = stream
        page.controller._fpga_rf_configured = True
        page._fpga_stream_changed(True)
        page._connection_changed(True)
        page._live_worker = SimpleNamespace(cancelled=Event(), submit=lambda *job: jobs.append(job))
        try:
            self.assertTrue(page.fpga_recognition_button.isEnabled())
            self.assertFalse(page.fpga_recognition_button.isHidden())
            self.assertFalse(page.show_recognition.isHidden())
            offsets = np.arange(-4e6, 4e6, 50e3)
            levels = np.zeros_like(offsets)
            levels[59:62] = 22
            levels[60] = 24
            page._last_ffm_update_ms = QtCore.QDateTime.currentMSecsSinceEpoch()
            page._on_fpga_spectrum(KudpSpectrum(WB, 35, offsets, levels, ()))
            page._on_fpga_spectrum(KudpSpectrum(WB, 36, offsets, levels + 5, ()))

            stream.freeze_spectra.assert_called_once_with(True)
            self.assertEqual(len(jobs), 1)
            frame, center, span, _ = jobs[0]
            self.assertEqual((center, span, frame.message_id, frame.spectrum_kind),
                             (750e6, 320e6, 35, "coarse"))
            target, = detect_receiver_spectrum(EnergyDetector(smoothing=0), frame, center)
            self.assertEqual((target.center_hz, target.bandwidth_hz), (-1_000_000, 150_000))
            self.assertEqual(page.spectrum.frequencies[np.argmax(page.spectrum.values)], 749e6)
            np.testing.assert_equal(page.spectrum.rendered_levels, levels)

            page._on_fpga_round_done()
            stream.freeze_spectra.assert_called_with(False)
            page.trace_mode.setCurrentText("平均")
            fine_axis = np.arange(524288)*781.25-204.8e6
            fine_levels = np.full(len(fine_axis), 5.)
            for number in (37, 38):
                page._on_fpga_spectrum(KudpSpectrum(NB, number, fine_axis, fine_levels, (),
                                                    confirmation_count=number-36))
                self.assertFalse(page._live_busy)
                self.assertEqual(len(jobs), 1)
            page._on_fpga_spectrum(KudpSpectrum(NB, 39, fine_axis, fine_levels+15, (),
                                                confirmation_count=3, confirmed_levels_db=fine_levels))
            self.assertEqual([job[0].message_id for job in jobs], [35, 39])
            self.assertEqual(jobs[1][0].spectrum_kind, "fine")
            self.assertEqual(jobs[1][0].first_bin_hz, 750e6 - 204.8e6)
            np.testing.assert_equal(jobs[1][0].levels_db, fine_levels)
            a, b = np.searchsorted(fine_axis, [-160e6, 160e6])
            np.testing.assert_equal(page.spectrum.display_values, fine_levels[a:b])
        finally:
            page._live_worker = None
            page.controller._fpga_udp = None

    def test_fpga_udp_recognition_shares_socket_and_stopping_only_recognition_keeps_it_open(self):
        from receiver.fpga_recognition import FPGARecognitionConfig
        from pathlib import Path

        controller = self.page.controller
        stream = Mock()
        stream.defer_detection = False
        controller._fpga_udp = stream
        controller._fpga_rf_configured = True
        controller._running = True
        controller._mode = RxMode.FFM
        config = FPGARecognitionConfig(Path("model.pt"))
        try:
            with patch("receiver.kudp_receiver.KudpSpectrumReceiver") as new_socket:
                worker = controller.create_fpga_recognition(config)
                new_socket.assert_not_called()
            self.assertIs(worker.stream, stream)
            self.assertEqual(worker.spectrum_source, "fpga_udp")
            self.assertTrue(stream.defer_detection)
            self.assertTrue(stream.confirm_narrow)
            worker.stopped.emit("mock recognition error")
            stream.close.assert_not_called()
            stream.freeze_spectra.assert_called_once_with(False)
            self.assertFalse(stream.defer_detection)
            self.assertFalse(stream.confirm_narrow)
            self.assertTrue(controller.fpga_udp_active)
            self.assertFalse(controller.fpga_recognizing)

            worker = controller.create_fpga_recognition(config)
            controller.stop()
            self.assertTrue(worker.cancelled.is_set())
            stream.close.assert_not_called()
            worker.stopped.emit("")
            stream.close.assert_called_once_with()
            self.assertFalse(controller.fpga_udp_active)
            self.assertFalse(controller.running)
        finally:
            controller._fpga_worker = controller._fpga_udp = None

    def test_fpga_reconnects_and_verifies_latest_band_without_clicking_connect(self):
        from receiver.fpga_recognition import FPGARecognitionConfig
        from pathlib import Path

        page, controller = self.page, self.page.controller
        stream = Mock(error=None)
        stream.spectra_frozen = False
        stream.freeze_spectra.side_effect = lambda frozen: setattr(stream, 'spectra_frozen', frozen)
        stream.take_frame.return_value = None
        endpoint = ('192.0.2.3', 5025)
        board, listen = ('192.0.2.4', 1234), ('127.0.0.1', 8080)

        def poll(now):
            with patch('receiver.controller.time.monotonic', return_value=now):
                controller._poll_fpga_udp()

        with patch('receiver.kudp_receiver.KudpSpectrumReceiver', return_value=stream) as subscribe, \
             patch('receiver.tcp_control.socket.create_connection') as tcp, \
             patch('receiver.integrate.FpgaUdpDialog') as dialog, \
             patch('receiver.controller.Thread', side_effect=lambda **kw: SimpleNamespace(start=kw['target'])), \
             patch.object(controller.udp, 'open_ports') as receiver_data:
            self.window.mgr.cfg = SimpleNamespace(receiver_ip=endpoint[0], tcp_port=endpoint[1])
            dialog.return_value.exec.return_value = QtWidgets.QDialog.DialogCode.Accepted
            dialog.return_value.values.return_value = (board, listen, 2, None)
            sock = tcp.return_value.__enter__.return_value
            tcp.side_effect = OSError('接收机尚未开机')
            page.panel.center.setText(4_000_000_000)
            self.window.mgr._open_fpga_udp()
            self.assertTrue(controller.fpga_udp_active)
            self.assertTrue(stream.spectra_frozen)
            self.assertFalse(controller.tcp.is_connected())
            with self.assertRaisesRegex(RuntimeError, '尚未完成接收机调谐'):
                controller.create_fpga_recognition(FPGARecognitionConfig(Path('model.pt')))
            poll(1)
            poll(1.1)
            self.assertTrue(controller.fpga_baseband_only)
            self.assertFalse(page.fpga_recognition_button.isEnabled())
            self.assertFalse(stream.spectra_frozen)
            self.assertEqual(page.spectrum.getAxis('bottom').labelText, '频偏')
            tcp.assert_called_once_with(endpoint, timeout=2.0)

            tcp.side_effect = None
            sock.recv.side_effect = [b'400000', b'0000\r', b'\n320000000\r\n']
            poll(5)
            poll(5.1)
            self.assertFalse(controller.fpga_rf_configured)
            poll(5.5)
            sent = [call.args[0] for call in sock.sendall.call_args_list]
            self.assertEqual(sent[:4], [b'TRAC OFF\r', b'FREQuency:MODE FIXed\r',
                                       b'FREQuency 4000.0 MHz\r', b'FREQuency:SPAN 320000.0 kHz\r'])
            self.assertIn(b'TRACe:MED SPECtrum\r', sent)
            self.assertEqual(sent[-3:], [b'TRAC ON\r', b'FREQuency?\r', b'FREQuency:SPAN?\r'])
            self.assertFalse(any(command.startswith(b'TRAC:UDP') for command in sent))
            self.assertEqual(page._configured_band, (4e9, 320e6))
            self.assertTrue(controller.fpga_rf_configured)

            tcp.side_effect = OSError('接收机重启')
            poll(9)
            poll(9.1)
            self.assertFalse(controller.fpga_rf_configured)
            self.assertFalse(page.fpga_recognition_button.isEnabled())

            page.panel.center.setText(2_000_000_000)
            page.panel.span.setCurrentIndex(page.panel.span.findData(160_000.0))
            tcp.side_effect = None
            sock.recv.side_effect = [b'4000000000\r', b'320000000\r']
            self.assertTrue(page._on_apply())
            poll(10)
            poll(10.1)
            self.assertIn('不一致', controller._fpga_tune_error)
            self.assertEqual(page._configured_band, (2e9, 160e6))
            self.assertFalse(controller.fpga_rf_configured)
            offsets = np.arange(-100e3, 150e3, 50e3)
            stream.take_frame.return_value = KudpSpectrum(WB, 99, offsets, np.array([5, 6, 30, 4, 8.]), ())
            poll(10.2)
            self.assertFalse(stream.spectra_frozen)
            np.testing.assert_array_equal(page.spectrum.frequencies, offsets)
            self.assertEqual(page.spectrum.getAxis('bottom').labelText, '频偏')
            self.assertIn('仅显示频偏', page.fpga_stream_info.text())
            self.assertFalse(page.fpga_recognition_button.isEnabled())
            with self.assertRaisesRegex(RuntimeError, '尚未完成接收机调谐'):
                controller.create_fpga_recognition(FPGARecognitionConfig(Path('model.pt')))

            sock.recv.side_effect = [b'2000000000\r', b'160000000\r']
            poll(14)
            poll(14.1)
            poll(14.5)
            np.testing.assert_array_equal(page.spectrum.frequencies, 2e9 + offsets)
            self.assertEqual(page._configured_band, (2e9, 160e6))
            self.assertTrue(page.fpga_recognition_button.isEnabled())
            subscribe.assert_called_once()
            stream.close.assert_not_called()
            receiver_data.assert_not_called()
            controller.disconnect_receiver()
            attempts = tcp.call_count
            poll(20)
            self.assertEqual(tcp.call_count, attempts)

    def test_recognition_marks_draw_when_enabled_before_detections_arrive(self):
        page = self.page
        page.show_recognition.setChecked(True)
        page._on_fpga_targets([(1, Target("narrow", 0, 0, 25_000, 0), "待下发")])
        self.assertTrue(page._fpga_regions[0].isVisible())

    def test_apply_filter_hides_current_and_late_rows_without_remapping_result_ids(self):
        page = self.page
        page.show_recognition.setChecked(True)
        candidates = [(1, Target("narrow", 0, -40_000_000, 20_312, 0), "待下发"),
                      (2, Target("wide", 0, 0, 36_958_594, 0), "待下发"),
                      (3, Target("narrow", 0, 96_000_000, 8_594, 0), "待下发")]
        page._on_fpga_targets(candidates)
        self.assertEqual(len(page._fpga_regions), 3)
        page.recognition_bandwidth.minimum.setText("1")
        page.recognition_bandwidth.apply_button.click()
        self.assertEqual(len(page._fpga_regions), 1)
        self.assertEqual(page.fpga_table.rowCount(), 1)
        self.assertEqual(page.fpga_table.item(0, 0).text(), "S002")
        page._on_fpga_targets(candidates)  # a result already queued before Apply
        page._on_fpga_row_changed(1, "不应显示")
        page._on_fpga_row_changed(2, "宽带结果")
        self.assertEqual(page.fpga_table.item(0, 4).text(), "宽带结果")
        self.assertEqual(len(page._fpga_regions), 1)

    def test_click_spectrum_reveals_table_and_scrolls_to_the_matching_row(self):
        from PyQt6 import QtTest

        page = self.page
        page.show_recognition.setChecked(True)
        page.fpga_table.show()
        self.window.show()
        self.app.processEvents()
        page._ffm_vertical_splitter.setSizes([420, 0, 0])
        targets = [(i + 1, Target("narrow", 0, -140_000_000 + i*4_000_000, 2_000_000, 0),
                    "待下发") for i in range(60)]
        targets.append((61, Target("wide", 0, 88_000_000, 20_000_000, 0), "待下发"))
        page._on_fpga_targets(targets)
        view = page.spectrum.getViewBox()
        frequency = 2e9 + targets[57][1].center_hz  # overlaps the wide target
        y_min, y_max = view.viewRange()[1]
        point = page.spectrum.mapFromScene(view.mapViewToScene(QtCore.QPointF(frequency, (y_min+y_max)/2)))
        QtTest.QTest.mouseClick(page.spectrum.viewport(), QtCore.Qt.MouseButton.LeftButton, pos=point)
        self.app.processEvents()
        self.assertEqual(page.fpga_table.currentRow(), 57)
        self.assertEqual(page.fpga_table.currentItem().text(), "S058")
        self.assertGreater(page._ffm_vertical_splitter.sizes()[-1], 0)
        self.assertGreater(page.fpga_table.verticalScrollBar().value(), 0)

    def test_hardware_bandwidth_description_has_no_manual_sample_rate(self):
        control = self.page.recognition_bandwidth
        self.assertTrue(control.rate_multiplier.isHidden())
        self.assertTrue(control.summary.isHidden())
        self.assertEqual([button.text() for button in control.findChildren(QtWidgets.QPushButton)], ["应用"])
        self.assertFalse(any("中心忽略" in label.text() for label in control.findChildren(QtWidgets.QLabel)))
        text = control.summary.text()
        for expected in ("6.25 kHz–5 MHz", ">5 MHz 至 62.5 MHz", "126 路", "2 路"):
            self.assertIn(expected, text)

    def test_recognition_sidebar_tabs_and_imported_checkpoint(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        page = self.page
        self.assertEqual([page.sidebar_tabs.tabText(i) for i in range(page.sidebar_tabs.count())],
                         ["监视任务", "信号识别"])
        page.sidebar_tabs.setCurrentIndex(1)
        self.assertTrue(page.monitor_tab.isHidden())
        self.assertFalse(page.recognition_panel.isAncestorOf(page.btn_apply))
        self.assertEqual(page.task_mode.itemText(1), "指定信号（循环）")
        self.assertTrue(page.recognition_status.isHidden())
        page.task_mode.setCurrentIndex(1)
        self.assertTrue(page.recognition_bandwidth.isHidden())
        self.assertFalse(page.manual_targets.isHidden())
        self.assertEqual(page.fpga_recognition_button.text(), "下发指定任务")
        manual_labels = page.manual_targets.findChildren(QtWidgets.QLabel)
        self.assertFalse(any("CSV" in label.text() for label in manual_labels))
        self.assertTrue(any(button.text() == "导入 CSV"
                            for button in page.manual_targets.findChildren(QtWidgets.QPushButton)))
        with TemporaryDirectory() as directory:
            model = Path(directory) / "custom.pth"
            model.touch()
            with (patch.object(QtWidgets.QFileDialog, "getOpenFileName", return_value=(str(model), "")),
                  patch("recognition_settings.remember_checkpoint") as save):
                page._import_model()
            self.assertEqual(page._checkpoint, str(model.resolve()))
            self.assertIn("custom.pth", page.model_status.text())
            save.assert_called_once_with(model)

    def test_fixed_targets_leave_the_monitor_spectrum_live(self):
        page = self.page
        page.controller._mode = RxMode.FFM
        page._refresh_ms = 0
        page._manual_run = True
        jobs = []
        page._live_worker = SimpleNamespace(cancelled=Event(), submit=lambda *job: jobs.append(job))
        try:
            for sequence in range(2):
                frame = SpectrumData(2_000_000_000, 320_000_000, 0, 3,
                                     np.array([10, 20, 30]) + sequence)
                page._on_spectrum(frame)
            self.assertEqual(jobs, [])
            self.assertFalse(page._live_busy)
            np.testing.assert_equal(page.spectrum.values, [-96, -86, -76])
        finally:
            page._live_worker = None
            page._manual_run = False

    def test_recognition_starts_directly_with_fixed_capture_settings(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from receiver.xdma_capture import BUNDLED_RECORDER

        page = self.page
        targets = ((2_010_000_000, 200_000),)
        with TemporaryDirectory() as directory:
            model = Path(directory) / "custom.pth"
            model.touch()
            page._checkpoint = str(model)
            for manual in (False, True):
                with self.subTest(manual=manual):
                    page.task_mode.setCurrentIndex(int(manual))
                    worker = Mock()
                    with (patch.object(page, "_on_start"),
                          patch.object(page.manual_targets, "values", return_value=targets),
                          patch.object(page.controller, "create_fpga_recognition", return_value=worker) as create,
                          patch.object(QtWidgets.QDialog, "exec", side_effect=AssertionError("unexpected dialog"))):
                        page._toggle_fpga_recognition()
                    try:
                        config = create.call_args.args[0]
                        self.assertEqual(config.checkpoint, model.resolve())
                        self.assertEqual(config.recorder, BUNDLED_RECORDER)
                        from storage_layout import configured_data_root
                        self.assertEqual(config.data_root, configured_data_root())
                        self.assertEqual(config.capture_mode, 1)
                        self.assertTrue(config.sudo)
                        self.assertEqual(config.board, ("192.168.5.20", 1234))
                        self.assertEqual(config.listen, ("0.0.0.0", 8080))
                        self.assertIsNone(config.board_tx_port)
                        self.assertEqual(config.manual_rf_targets, targets if manual else None)
                        worker.thread.start.assert_called_once_with()
                        if manual:
                            worker.submit.assert_called_once_with(None, *page._configured_band, None)
                        else:
                            worker.submit.assert_not_called()
                    finally:
                        page._on_fpga_recognition_stopped("")

    def test_recognition_without_model_prompts_inline(self):
        self.page._checkpoint = ""
        with patch.object(self.page.controller, "create_fpga_recognition") as create:
            self.page._toggle_fpga_recognition()
        create.assert_not_called()
        self.assertFalse(self.page.recognition_status.isHidden())
        self.assertIn("导入模型", self.page.recognition_status.text())

    def test_receiver_gate_rejects_queued_spectra_from_before_resume(self):
        from time import monotonic

        controller = self.page.controller
        seen = []
        controller.spectrumReady.connect(seen.append)
        controller.freeze_receiver_spectrum(True)
        during_freeze = SpectrumData(2_000_000_000, 320_000_000, 0, 3, np.zeros(3),
                                     received_at=monotonic())
        controller._on_udp_data(8000, during_freeze)
        controller.freeze_receiver_spectrum(False)
        controller._on_udp_data(8000, during_freeze)
        fresh = SpectrumData(2_000_000_000, 320_000_000, 0, 3, np.zeros(3),
                             received_at=monotonic())
        controller._on_udp_data(8000, fresh)
        self.assertEqual(len(seen), 1)
        self.assertIs(seen[0], fresh)

    def test_hover_uses_separate_frequency_and_level_labels(self):
        plot = self.page.spectrum
        frequencies = np.array([1.9e9, 2.0e9, 2.1e9])
        plot.update_spectrum(frequencies, [-80, -70, -90])
        point = plot.getViewBox().mapViewToScene(QtCore.QPointF(2.0e9, -70))
        plot._mouse_moved((point,))
        self.assertTrue(plot.level_label.isVisible())
        self.assertTrue(plot.frequency_label.isVisible())
        self.assertIn("dBm", plot.level_label.toPlainText())
        self.assertIn("GHz", plot.frequency_label.toPlainText())
        plot.update_spectrum(frequencies, [-80, -50, -90], render=False)
        self.assertIn("-70.00", plot.level_label.toPlainText())
        plot.render_trace()
        self.assertIn("-50.00", plot.level_label.toPlainText())

    def test_plain_editors_and_frequency_units(self):
        self.assertEqual(self.page.panel.findChildren(QtWidgets.QAbstractSpinBox), [])
        self.page.panel.center.editor.setText("100.123456")
        self.page.panel.center.unit.setCurrentText("MHz")
        self.assertAlmostEqual(self.page.get_config().center_mhz, 100.123456)
        self.page.panel.center.editor.clear()
        with self.assertRaises(ValueError):
            self.page.get_config()
        self.page.panel.center.setText(9e9)
        with self.assertRaises(ValueError):
            self.page.get_config()

    def test_gain_controls_and_rf_mode(self):
        panel = self.page.panel
        panel.attauto.setCurrentIndex(panel.attauto.findData(True))
        self.assertFalse(panel.rfatt.isEnabled())
        panel.rfmode.setCurrentIndex(panel.rfmode.findData("LOWNoise"))
        commands = []
        with patch.object(self.page.controller.tcp, "send_many", commands.extend):
            self.page.controller._apply_ffm(panel.get_config())
        self.assertTrue(any("LOWNoise" in command for command in commands))

    def test_document_parameters_and_measurement_commands(self):
        panel = self.page.panel
        labels = [label.text() for label in panel.findChildren(QtWidgets.QLabel)]
        self.assertIn("参考电平 dBm", labels)
        self.assertIn("标称间隔 dB", labels)
        self.assertIn("间隔数量", labels)
        self.assertIn("XdB 带宽（dB）", labels)
        self.assertEqual(panel.display_scale(), (-20, 10, 10))
        self.assertIn("-120 ～ -20 dBm", panel.range_hint.text())
        self.assertEqual(panel.span.currentData(), 320_000.0)
        self.assertGreaterEqual(panel.bw.findData(120.0), 0)
        self.assertEqual(panel.bw.findData(100.0), -1)
        panel.xdb_band.setText("40")
        panel.beta_band.setText("2.5")
        panel.meas_time.setText("50")
        commands = []
        with patch.object(self.page.controller.tcp, "send_many", commands.extend):
            self.page.controller._apply_ffm(panel.get_config())
        self.assertIn("MEASure:BANDwidth:XDB 40.0", commands)
        self.assertIn("MEASure:BANDwidth:BETA 2.5", commands)
        self.assertIn("MEASure:TIME:AUTomation OFF", commands)
        self.assertIn("MEASure:TIME 50.0 ms", commands)
        self.assertFalse(any("STEP" in c for c in commands))

    def test_document_bounds_and_bandwidth_relationship(self):
        panel = self.page.panel
        with self.assertRaisesRegex(ValueError, "320000"):
            FFMConfig(span_khz=320_000.001).validate()
        for editor, bad in ((panel.xdb_band, "101"), (panel.beta_band, "-1"),
                            (panel.meas_time, "10001")):
            original = editor.text()
            editor.setText(bad)
            with self.assertRaises(ValueError):
                panel.get_config()
            editor.setText(original)
        panel.center.setText(-1)
        with self.assertRaises(ValueError):
            panel.get_config()
        panel.center.setText(2_000_000_000)
        panel.span.setCurrentIndex(panel.span.findData(2000.0))
        panel.bw.setCurrentIndex(panel.bw.findData(120.0))
        self.assertEqual(panel.get_config().bandwidth_khz, 120)

    def test_frequency_step_is_local_tuning(self):
        panel = self.page.panel
        panel.step.setCurrentIndex(panel.step.findData(25.0))
        event = QtGui.QKeyEvent(QtCore.QEvent.Type.KeyPress, QtCore.Qt.Key.Key_Up,
                               QtCore.Qt.KeyboardModifier.NoModifier)
        self.app.sendEvent(panel.center.editor, event)
        self.assertEqual(panel.center.value_hz(), 2_000_025_000)

    def test_fractional_tuning_does_not_accumulate_integer_rounding(self):
        panel = self.page.panel
        panel.span.setCurrentIndex(panel.span.findData(5000.0))
        self.assertEqual(panel.step.currentText(), "390.625 Hz")
        self.assertEqual(panel.center.step_hz, 390.625)
        for _ in range(8):
            self.app.sendEvent(panel.center.editor, QtGui.QKeyEvent(
                QtCore.QEvent.Type.KeyPress, QtCore.Qt.Key.Key_Up, QtCore.Qt.KeyboardModifier.NoModifier))
        self.assertEqual(panel.center.value_hz(), 2_000_003_125)
        self.assertEqual(panel.get_config().center_mhz, 2000.003125)

    def test_discrete_span_and_requested_limits(self):
        panel = self.page.panel
        self.assertEqual([panel.step.itemData(i) for i in range(panel.step.count())],
                         [25, 50, 100, 200])
        self.assertFalse(panel.span.isEditable())
        self.assertEqual(panel.span.currentText(), "320 MHz")
        expected = [2, 5, 10, 20, 40, 80, 160, 320]
        self.assertEqual([panel.span.itemText(i) for i in range(panel.span.count())],
                         [f"{mhz} MHz" for mhz in expected])
        for hz in (0, 8_000_000_000):
            panel.center.setText(hz)
            self.assertEqual(panel.get_config().center_mhz, hz / 1e6)
        for mhz, minimum_khz in zip(expected, (.390625, .390625, .78125, 1.5625, 3.125, 6.25, 12.5, 25)):
            panel.span.setCurrentIndex(panel.span.findData(mhz * 1000))
            config = panel.get_config()
            self.assertEqual(config.span_khz, mhz * 1000)
            self.assertEqual(panel.step.itemData(0), minimum_khz)
            self.assertEqual(config.step_khz, minimum_khz)
            commands = []
            with patch.object(self.page.controller.tcp, "send_many", commands.extend):
                self.page.controller._apply_ffm(config)
            self.assertIn(f"FREQuency:SPAN {float(mhz * 1000)} kHz", commands)
        for invalid in (0, 1000, 3000, 409600):
            with self.assertRaises(ValueError):
                FFMConfig(span_khz=invalid).validate()
        with self.assertRaisesRegex(ValueError, "频谱步进"):
            FFMConfig(span_khz=320_000, step_khz=12.5).validate()
        panel.step.setCurrentIndex(panel.step.findData(50.0))
        panel.span.setCurrentIndex(panel.span.findData(160_000))
        self.assertEqual(panel.get_config().step_khz, 50.0)

    def test_user_parameter_list_and_zero_defaults(self):
        panel = self.page.panel
        labels = [label.text() for label in panel.findChildren(QtWidgets.QLabel)]
        for removed in ("参考时钟", "电平触发", "触发电平", "静噪门限", "射频模式 2",
                        "高性能模式", "回放速度", "红色占有率", "频率偏移", "射频输出模式"):
            self.assertFalse(any(removed in label for label in labels), removed)
        self.assertEqual(panel.get_config().beta_band_pct, 0)
        self.assertTrue(panel.parameter_tabs.widget(2).isAncestorOf(panel.bw))
        commands = []
        with patch.object(self.page.controller.tcp, "send_many", commands.extend):
            self.page.controller._apply_ffm(panel.get_config())
        self.assertIn("MEASure:BANDwidth:BETA 0.0", commands)
        self.assertFalse(any("THReshold" in command or "OFFSet" in command for command in commands))

    def test_hold_includes_frames_between_repaints_and_reset(self):
        self.page.controller._mode = RxMode.FFM
        self.page.trace_mode.setCurrentText("最大保持")
        self.page._last_ffm_update_ms = QtCore.QDateTime.currentMSecsSinceEpoch()
        for values in ([10, 20, 30], [50, 60, 70], [5, 6, 7]):
            self.page._on_spectrum(SpectrumData(2_000_000_000, 320_000_000, 0, 3, np.array(values)))
        np.testing.assert_allclose(self.page.spectrum.display_values, [-57, -47, -37])
        with patch.object(self.page.controller, "apply_mode"):
            self.assertTrue(self.page._on_apply())
        self.assertEqual(self.page.spectrum.values.size, 0)
        self.assertTrue(np.all(self.page.waterfall._img == -120))
        self.assertIsNotNone(self.page.waterfall._item.scene())

    def test_frequency_change_resets_hold(self):
        plot = self.page.spectrum
        plot.set_trace_mode("最大保持")
        plot.update_spectrum([1, 2, 3], [100, 100, 100])
        plot.update_spectrum([4, 5, 6], [10, 10, 10])
        np.testing.assert_equal(plot.display_values, [10, 10, 10])

    def test_horizontal_zoom_level_controls_and_auto_adjust(self):
        plot = self.page.spectrum
        self.assertEqual(list(plot.getViewBox().state["mouseEnabled"]), [True, False])
        x_before, y_before = plot.viewRange()
        position = plot.mapFromScene(plot.getViewBox().sceneBoundingRect().center())
        wheel = QtGui.QWheelEvent(QtCore.QPointF(position), QtCore.QPointF(position),
                                 QtCore.QPoint(), QtCore.QPoint(0, 120),
                                 QtCore.Qt.MouseButton.NoButton, QtCore.Qt.KeyboardModifier.NoModifier,
                                 QtCore.Qt.ScrollPhase.NoScrollPhase, False)
        self.app.sendEvent(plot.viewport(), wheel)
        x_after, y_after = plot.viewRange()
        self.assertLess(x_after[1]-x_after[0], x_before[1]-x_before[0])
        np.testing.assert_allclose(y_after, y_before)
        self.app.processEvents()
        np.testing.assert_allclose(self.page.waterfall.viewRange()[0], x_after, atol=1)
        self.assertFalse(self.page._auto_adjust())  # no displayed frame yet
        np.testing.assert_allclose(plot.viewRange()[0], x_after, rtol=0, atol=.01)
        self.page.panel.lvspan.setValue(7)
        self.page.panel.interval_count.setValue(5)
        spacing_before = self.page.panel.lvspan.value()
        frequencies = np.linspace(*x_before, 101)
        plot.update_spectrum(frequencies, np.r_[np.full(100, 20), 60])
        plot.update_spectrum(frequencies, np.full(101, 200), render=False)
        self.page._auto_adjust()
        np.testing.assert_allclose(plot.viewRange()[0], x_after, rtol=0, atol=.01)
        np.testing.assert_allclose(self.page.waterfall.viewRange()[0], x_after, rtol=0, atol=1)
        self.assertEqual(plot.viewRange()[1], [30, 65])
        self.assertEqual(self.page.waterfall._levels, (30, 65))
        self.assertEqual(self.page.panel.lvspan.value(), spacing_before)
        self.assertEqual(self.page.panel.interval_count.value(), 5)
        self.assertEqual(self.page.panel.ref.value() % 5, 0)
        old_top = self.page.panel.ref.value()
        self.page._shift_reference(1)
        self.assertEqual(self.page.panel.ref.value(), old_top + self.page.panel.lvspan.value())
        self.assertEqual(plot.viewRange()[1][1], self.page.panel.ref.value())

    def test_stream_units_keep_separate_references(self):
        page = self.page
        page.panel.ref.setValue(-40)
        page._update_level_scale()
        page._fpga_stream_changed(True)
        self.assertEqual(page.spectrum.getAxis("left").labelUnits, "dB")
        self.assertEqual(page.spectrum.viewRange()[1][-1], 120)
        page.panel.ref.setValue(155)
        page._fpga_stream_changed(False)
        self.assertEqual(page.spectrum.getAxis("left").labelUnits, "dBm")
        self.assertEqual(page.spectrum.viewRange()[1][-1], -40)
        page._fpga_stream_changed(True)
        self.assertEqual(page.spectrum.viewRange()[1][-1], 155)

    def test_invalid_input_does_not_start_receiver(self):
        self.page.panel.center.editor.clear()
        with patch.object(QtWidgets.QMessageBox, "warning"), patch.object(self.page.controller, "start") as start:
            self.page._on_start()
        start.assert_not_called()


if __name__ == "__main__":
    unittest.main()
