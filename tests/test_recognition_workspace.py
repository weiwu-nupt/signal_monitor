import tempfile
import unittest
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PyQt6 import QtWidgets

from fpga_closed_loop import TargetFilter
from receiver.manual_targets import baseband_targets, parse_targets
from receiver.fpga_recognition import plan_live_batches
from receiver.recognition_history import RecognitionHistoryPage, query_history
from recognition_results import WindowPrediction, majority_result
from recognition_store import RecognitionStore


class RecognitionWorkspaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_manual_requests_are_absolute_and_subject_to_hardware_limits(self):
        requests = parse_targets([("2120", "18.5"), ("2100.075", "0.25")])
        targets = baseband_targets(requests, 2e9, 320e6)
        self.assertEqual([(t.center_hz, t.bandwidth_hz, t.target_type) for t in targets],
                         [(100_075_000, 250_000, "narrow"), (120_000_000, 18_500_000, "wide")])
        rows, batches = plan_live_batches(targets, TargetFilter())
        self.assertEqual(len(batches), 2)
        self.assertEqual([state for _, _, state in rows], ["待下发", "待下发"])
        # Reject a signal whose center is in range but whose occupied band is not.
        with self.assertRaisesRegex(ValueError, "超出当前接收机频段"):
            baseband_targets(parse_targets([("2159.9", "1")]), 2e9, 320e6)
        with self.assertRaisesRegex(ValueError, "重复"):
            parse_targets([("2100", "1"), ("2100.0", "1.000")])

    def test_history_filters_metadata_and_replays_selected_iq_in_place(self):
        with tempfile.TemporaryDirectory() as directory:
            db = Path(directory) / "history.sqlite"
            samples = np.zeros((6400, 2), dtype=np.int16)
            samples[:, 0] = 1000
            result = majority_result([WindowPrediction(0, len(samples), "GSM", .9,
                                                       {"GSM": .9, "Unknown": .1})],
                                     ["GSM", "Unknown"], len(samples), 320_000)
            with closing(RecognitionStore(db)) as store:
                session = store.start_session("receiver", "/models/example.pth", {"task_mode": "manual"},
                                              model_sha256="test-hash")
                for frequency in (1.5e9, 2e9):
                    store.save(session, result, dict(center_hz=frequency, bandwidth_hz=200_000), samples)

            reader = RecognitionStore(db, read_only=True)
            try:
                self.assertEqual(query_history(reader, start=(datetime.now(timezone.utc) +
                                                               timedelta(days=1)).isoformat()), [])
                rows = query_history(reader, low_hz=2_000_090_000, high_hz=2_001_000_000)
                self.assertEqual(len(rows), 1)  # Band overlaps, even though center is lower.
                self.assertNotIn("iq_data", rows[0])
                self.assertEqual(rows[0]["model_sha256"], "test-hash")
                self.assertNotIn("iq_path", rows[0])
            finally:
                reader.close()
            page = RecognitionHistoryPage(db)
            try:
                page.low.setText(1.9e9)
                page.refresh()
                self.assertEqual(page.table.rowCount(), 1)
                self.assertEqual(page.table.item(0, 6).text(), "指定")
                page.table.selectRow(0)
                self.assertIn("example.pth", page.model.text())
                self.assertIn("test-hash", page.model.text())
                page.load_selected()
                self.assertEqual(page.replay.frame_count, 2)
                before = page.replay.plot.getViewBox().viewRange()
                page.replay.next_button.click()
                self.assertEqual(page.replay.plot.getViewBox().viewRange(), before)
            finally:
                page.shutdown()
                page.close()

    def test_navigation_is_next_to_parameter_configuration_and_switches_page(self):
        from receiver.integrate import _StandaloneWindow
        from receiver.controller import RxMode

        window = _StandaloneWindow()
        try:
            actions = window.menuBar().actions()
            self.assertNotIn("读取文件", [action.text() for action in actions])
            self.assertEqual(window.mgr.stack.count(), 1)
            position = next(i for i, action in enumerate(actions) if action.text() == "参数配置")
            with patch.object(RecognitionHistoryPage, "refresh"):
                actions[position+1].trigger()
                self.app.processEvents()
            self.assertEqual(actions[position+1].text(), "数据库回放")
            self.assertIs(window.mgr.stack.currentWidget(), window.mgr.history_page)
            window.mgr.history_page.return_to_monitor.emit()
            self.assertIs(window.mgr.stack.currentWidget(), window.mgr.pages[RxMode.FFM])
        finally:
            window.close()
            window.deleteLater()
