from contextlib import closing
from datetime import datetime, timedelta, timezone
from io import BytesIO
from ipaddress import IPv4Address
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Thread
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.request import Request, urlopen
import json
import wave

import numpy as np
from PyQt6 import QtWidgets

from fpga_closed_loop import Target
from receiver.kudp_protocol import NB
from receiver.rx_config import RxConfig
from recognition_results import WindowPrediction, majority_result
from recognition_store import RecognitionStore
from web_monitor import ThreadingHTTPServer, WebHistory, WebMonitor, trace_points, web_handler, web_password


class WebMonitorTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])

    def test_fixed_password_is_only_a_loopback_default(self):
        local, lan = IPv4Address("127.0.0.1"), IPv4Address("0.0.0.0")
        self.assertEqual(web_password(local), "njupt")
        self.assertEqual(web_password(local, "custom-local"), "custom-local")
        self.assertEqual(web_password(lan, "test-configured-password"), "test-configured-password")
        for invalid in (None, "njupt", "invalid with space"):
            with self.assertRaises(ValueError):
                web_password(lan, invalid)

    def test_fpga_axes_and_auto_freeze_keep_trace_until_round_done(self):
        with TemporaryDirectory() as directory:
            monitor = WebMonitor(directory, RxConfig(), ("127.0.0.1", 1234), ("127.0.0.1", 8080))
            monitor.source = "fpga"
            monitor.recorder = SimpleNamespace(cancelled=Event(), submit=Mock())
            frequencies = np.arange(-210e6, 210e6, 1e6)
            levels = np.arange(len(frequencies), dtype=float)
            frame = SimpleNamespace(kind=NB, narrow_dc_filter=True, message_id=41, frequencies_hz=frequencies,
                                    levels_db=levels+15, confirmation_count=1, confirmed_levels_db=None)
            monitor._fpga_frame(frame)
            self.assertFalse(monitor.state()["frozen"])
            monitor.recorder.submit.assert_not_called()
            frame.confirmed_levels_db = levels
            frame.confirmation_count = 3
            frame.message_id = 43
            monitor._fpga_frame(frame)
            delivered, center, span, _ = monitor.recorder.submit.call_args.args
            self.assertEqual((center, span), (2e9, 320e6))
            self.assertEqual(delivered.spectrum_kind, "fine")
            np.testing.assert_array_equal(delivered.levels_db, levels)
            self.assertTrue(monitor.state()["frozen"])
            self.assertEqual(delivered.first_bin_hz, center - 210e6)
            self.assertEqual(monitor.trace[0][0], center - 160e6)
            current = monitor.state(low=center, high=center+1e6)
            self.assertEqual(current["trace"], [[center, 210.], [center+1e6, 211.]])
            self.assertNotIn("trace", monitor.state(revision=current["revision"]))
            self.assertEqual(current["filters"], {"minimum": None, "maximum": None, "peak": 10})
            monitor.command("apply-filters", {"minimum": ".02", "maximum": "5", "peak": "14"})
            with self.assertRaises(ValueError):
                monitor.command("apply-filters", {"minimum": "6", "maximum": "5", "peak": "18"})
            self.assertEqual(monitor.state()["filters"], {"minimum": .02, "maximum": 5., "peak": 14.})
            monitor._fpga_frame(frame)
            monitor.recorder.submit.assert_called_once()
            self.assertEqual(delivered.narrow_peak_db, 10)
            monitor._round_done()
            self.assertFalse(monitor.state()["frozen"])
            monitor._fpga_frame(frame)
            self.assertEqual(monitor.recorder.submit.call_count, 2)
            new_frame, _, _, selected_filter = monitor.recorder.submit.call_args.args
            self.assertEqual(new_frame.narrow_peak_db, 14)
            self.assertEqual((selected_filter.bandwidth_min_hz, selected_filter.bandwidth_max_hz),
                             (20_000, 5_000_000))

    def test_band_step_validation_and_peak_downsample(self):
        monitor = WebMonitor(".", RxConfig(), ("127.0.0.1", 1234), ("127.0.0.1", 8080))
        monitor.command("configure", {"center": 500, "span": 5, "step": 0.390625})
        self.assertEqual(monitor.state()["stepKHz"], 0.390625)
        with self.assertRaises(ValueError):
            monitor.command("configure", {"center": 500, "span": 320, "step": 12.5})
        self.assertEqual(monitor.state()["spanMHz"], 5)
        x = np.arange(100)
        y = np.zeros(100)
        y[53] = 90
        self.assertIn([53, 90], trace_points(x, y, 25, 75, maximum=8))

    def test_web_bandwidth_filter_prunes_visible_rows_and_keeps_worker_ids(self):
        monitor = WebMonitor('.', RxConfig(), ('127.0.0.1', 1234), ('127.0.0.1', 8080))
        rows = [(1, Target('narrow', 0, -40_000_000, 20_312, 0), '待下发'),
                (2, Target('wide', 0, 0, 36_958_594, 0), '待下发'),
                (3, Target('narrow', 0, 96_000_000, 8_594, 0), '待下发')]
        monitor._targets(rows)
        self.assertEqual(len(monitor.state()['targets']), 3)
        monitor.command('apply-filters', {'minimum': '1', 'peak': '10'})
        self.assertEqual([row['id'] for row in monitor.state()['targets']], [2])
        monitor._targets(rows)
        monitor._row_changed(1, '不应显示')
        monitor._row_changed(2, '宽带结果')
        self.assertEqual([(row['id'], row['status']) for row in monitor.state()['targets']], [(2, '宽带结果')])

    def test_fpga_connect_tunes_initial_band_and_configure_retries_without_relabeling(self):
        rx = RxConfig(receiver_ip='192.0.2.5', tcp_port=5000)
        monitor = WebMonitor('.', rx, ('192.0.2.6', 1234), ('127.0.0.1', 8080))
        stream = Mock(error=None)
        stream.freeze_spectra.side_effect = lambda frozen: setattr(stream, 'spectra_frozen', frozen)
        stream.take_frame.return_value = None

        def poll(now):
            with patch('receiver.controller.time.monotonic', return_value=now):
                monitor.controller._poll_fpga_udp()

        with patch('receiver.kudp_receiver.KudpSpectrumReceiver', return_value=stream), \
             patch('receiver.controller.Thread', side_effect=lambda **kw: SimpleNamespace(start=kw['target'])), \
             patch('receiver.controller.send_control_commands') as tune:
            try:
                tune.return_value = ('2000000000', '320000000')
                monitor.command('connect', {'source': 'fpga'})
                poll(1)
                poll(1.1)
                poll(1.5)
                endpoint, commands = tune.call_args.args
                self.assertEqual(endpoint, (rx.receiver_ip, rx.tcp_port))
                self.assertIn('FREQuency 2000.0 MHz', commands)
                self.assertEqual(commands[-1], 'TRAC ON')
                self.assertEqual(tune.call_args.kwargs['queries'], ('FREQuency?', 'FREQuency:SPAN?'))
                values = {'center': 4000, 'span': 160}
                tune.side_effect = OSError('不可达')
                monitor.command('configure', values)
                poll(2)
                poll(2.1)
                self.assertEqual(monitor.band, (4e9, 160e6))
                offsets = np.array([-50e3, 0., 50e3])
                monitor._fpga_frame(SimpleNamespace(kind=NB, narrow_dc_filter=True, frequencies_hz=offsets,
                                                    levels_db=np.array([5., 15., 5.]), message_id=1))
                view = monitor.state()
                self.assertTrue(view['basebandOnly'])
                self.assertEqual((view['low'], view['high']), (-80e6, 80e6))
                np.testing.assert_array_equal(np.array(view['trace'])[:, 0], offsets)
                tune.side_effect = None
                tune.return_value = ('4000000000', '160000000')
                poll(6)
                poll(6.1)
                poll(6.5)
                self.assertIn('FREQuency 4000.0 MHz', tune.call_args.args[1])
                self.assertEqual(monitor.band, (4e9, 160e6))
                self.assertFalse(monitor.state()['basebandOnly'])
                self.assertIs(monitor.controller._fpga_udp, stream)
            finally:
                monitor.controller.disconnect_receiver()

    def test_history_pagination_filters_and_full_iq_wav(self):
        with TemporaryDirectory() as directory:
            db = Path(directory) / "history.sqlite"
            samples = np.full((6400, 2), [1234, -4321], dtype=np.int16)
            result = majority_result([WindowPrediction(0, len(samples), "GSM", .9, {"GSM": .9, "other": .1})],
                                     ["GSM", "other"], len(samples), 320_000)
            with closing(RecognitionStore(db)) as store:
                session = store.start_session("receiver", "/models/example.pt", {"task_mode": "manual"},
                                              model_sha256="test-hash")
                for i in range(52):
                    store.save(session, result, dict(center_hz=1e9+i*1e6, bandwidth_hz=200_000), samples)
            history = WebHistory(db)
            page = history.query({})
            self.assertEqual(len(page["rows"]), 50)
            self.assertEqual(len(history.query({"before": page["next"]})["rows"]), 2)
            self.assertFalse(history.query({"start": (datetime.now(timezone.utc)+timedelta(days=1)).isoformat()})["rows"])
            row, = history.query({"low": 1000.09, "high": 1000.2})["rows"]
            self.assertEqual(row["model_path"], "example.pt")
            plot = history.get(row["id"], "spectrum", {"frame": "99"})
            self.assertEqual((plot["frame"], plot["count"], plot["sampleRate"]), (1, 2, 320_000))
            self.assertAlmostEqual(plot["center"], 1e9)
            peak = history.get(row["id"], "spectrum", {"view": "peak"})
            self.assertTrue(peak["peakView"])
            self.assertEqual(peak["durationMs"], 20.)
            self.assertAlmostEqual(max(p[1] for p in peak['trace']), max(p[1] for p in plot['trace']))
            name, encoded = history.get(row["id"], "iq.wav", {})
            self.assertIn("fc1000.000000MHz_bw0.200000MHz_fs320000Hz", name)
            with wave.open(BytesIO(encoded)) as reader:
                self.assertEqual((reader.getnchannels(), reader.getframerate(), reader.getsampwidth()), (2, 320_000, 2))
                self.assertEqual(reader.readframes(len(samples)), samples.astype("<i2").tobytes())
            history._record.cache_clear()

    def test_http_auth_static_assets_and_commands(self):
        mock = Mock()
        mock.call.return_value = {"ok": True}
        with ThreadingHTTPServer(("127.0.0.1", 0), web_handler(mock, Mock(), "test-token")) as server:
            thread = Thread(target=server.serve_forever)
            thread.start()
            url = f"http://127.0.0.1:{server.server_port}"
            auth = {"Authorization": "Bearer test-token", "Content-Type": "application/json"}
            try:
                with urlopen(url + "/", timeout=3) as response:
                    self.assertIn(b'<script defer src="/app.js">', response.read())
                with urlopen(url + "/app.js", timeout=3) as response:
                    self.assertIn(b"/api/history", response.read())
                with self.assertRaises(HTTPError) as ctx:
                    urlopen(url + "/api/state", timeout=3)
                self.assertEqual(ctx.exception.code, 401)
                self.assertFalse(mock.call.called)
                request = Request(url+"/api/command", headers=auth, data=b'{"action":"pause","data":{}}')
                with urlopen(request, timeout=3) as response:
                    self.assertEqual(json.load(response), {"ok": True})
                mock.call.assert_called_once_with("pause", {})
                with self.assertRaises(HTTPError) as ctx:
                    urlopen(Request(url+"/api/command", headers=auth, data=b'{"action":"pause","data":[]}'), timeout=3)
                self.assertEqual(ctx.exception.code, 400)
            finally:
                server.shutdown()
                thread.join()
