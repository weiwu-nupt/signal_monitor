import struct
import tempfile
import threading
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from fpga_closed_loop import IQ_BYTES, Target, TargetFilter
from receiver.fpga_recognition import (
    FPGARecognitionWorker, ReceiverSpectrum, classify_live_targets, detect_receiver_spectrum,
    plan_live_batches,
)
from receiver.xdma_capture import XdmaCapture, read_captured_iq


class LiveFPGARecognitionTests(unittest.TestCase):
    def test_classification_and_hardware_channels_across_five_mhz_boundary(self):
        targets = classify_live_targets([
            Target("narrow", 0, 40_000_000, 5_000_001, 0),
            Target("narrow", 0, 20_000_000, 5_000_000, 0),
            Target("wide", 0, -10_000_000, 4_999_999, 0),
            Target("narrow", 0, -5_000_000, 5000, 0),
        ], 110e6)
        rows, batches = plan_live_batches(targets, TargetFilter())
        self.assertEqual([row[1].target_type for row in rows], ["narrow", "narrow", "narrow", "wide"])
        self.assertIn("硬件不支持", rows[1][2])
        self.assertEqual(len(batches), 1)
        payload, lanes = batches[0]
        self.assertEqual([record["c2h_channel"] for _, record in lanes], [126, 0, 8])
        self.assertEqual([record["output_rate_hz"] for _, record in lanes], [12_800_000, 19_999_996, 20_000_000])
        wire_rates = [struct.unpack_from("<I", payload, start + 18)[0] for start in range(0, len(payload), 32)]
        self.assertEqual(wire_rates, [12_800_000, 4_999_999, 5_000_000])

    def test_xdma_reads_complete_first_frame_by_physical_channel(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            first = directory / "ch8_file1.bin"
            first.write_bytes(b"\x00" * (IQ_BYTES - 4))
            (directory / "ch8_file2.bin").write_bytes(b"\x00" * IQ_BYTES)
            capture = XdmaCapture("rec_fifo_128ch", directory, None, False, threading.Event())
            capture.process = SimpleNamespace(poll=lambda: None)
            with self.assertRaisesRegex(TimeoutError, "ch8"):
                capture.wait_for_frames([8], 0)
            with first.open("ab") as stream:
                stream.write(struct.pack("<hh", -123, 456))
            self.assertEqual(capture.wait_for_frames([8], 0), {8: first})
            self.assertEqual(read_captured_iq(first)[-1].tolist(), [-123, 456])
            self.assertEqual(capture.begin_batch(quiet_s=0), {8: 2})
            self.assertFalse(first.exists())
            self.assertEqual(capture.begin_batch(quiet_s=0), {8: 2})

    def test_xdma_reused_channel_skips_a_potential_trailing_frame(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            capture = XdmaCapture("rec_fifo_128ch", directory, 0, False, threading.Event())
            capture.process = SimpleNamespace(poll=lambda: None)
            (directory / "ch8_file4.bin").write_bytes(b"x" * IQ_BYTES)
            (directory / "ch127_file9.bin").write_bytes(b"old")
            after = capture.begin_batch(quiet_s=0)
            self.assertEqual(after, {8: 4, 127: 9})
            (directory / "ch8_file5.bin").write_bytes(b"x" * IQ_BYTES)
            with self.assertRaises(TimeoutError):
                capture.wait_for_frames({8}, 0, after=after, skip_first={8})
            newest = directory / "ch8_file6.bin"
            newest.write_bytes(b"y" * IQ_BYTES)
            self.assertEqual(capture.wait_for_frames({8}, 0, after=after, skip_first={8}), {8: newest})
            (directory / "ch127_file10.bin").write_bytes(b"late")
            with self.assertRaisesRegex(RuntimeError, "跨批混用"):
                capture.wait_for_frames({8}, 0, after=after, skip_first={8})

    def test_xdma_wide_batch_ignores_late_narrow_files_but_requires_both_wide_lanes(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            capture = XdmaCapture("rec_fifo_128ch", directory, 1, False, threading.Event())
            capture.process = SimpleNamespace(poll=lambda: None)
            (directory / "ch0_file4.bin").write_bytes(b"n" * IQ_BYTES)
            after = capture.begin_batch(quiet_s=0)
            (directory / "ch0_file5.bin").write_bytes(b"n" * IQ_BYTES)
            wide_1 = directory / "ch126_file1.bin"
            wide_1.write_bytes(b"a" * IQ_BYTES)
            settings = dict(after=after, retired_channels={0})
            with self.assertRaisesRegex(TimeoutError, "缺少 ch127.*ch0×1"):
                capture.wait_for_frames({126, 127}, 0, **settings)

            (directory / "ch0_file6.bin").write_bytes(b"partial")
            wide_2 = directory / "ch127_file1.bin"
            wide_2.write_bytes(b"b" * IQ_BYTES)
            self.assertEqual(capture.wait_for_frames({126, 127}, 0, **settings),
                             {126: wide_1, 127: wide_2})
            (directory / "ch0_file7.bin").write_bytes(b"n" * IQ_BYTES)
            with self.assertRaisesRegex(RuntimeError, "关断后仍持续写入"):
                capture.wait_for_frames({126, 127}, 0, **settings)

    def test_xdma_counts_each_late_file_once_while_polling(self):
        from unittest.mock import Mock

        capture = XdmaCapture("rec_fifo_128ch", ".", 1, False, threading.Event())
        capture.process = SimpleNamespace(poll=lambda: None)
        capture.cancelled = Mock()
        capture.cancelled.is_set.return_value = False
        capture._files = Mock(return_value={(0, 11): (Path("ch0_file11.bin"), IQ_BYTES, 1)})
        with patch("receiver.xdma_capture.time.monotonic", side_effect=[0.0, 0.1, 0.2, 0.3, 1.0]):
            with self.assertRaisesRegex(TimeoutError, "ch0×1"):
                capture.wait_for_frames({126}, 1, after={0: 10}, retired_channels={0})

    def test_xdma_batch_starts_before_dispatch_and_disables_targets_on_failure(self):
        sequence = []
        with (tempfile.TemporaryDirectory() as scratch,
              patch("receiver.fpga_recognition.XdmaCapture") as factory):
            worker = FPGARecognitionWorker(
                SimpleNamespace(send_target_result=lambda payload, *_a, **_kw: sequence.append(payload)),
                SimpleNamespace(recorder="rec", capture_mode=1, sudo=False, scratch=scratch),
            )
            capture = factory.return_value
            capture.start.side_effect = lambda: sequence.append("ready")
            capture.begin_batch.return_value = {}
            capture.wait_for_frames.side_effect = TimeoutError("缺少 IQ")
            capture.close.side_effect = lambda: sequence.append("stop")
            with ExitStack() as stack:
                self.assertIs(worker._open_capture(stack), capture)
                with self.assertRaisesRegex(TimeoutError, "缺少 IQ"):
                    worker._collect_batch(b"batch", [(1, dict(frame_seconds=1, c2h_channel=8,
                                                              output_rate_hz=4_000_000))], capture)
                capture.wait_for_frames.assert_called_once_with(
                    {8}, 180.0, after={}, skip_first=set(), retired_channels=set())
                capture.close.assert_not_called()
            self.assertEqual(sequence, ["ready", worker._empty_batch, b"batch",
                                        worker._empty_batch, "stop"])

    def test_model_receives_real_output_rate_before_round_done(self):
        with tempfile.TemporaryDirectory() as directory:
            order = []
            next_frame = ReceiverSpectrum(13, np.zeros(33), 1.84e9, 10e6, spectrum_kind="fine")
            completed_rounds, processed_lanes = [], []
            worker = FPGARecognitionWorker(
                SimpleNamespace(board=("board", 1234), send_target_result=lambda *_a, **_kw: 17),
                SimpleNamespace(recorder="rec", scratch=directory, sudo=False,
                                capture_mode=0, checkpoint="fake.pt"), spectrum_source="fpga_udp",
            )
            def collect(channels, timeout, *, after, skip_first, retired_channels):
                order.append("collect")
                result = {}
                expected_skip = set(channels) & processed_lanes[-1] if processed_lanes else set()
                self.assertEqual(skip_first, expected_skip)
                expected_retired = processed_lanes[-1] - set(channels) if processed_lanes else set()
                self.assertEqual(retired_channels, expected_retired)
                processed_lanes.append(set(channels))
                for channel in channels:
                    path = Path(factory.call_args.args[1]) / f"ch{channel}_file1.bin"
                    path.write_bytes(b"\x00" * IQ_BYTES)
                    result[channel] = path
                return result

            def infer(iq, rate, **kwargs):
                self.assertEqual(tuple(iq.shape), (IQ_BYTES // 4, 2))
                order.append(("infer", rate))
                return SimpleNamespace(class_name="测试", confidence=.9)

            def done():
                order.append("done")
                completed_rounds.append(1)
                if len(completed_rounds) == 1:
                    worker.submit(next_frame, 2e9, 320e6, TargetFilter())
                else:
                    worker.cancelled.set()

            errors, rows = [], []
            worker.round_done.connect(done)
            worker.stopped.connect(errors.append)
            worker.targets.connect(rows.extend)
            worker.submit(ReceiverSpectrum(12, np.zeros(33), 1.84e9, 10e6, spectrum_kind="coarse"),
                          2e9, 320e6, TargetFilter())
            detections = [Target("wide", 0, -100_000_000, 62_500_001, 0),
                          Target("wide", 0, -40_000_000, 62_500_000, 0),
                          Target("narrow", 0, 20_000_000, 5_000_000, 0),
                          Target("narrow", 0, 40_000_000, 5_000_001, 0),
                          Target("narrow", 0, 79_000_000, 100_000, 0)]
            with (
                patch("receiver.fpga_recognition.validate_capture_environment"),
                patch("receiver.fpga_recognition.EnergyDetector") as detector,
                patch("receiver.fpga_recognition.RecognitionStore") as store,
                patch("recognition_store.model_digest", return_value="abc123"),
                patch("gpu_iq_recognizer.SigRecGpuRecognizer.from_checkpoint",
                      return_value=SimpleNamespace(device="cpu", class_names=["测试"], infer_packet_iq=infer)),
                patch("receiver.fpga_recognition.XdmaCapture") as factory,
            ):
                detector.return_value.detect.return_value = detections
                store.return_value.save.return_value = 1
                capture = factory.return_value
                capture.begin_batch.return_value = {}
                capture.wait_for_frames.side_effect = collect
                worker._run()
                factory.assert_called_once()
                capture.start.assert_called_once()
                capture.close.assert_called_once()
                detector.assert_called_once_with(smoothing=0, track_fft_noise_floor=True)
                self.assertEqual(capture.wait_for_frames.call_count, 6)
                self.assertTrue(all(call.args[1] == 180.0 for call in capture.wait_for_frames.call_args_list))
                self.assertEqual([target.bandwidth_hz for _, target, _ in rows],
                                 [62_500_000, 5_000_000, 5_000_001, 100_000] * 2)
                detected_power, detected_center, detected_span, kind, points = (
                    detector.return_value.detect.call_args.args)
                np.testing.assert_equal(detected_power, np.ones(33))
                self.assertEqual((detected_center, detected_span, kind, points), (5e6, 330e6, "narrow", 33))
                self.assertEqual(detector.return_value.detect.call_args.kwargs,
                                 {"narrow_peak_gate": (5_000_000, 10.0), "receiver_profile": True})
                self.assertEqual(errors, [""])
                self.assertEqual(order, ["collect", ("infer", 400_000), "collect",
                                         ("infer", 12_800_000), ("infer", 20_000_000),
                                         "collect", ("infer", 204_800_000), "done"] * 2)
                saved = [call.args[2] for call in store.return_value.save.call_args_list]
                self.assertEqual(store.return_value.start_session.call_args.args[2]["spectrum_source"], "fpga_udp")
                self.assertEqual([m["spectrum_kind"] for m in saved], ["coarse"] * 4 + ["fine"] * 4)
                self.assertEqual([(m["channel_slot"], m["center_hz"], m["board_commit_count"]) for m in saved],
                                 [(0, 2.079e9, 17), (126, 2.04e9, 17), (0, 2.02e9, 17),
                                  (126, 1.96e9, 17)] * 2)

    def test_recorder_starts_in_one_file_per_frame_mode(self):
        from io import BytesIO

        with tempfile.TemporaryDirectory() as directory:
            capture = XdmaCapture("rec_fifo_128ch", directory, 0, False, threading.Event())
            process = SimpleNamespace(
                stdin=BytesIO(), stdout=BytesIO("连续采集已启动。\n".encode()), poll=lambda: None)
            with (patch("receiver.xdma_capture.validate_capture_environment"),
                  patch("receiver.xdma_capture.subprocess.Popen", return_value=process)):
                capture.start()
            self.assertEqual(process.stdin.getvalue(), f"0\n{directory}\n0\n".encode())

    def test_manual_submission_repeats_same_tasks_without_waiting_for_spectrum(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frame.bin"
            path.write_bytes(bytes(IQ_BYTES))
            worker = FPGARecognitionWorker(
                SimpleNamespace(board=("board", 1234)),
                SimpleNamespace(recorder="rec", scratch=directory, sudo=False,
                                checkpoint="selected.pth", manual_rf_targets=((2_020_000_000, 5_000_000),)))
            events, errors, seen, rounds = [], [], [], []
            worker.model_ready.connect(lambda model, digest: events.append((model, digest)))
            worker.targets.connect(seen.extend)
            worker.stopped.connect(errors.append)
            def stop_after_two():
                rounds.append(1)
                if len(rounds) == 2:
                    worker.cancelled.set()
            worker.round_done.connect(stop_after_two)
            # The saved target should run even though the automatic filter would exclude it.
            worker.submit(None, 2e9, 320e6, TargetFilter(10e6, 40e6))
            with (
                patch("receiver.fpga_recognition.validate_capture_environment"),
                patch("receiver.fpga_recognition.EnergyDetector") as detector,
                patch("receiver.fpga_recognition.RecognitionStore") as store,
                patch("recognition_store.model_digest", return_value="sha-test"),
                patch("gpu_iq_recognizer.SigRecGpuRecognizer.from_checkpoint",
                      return_value=SimpleNamespace(device="cpu", class_names=["测试"],
                                                   infer_packet_iq=lambda *a, **kw:
                                                   SimpleNamespace(class_name="测试", confidence=.9))),
                patch.object(worker, "_open_capture"),
                patch.object(worker, "_collect_batch", return_value=({0: path}, 7)) as collect,
            ):
                worker._run()
                detector.return_value.detect.assert_not_called()
                self.assertEqual(len(rounds), 2)
                self.assertEqual(collect.call_count, 2)
                self.assertEqual(collect.call_args_list[0].args[0], collect.call_args_list[1].args[0])
                self.assertEqual(events, [("selected.pth", "sha-test")])
                self.assertEqual(errors, [""])
                self.assertEqual(len(seen), 1)
                self.assertEqual(seen[0][1].center_hz, 20_000_000)
                self.assertEqual(store.return_value.start_session.call_args.args[2]["task_mode"], "manual")
                metadata = store.return_value.save.call_args.args[2]
                self.assertIsNone(metadata["spectrum_snapshot_id"])
                self.assertEqual([call.args[2]["frame"] for call in store.return_value.save.call_args_list], [1, 2])
                self.assertEqual((metadata["center_hz"], metadata["bandwidth_hz"], metadata["task_mode"]),
                                 (2_020_000_000, 5_000_000, "manual"))

    def test_receiver_detector_keeps_absolute_bins_on_smaller_spans(self):
        from fpga_closed_loop import EnergyDetector

        levels = np.zeros(1601)
        levels[918:923] = 30
        frame = ReceiverSpectrum(1, levels, 1_990_000_000, 12_500)
        detector = EnergyDetector(smoothing=0)
        targets = detect_receiver_spectrum(detector, frame, 2e9)
        self.assertEqual(len(targets), 1)
        self.assertEqual(targets[0].center_hz, 1_500_000)
        self.assertEqual(targets[0].bandwidth_hz, 62_500)

    def test_raw_fft_noise_is_not_a_full_span_wide_signal(self):
        from fpga_closed_loop import EnergyDetector

        # An unaveraged FFT has exponentially distributed noise power. Its
        # deepest nulls must not turn a flat noise envelope into a 320 MHz band.
        power = np.random.default_rng(19402).exponential(150.0, 409600)
        power[286700:286760] = 15000.0
        frame = ReceiverSpectrum(1, 10 * np.log10(power), 3.84e9, 781.25)
        detector = EnergyDetector(smoothing=0, track_fft_noise_floor=True)
        targets = classify_live_targets(detect_receiver_spectrum(detector, frame, 4e9), 320e6)
        self.assertFalse(any(t.target_type == "wide" for t in targets))
        self.assertTrue(any(abs(t.center_hz - 64e6) < 100_000 for t in targets))

    def test_noisy_wide_signals_keep_measured_bandwidth_above_hardware_limit(self):
        from fpga_closed_loop import EnergyDetector

        power = np.random.default_rng(19402).exponential(150.0, 409600)
        # Retain weak real plateaus, including one exceeding the board's
        # 62.5 MHz limit: detection must measure rather than clip its width.
        power[40000:50000] *= 5
        power[140000:240000] *= 5
        frame = ReceiverSpectrum(1, 10 * np.log10(power), 3.84e9, 781.25)
        detector = EnergyDetector(smoothing=0, track_fft_noise_floor=True)
        targets = classify_live_targets(detect_receiver_spectrum(detector, frame, 4e9), 320e6)
        wide = [t for t in targets if t.target_type == "wide"]
        self.assertEqual(len(wide), 2)
        for target, bins in zip(wide, (10000, 100000)):
            self.assertAlmostEqual(target.bandwidth_hz, bins * 781.25, delta=200_000)

    def test_fpga_fft_background_tilt_does_not_join_distinct_wide_signals(self):
        from fpga_closed_loop import EnergyDetector

        freq_mhz = np.arange(409600) * 781.25 / 1e6
        floor_db = np.interp(freq_mhz, [0, 76, 150, 320], [23, 23, 29, 29])
        power = np.random.default_rng(27113).exponential(10 ** (floor_db / 10))
        bands = [(1, 19.2), (21.2, 39.2), (46, 64.2), (172, 182), (270, 289), (291, 309)]
        for low, high in bands:
            power[(freq_mhz >= low) & (freq_mhz < high)] *= 250
        frame = ReceiverSpectrum(1, 10 * np.log10(power), 1.84e9, 781.25)
        detector = EnergyDetector(smoothing=0, track_fft_noise_floor=True)
        targets = classify_live_targets(detect_receiver_spectrum(detector, frame, 2e9), 320e6)
        wide = [target for target in targets if target.target_type == "wide"]
        self.assertEqual(len(wide), len(bands))
        for target, (low, high) in zip(wide, bands):
            self.assertAlmostEqual(target.center_hz, ((low + high) / 2 - 160) * 1e6, delta=200_000)
            self.assertAlmostEqual(target.bandwidth_hz, (high - low) * 1e6, delta=200_000)

    def test_narrow_threshold_filters_only_weak_narrow_peaks(self):
        from fpga_closed_loop import EnergyDetector

        levels = np.zeros(3201)
        levels[98:103] = 6
        levels[298:303] = 18
        levels[1000:1500] = 6
        detector = EnergyDetector(smoothing=0)
        def detect(threshold):
            frame = ReceiverSpectrum(1, levels, 1.98e9, 12_500, threshold)
            return classify_live_targets(detect_receiver_spectrum(detector, frame, 2e9), 40e6)

        low = detect(4.0)
        high = detect(8.0)
        self.assertEqual([(target.center_hz, target.target_type) for target in low],
                         [(-18_750_000, "narrow"), (-16_250_000, "narrow"), (-4_381_250, "wide")])
        self.assertEqual([(t.center_hz, t.bandwidth_hz, t.target_type) for t in high],
                         [(t.center_hz, t.bandwidth_hz, t.target_type) for t in low[1:]])

    def test_receiver_groups_raised_multipeak_envelopes_but_keeps_noise_gaps(self):
        from fpga_closed_loop import EnergyDetector

        def detect(levels):
            frame = ReceiverSpectrum(1, levels, 1.98e9, 12_500)
            return classify_live_targets(
                detect_receiver_spectrum(EnergyDetector(smoothing=0), frame, 2e9), 40e6)

        groups = ((400, 407, 414, 421), (675, 684))
        peaks_only = np.zeros(3201)
        raised = peaks_only.copy()
        for group in groups:
            raised[group[0]:group[-1]+3] = 9
            for index in group:
                peaks_only[index:index+3] = raised[index:index+3] = 44
        self.assertEqual(len(detect(peaks_only)), 6)
        targets = detect(raised)
        self.assertEqual([(t.center_hz, t.bandwidth_hz) for t in targets],
                         [(-14_856_250, 300_000), (-11_493_750, 150_000)])
        self.assertTrue(all(t.target_type == "narrow" for t in targets))

        # A few high valley bins are not enough evidence to bridge a quiet gap.
        sparse_valley = peaks_only.copy()
        sparse_valley[678:680] = 9
        self.assertEqual(len(detect(sparse_valley)), 6)

    def test_receiver_uses_neighbouring_background_to_reject_weak_local_peaks(self):
        from fpga_closed_loop import EnergyDetector

        levels = np.zeros(3201)
        levels[650:730] = np.tile([0., 0., 9., 9., 9.], 16)
        levels[682:685] = 13.0  # +13 dB globally, but only +4 dB above nearby noise.
        levels[704:707] = 25.0  # Genuine peak survives the local gate.
        levels[1800:2440] = 7.0  # A weak 8 MHz platform is not subject to the narrow gate.
        frame = ReceiverSpectrum(1, levels, 1.98e9, 12_500)
        targets = classify_live_targets(
            detect_receiver_spectrum(EnergyDetector(smoothing=0), frame, 2e9), 40e6)
        self.assertEqual([(t.center_hz, t.bandwidth_hz, t.target_type) for t in targets],
                         [(-11_181_250, 100_000, "narrow"), (6_493_750, 8_000_000, "wide")])

    def test_center_guard_suppresses_only_contained_narrow_targets(self):
        from fpga_closed_loop import EnergyDetector

        levels = np.zeros(3201)
        levels[1599:1602] = 40.0  # A strong DC spur survives the ordinary dB gate.
        levels[1623:1628] = 18.0  # A real narrow signal a few hundred kHz away.
        detector = EnergyDetector(smoothing=0)
        def detect(guard):
            frame = ReceiverSpectrum(1, levels, 1.98e9, 12_500, center_ignore_hz=guard)
            return classify_live_targets(detect_receiver_spectrum(detector, frame, 2e9), 40e6)

        self.assertEqual([t.center_hz for t in detect(0)], [0, 312_500])
        self.assertEqual([t.center_hz for t in detect(100_000)], [312_500])
        self.assertEqual([t.center_hz for t in detect(320_000)], [312_500])  # overlaps the guard edge
        levels.fill(0)
        levels[1300:1901] = 20
        without_guard = detect(0)
        self.assertEqual([t.target_type for t in without_guard], ["wide"])
        self.assertEqual(detect(100_000), without_guard)

    def test_sudo_password_failure_explains_terminal_authentication(self):
        capture = XdmaCapture("rec_fifo_128ch", ".", None, True, threading.Event())
        capture.process = SimpleNamespace(poll=lambda: 1)
        for line in ("sudo: 需要密码", "sudo: a password is required"):
            with self.subTest(line=line):
                capture.log.clear()
                capture.log.append(line)
                with self.assertRaisesRegex(RuntimeError, "sudo -v"):
                    capture._check()
        capture.log.clear()
        capture.log.append("卡设备不存在")
        with self.assertRaisesRegex(RuntimeError, "卡设备不存在"):
            capture._check()

    def test_xdma_finds_libraries_next_to_root_or_above_sdk_bin(self):
        from receiver.xdma_capture import recorder_runtime_dir

        app = Path("workspace") / "signal-monitor-linux"
        kit = Path("workspace") / "vendor-demo"
        self.assertEqual(recorder_runtime_dir(app / "rec_fifo_128ch"), app)
        self.assertEqual(recorder_runtime_dir(kit / "bin" / "rec_fifo_128ch"), kit)

    def test_xdma_exit_reports_startup_failure_instead_of_trailing_statistics(self):
        from io import BytesIO

        capture = XdmaCapture("rec_fifo_128ch", ".", 0, False, threading.Event())
        capture.process = SimpleNamespace(poll=lambda: 1, stdout=BytesIO(
            ("打开板卡失败，返回值:-1\n" + "阶段耗时：写盘调用 0 次\n" * 12).encode()))
        capture._read_log()
        self.assertNotIn("打开板卡", capture._log_tail())
        with self.assertRaisesRegex(RuntimeError, "打开板卡失败"):
            capture._check()
