import struct
import tempfile
import threading
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from fpga_closed_loop import EnergyDetector, IQ_BYTES, Target, TargetFilter
from receiver.fpga_recognition import (
    FPGARecognitionWorker, ReceiverSpectrum, classify_live_targets, detect_receiver_spectrum,
    plan_live_batches,
)
from receiver.xdma_capture import XdmaCapture, read_captured_iq
from receiver.kudp_protocol import NB
from receiver.kudp_receiver import FineSpectrumConfirmation, KudpSpectrum
from storage_layout import DataVolume


def _test_volume(directory):
    root = Path(directory).resolve()
    return DataVolume(root, root.stat().st_dev)


class LiveFPGARecognitionTests(unittest.TestCase):
    def test_screenshot_targets_fit_in_one_batch_despite_rate_difference(self):
        from receiver.ku115_targets import make_target, predict_ddc_batch_plan

        specs = [(-137_625_000, 63_281), (-137_285_938, 71_094), (-135_795_703, 79_688), (45_965_234, 814_062)]
        targets = [Target("narrow", i, center, bw, 0) for i, (center, bw) in enumerate(specs)]
        plan = predict_ddc_batch_plan([make_target("narrow", i, center, bw, bw)
                                       for i, (center, bw) in enumerate(specs)])
        self.assertEqual(len(plan["accepted"]), 4)
        _, batches = plan_live_batches(targets, TargetFilter())
        self.assertEqual([[i for i, _ in lanes] for _, lanes in batches], [[1, 2, 3, 4]])
        self.assertEqual([[entry["output_rate_hz"] for _, entry in lanes] for _, lanes in batches],
                         [[253_124, 284_376, 318_752, 3_256_248]])

    def test_planner_fills_126_narrow_and_two_wide_before_spilling(self):
        targets = [Target("narrow", i, (i-63)*1_000_000, 680_000, 0) for i in range(127)]
        targets.extend(Target("wide", i, 70_000_000+i*20_000_000, 6_000_000, 0) for i in range(3))
        rows, batches = plan_live_batches(targets, TargetFilter())
        self.assertTrue(all(state == "待下发" for _, _, state in rows))
        self.assertEqual([len(lanes) for _, lanes in batches], [128, 2])
        self.assertEqual({entry["c2h_channel"] for _, entry in batches[0][1]}, set(range(128)))
        self.assertEqual([entry["c2h_channel"] for _, entry in batches[0][1] if entry["target_type"] == "wide"],
                         [126, 127])

    def test_planner_separates_extreme_write_pressure(self):
        targets = [Target("narrow", 0, -20_000_000, 6_250, 0),
                   Target("narrow", 1, 20_000_000, 814_062, 0)]
        _, batches = plan_live_batches(targets, TargetFilter())
        self.assertEqual([[i for i, _ in lanes] for _, lanes in batches], [[1], [2]])

    def test_stitched_rippled_band_keeps_full_edges_or_no_fragment(self):
        # Model a weak, uneven wideband region with a strong ~0.82 MHz patch
        # inside it. A median-only envelope can miss the rest of the signal.
        axis = np.arange(524288)*781.25 - 204.8e6
        band = (axis >= 33.5e6) & (axis < 50e6)
        patch = (axis >= 45.55e6) & (axis < 46.37e6)
        noise = np.median(np.random.default_rng(42).exponential(1., (3, len(axis))), axis=0)
        levels = 20 + 10*np.log10(noise) + .5*axis/100e6
        levels[band] += 1.2 + .3*np.cos(2*np.pi*(axis[band]-33.5e6)/4e6)
        levels[band & (np.arange(axis.size)%10 < 3)] += 8
        levels[patch] += 4.8

        def find(threshold):
            frame = ReceiverSpectrum(1, levels, 2e9+axis[0], 781.25, threshold, "fine")
            detector = EnergyDetector(smoothing=0, track_fft_noise_floor=True)
            targets = classify_live_targets(detect_receiver_spectrum(detector, frame, 2e9), 320e6)
            return [target for target in targets if 31e6 < target.center_hz < 52e6]

        target, = find(5.)
        self.assertEqual(target.target_type, "wide")
        self.assertAlmostEqual(target.center_hz, 41.75e6, delta=100_000)
        self.assertAlmostEqual(target.bandwidth_hz, 16.5e6, delta=200_000)
        self.assertEqual(find(10.), [])

    def test_stitched_multi_peak_envelope_is_gated_once_as_one_signal(self):
        # The signal has two peaks and a shallow dip, as in the field report.
        axis = np.arange(524288)*781.25 - 204.8e6
        first = (axis >= 33e6) & (axis < 40e6)
        second = (axis >= 40.2e6) & (axis < 49e6)
        valley = (axis >= 40e6) & (axis < 40.2e6)
        inner_peaks = ((np.abs(axis-35e6) < 15_000) | (np.abs(axis-45e6) < 14_000))

        def detect(height, valley_height, with_inner_peaks=False):
            # Absolute FFT levels exceed 10 dB everywhere; the gate uses the
            # rise over background of the measured signal, not the y value.
            levels = np.full(len(axis), 20.)
            levels[first | second] += height
            levels[valley] += valley_height
            if with_inner_peaks:
                levels[inner_peaks] += 22.
            frame = ReceiverSpectrum(1, levels, 2e9+axis[0], 781.25, 10., "fine")
            detector = EnergyDetector(smoothing=0, track_fft_noise_floor=True)
            targets = classify_live_targets(detect_receiver_spectrum(detector, frame, 2e9), 320e6)
            return targets, plan_live_batches(targets, TargetFilter())[1]

        self.assertEqual(detect(6., 2.1, True), ([], []))
        self.assertFalse(detect(9.9, 2.1)[0])
        targets, batches = detect(10., 2.1, True)
        target, = targets
        self.assertEqual(target.target_type, "wide")
        self.assertAlmostEqual(target.center_hz, 41e6, delta=2000)
        self.assertAlmostEqual(target.bandwidth_hz, 16e6, delta=2000)
        self.assertEqual(sum(len(lanes) for _, lanes in batches), 1)
        self.assertEqual(len(detect(12., 0.)[0]), 2)

    def test_centered_stepped_band_keeps_measured_width_with_fixed_capture(self):
        step = 781.25
        axis = np.arange(524288)*step - 204.8e6
        distance = abs(axis)
        baseline = 17 + np.random.default_rng(32).normal(0, .4, len(axis))
        baseline[abs(axis+94e6) < 18_000] += 24
        detector = EnergyDetector(smoothing=0, track_fft_noise_floor=True)
        for wide_skirts in (True, False):
            with self.subTest(wide_skirts=wide_skirts):
                if wide_skirts:
                    levels = baseline + np.interp(distance, [0, 18e6, 18.1e6, 26e6, 29e6, 35e6],
                                                  [25, 25, 14, 14, 9, 0])
                else:
                    levels = baseline + 25 * (distance < 18.5e6)
                levels[distance < 100_000] -= 10
                levels[distance < 900] += 25
                frame = ReceiverSpectrum(4, levels, 4e9+axis[0], step, 10., "fine")
                targets = classify_live_targets(detect_receiver_spectrum(detector, frame, 4e9), 320e6)
                self.assertTrue(any(t.bandwidth_hz < 1e6 for t in targets))
                rows, batches = plan_live_batches(targets, TargetFilter(1e6), automatic=True)
                (identifier, target, state), = rows
                self.assertEqual((identifier, target.target_type), (1, "wide"))
                self.assertAlmostEqual(target.center_hz, 0, delta=300_000)
                if wide_skirts:
                    self.assertAlmostEqual(target.bandwidth_hz, 67e6, delta=1e6)
                    self.assertIn("未覆盖全带宽", state)
                else:
                    self.assertAlmostEqual(target.bandwidth_hz, 37e6, delta=100_000)
                    self.assertNotIn("未覆盖全带宽", state)
                self.assertIn("采集 62.5 MHz", state)
                (payload, lanes), = batches
                (lane_id, lane), = lanes
                self.assertEqual((lane_id, lane["bandwidth_hz"]), (identifier, 62_500_000))
                self.assertEqual(struct.unpack_from("<iII", payload, 10),
                                 (target.center_hz, 62_500_000, 204_800_000))

    def test_fixed_wide_capture_uses_strict_threshold_and_measured_filter(self):
        widths = (6_249_999, 6_250_000, 6_250_001, 37_000_000, 67_000_000)
        targets = classify_live_targets([Target("wide", 0, i*20_000_000, width, 0)
                                         for i, width in enumerate(widths)], 320e6)
        selected = TargetFilter(6e6, 40e6)
        rows, batches = plan_live_batches(targets, selected, automatic=True)
        self.assertEqual(tuple(target.bandwidth_hz for _, target, _ in rows), widths[:-1])
        self.assertEqual(sorted((i, lane["bandwidth_hz"]) for _, lanes in batches for i, lane in lanes),
                         [(1, widths[0]), (2, widths[1]), (3, 62_500_000), (4, 62_500_000)])
        rows, batches = plan_live_batches([targets[3]], TargetFilter())
        self.assertEqual(rows[0][2], "待下发")
        self.assertEqual(struct.unpack_from("<iI", batches[0][0], 10), (60_000_000, 37_000_000))

    def test_live_bandwidth_filter_hides_and_does_not_batch_outside_bounds(self):
        widths = (999_999, 1_000_000, 5_000_000, 5_000_001)
        targets = classify_live_targets([Target("narrow", 0, i*20_000_000, width, 0)
                                         for i, width in enumerate(widths)], 320e6)
        rows, batches = plan_live_batches(targets, TargetFilter(1e6, 5e6))
        expected = [(1, widths[1]), (2, widths[2])]
        self.assertEqual([(identifier, target.bandwidth_hz) for identifier, target, _ in rows], expected)
        self.assertEqual(sorted((identifier, lane["bandwidth_hz"])
                                for _, lanes in batches for identifier, lane in lanes), expected)

    def test_stitched_detection_rejects_repeating_hardware_shape_and_keeps_seam_signals(self):
        step = 781.25
        axis = np.arange(524288)*step-204.8e6
        phase = (np.arange(axis.size)+4096) % 8192
        # Reproducible rise at each crossover and a stable per-channel spur.
        levels = 19. + np.interp(phase, [0, 60, 160, 8000, 8140, 8191], [5, 5, 0, 0, 5, 5])
        levels[(phase >= 1350) & (phase < 1372)] += 22
        levels += np.random.default_rng(73).normal(0, .18, size=len(axis))
        seam = 9.6e6
        wide_low, wide_high = 155.6e6, 163.6e6  # center inside the 320 MHz view
        levels[np.abs(axis-seam) < 12_500] += 19
        levels[(axis >= wide_low) & (axis < wide_high)] += 16
        rf = 2e9
        frame = ReceiverSpectrum(4, levels, rf+axis[0], step, spectrum_kind="fine")
        targets = classify_live_targets(detect_receiver_spectrum(
            EnergyDetector(smoothing=0, track_fft_noise_floor=True), frame, rf), 320e6)
        narrow = [t for t in targets if t.target_type == "narrow"]
        wide = [t for t in targets if t.target_type == "wide"]
        tone, = narrow
        band, = wide
        self.assertAlmostEqual(tone.center_hz, seam, delta=step)
        self.assertGreater(tone.bandwidth_hz, 20_000)
        self.assertAlmostEqual(band.center_hz, (wide_low+wide_high)/2, delta=step)
        self.assertAlmostEqual(band.bandwidth_hz, wide_high-wide_low, delta=2*step)

    def test_fine_three_frame_confirmation_reduces_false_ddc_tasks(self):
        # Same 320 MHz view and 781.25 Hz bins as the field report.
        axis = np.arange(409600)*781.25 + 3.84e9
        noise = np.random.default_rng(19402).exponential(100., (3, len(axis)))
        weak = 41_018
        strong = 145_819
        transient = 260_121
        wide = slice(325_000, 340_000)

        def find(levels):
            frame = ReceiverSpectrum(3, levels, axis[0], 781.25, spectrum_kind="fine")
            detector = EnergyDetector(smoothing=0, track_fft_noise_floor=True)
            return classify_live_targets(detect_receiver_spectrum(detector, frame, 4e9), 320e6)

        def confirm(power):
            monitor = FineSpectrumConfirmation()
            for i, levels in enumerate(10*np.log10(power), 1):
                frame = monitor.add(1, KudpSpectrum(NB, i, axis, levels, ()))
            return frame.confirmed_levels_db

        self.assertGreater(len(find(10*np.log10(noise[-1]))), 100)
        self.assertEqual(find(confirm(noise)), [])
        signals = noise.copy()
        signals[:, weak:weak+16] = 300.  # only ~6 dB above the local median
        signals[:2, strong:strong+20] = 2500.  # persistent in two of three frames
        signals[-1, transient:transient+20] = 100_000.
        signals[:, wide] *= 7
        self.assertTrue(any(abs(t.center_hz-(axis[transient]-4e9)) < 30_000
                            for t in find(10*np.log10(signals[-1]))))
        targets = find(confirm(signals))
        lanes = [(kind, target.center_hz) for _, target, kind in plan_live_batches(targets, TargetFilter())[0]]
        self.assertFalse(any(abs(t.center_hz-(axis[transient]-4e9)) < 30_000 or
                             abs(t.center_hz-(axis[weak]-4e9)) < 30_000 for t in targets))
        self.assertTrue(any(state == "待下发" and abs(center-(axis[strong]-4e9)) < 30_000
                            for state, center in lanes))
        self.assertTrue(any(t.target_type == "wide" for t in targets))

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
                SimpleNamespace(recorder="rec", capture_mode=1, sudo=False, data_root=scratch),
            )
            capture = factory.return_value
            capture.start.side_effect = lambda: sequence.append("ready")
            capture.begin_batch.return_value = {}
            capture.wait_for_frames.side_effect = TimeoutError("缺少 IQ")
            capture.close.side_effect = lambda: sequence.append("stop")
            with ExitStack() as stack:
                volume = _test_volume(scratch)
                self.assertIs(worker._open_capture(stack, volume), capture)
                self.assertEqual(Path(factory.call_args.args[1]).parent, volume.root / "xdma")
                with self.assertRaisesRegex(TimeoutError, "缺少 IQ"):
                    worker._collect_batch(b"batch", [(1, dict(frame_seconds=1, c2h_channel=8,
                                                              output_rate_hz=4_000_000))], capture)
                capture.wait_for_frames.assert_called_once_with(
                    {8}, 1200.0, after={}, skip_first=set(), retired_channels=set())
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
                SimpleNamespace(recorder="rec", data_root=directory, sudo=False,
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
                    worker.submit(next_frame, 2e9, 320e6, TargetFilter(50_000))
                else:
                    worker.cancelled.set()

            errors, rows = [], []
            worker.round_done.connect(done)
            worker.stopped.connect(errors.append)
            worker.targets.connect(rows.extend)
            worker.submit(ReceiverSpectrum(12, np.zeros(33), 1.84e9, 10e6, spectrum_kind="coarse"),
                          2e9, 320e6, TargetFilter(50_000))
            detections = [Target("wide", 0, -100_000_000, 62_500_001, 0),
                          Target("wide", 0, -40_000_000, 62_500_000, 0),
                          Target("narrow", 0, 20_000_000, 5_000_000, 0),
                          Target("narrow", 0, 40_000_000, 5_000_001, 0),
                          Target("narrow", 0, 79_000_000, 100_000, 0),
                          Target("narrow", 0, 85_000_000, 37_000, 0)]
            with (
                patch("receiver.fpga_recognition.DataVolume.open", return_value=_test_volume(directory)),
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
                self.assertEqual(capture.wait_for_frames.call_count, 4)
                self.assertTrue(all(call.args[1] == 1200.0 for call in capture.wait_for_frames.call_args_list))
                self.assertEqual([target.bandwidth_hz for _, target, _ in rows],
                                 [62_500_001, 62_500_000, 5_000_000, 5_000_001, 100_000] * 2)
                self.assertTrue(all("未覆盖全带宽" in rows[i][2] for i in (0, 5)))
                detected_power, detected_center, detected_span, kind, points = (
                    detector.return_value.detect.call_args.args)
                np.testing.assert_equal(detected_power, np.ones(33))
                self.assertEqual((detected_center, detected_span, kind, points), (5e6, 330e6, "narrow", 33))
                self.assertEqual(detector.return_value.detect.call_args.kwargs,
                                 {"narrow_peak_gate": (5_000_000, 10.0), "receiver_profile": True})
                self.assertEqual(errors, [""])
                self.assertEqual(order, ["collect", ("infer", 400_000), ("infer", 12_800_000),
                                         "collect", ("infer", 20_000_000), ("infer", 204_800_000),
                                         ("infer", 204_800_000), "done"] * 2)
                saved = [call.args[2] for call in store.return_value.save.call_args_list]
                self.assertEqual(store.return_value.start_session.call_args.args[2]["spectrum_source"], "fpga_udp")
                self.assertEqual([m["spectrum_kind"] for m in saved], ["coarse"] * 5 + ["fine"] * 5)
                self.assertEqual([(m["channel_slot"], m["center_hz"], m["board_commit_count"]) for m in saved],
                                 [(0, 2.079e9, 17), (126, 2.04e9, 17), (0, 2.02e9, 17),
                                  (126, 1.9e9, 17), (127, 1.96e9, 17)] * 2)
                self.assertEqual([(m["bandwidth_hz"], m["capture_bandwidth_hz"]) for m in saved if m["center_hz"] == 1.9e9],
                                 [(62_500_001, 62_500_000)] * 2)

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
                SimpleNamespace(recorder="rec", data_root=directory, sudo=False,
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
                patch("receiver.fpga_recognition.DataVolume.open", return_value=_test_volume(directory)),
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

    def test_rf_center_is_not_excluded_from_detection(self):
        from fpga_closed_loop import EnergyDetector

        levels = np.zeros(3201)
        levels[1599:1602] = 40.0
        levels[1623:1628] = 18.0
        detector = EnergyDetector(smoothing=0)
        def detect():
            frame = ReceiverSpectrum(1, levels, 1.98e9, 12_500)
            return classify_live_targets(detect_receiver_spectrum(detector, frame, 2e9), 40e6)

        self.assertEqual([t.center_hz for t in detect()], [0, 312_500])
        levels.fill(0)
        levels[1300:1901] = 20
        self.assertEqual([t.target_type for t in detect()], ["wide"])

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
