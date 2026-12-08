"""Exercise the live protocol with synthetic UDP packets and FPGA headers."""
import socket
import struct
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from fpga_closed_loop import EnergyDetector, NarrowSpectrumAssembler, parse_narrow_packet
from receiver.kudp_protocol import (ACK, ACK_APPLIED, ACK_BODY, ACK_BUSY, NB, NB_CHANNEL_BYTES,
                                    RESULT, SUBSCRIBE, WB, WB_BYTES,
                                    SpectrumReassembler, SpectrumSnapshot,
                                    decode_datagram, fragment_message)
from receiver.kudp_receiver import FineSpectrumConfirmation, KudpSpectrum, KudpSpectrumReceiver, decode_spectrum


def spectrum_packet(kind, channel=0):
    size, rate, points = ((WB_BYTES, 409_600_000, 8192) if kind == WB
                          else (NB_CHANNEL_BYTES, 12_800_000, 16384))
    packet = bytearray(size)
    center = 0
    if kind == NB:
        center = (channel * rate - (rate // 2 if channel >= 32 else 0) + 204_800_000) % 409_600_000 - 204_800_000
    struct.pack_into("<IBIBiIIH", packet, 0, 0x1ACFFC1D, kind, size, channel,
                     center, rate, rate, points)
    power = np.frombuffer(packet, dtype="<u8", offset=32)
    power.fill(1)
    if kind == NB:
        # Match the board's NB64 verification tones in native FFT order.
        local_bin = (-1) ** channel * 4 * (2 * channel + 1)
        power[local_bin % points] = (channel + 2) ** 2
        power[-4096] = 100
        power[4096] = 1_000_000  # Outside the retained half-band.
    else:
        power[-13] = 10_000
    return bytes(packet)


class KudpTests(unittest.TestCase):
    def test_fine_confirmation_uses_distinct_frames_and_resets_on_stream_changes(self):
        history = FineSpectrumConfirmation()
        axis = np.arange(3)

        def add(identifier, levels, generation=1, suppress=False, kind=NB, frequencies=axis):
            return history.add(generation, KudpSpectrum(kind, identifier, frequencies,
                                                       np.array(levels, dtype=np.float32), (), suppress))

        self.assertEqual(add(0xFFFFFFFF, [60, 0, 15]).confirmation_count, 1)
        self.assertEqual(add(0xFFFFFFFF, [60, 0, 15]).confirmation_count, 1)  # duplicate
        self.assertEqual(add(0, [0, 56, 15]).confirmation_count, 2)  # u32 wrap
        self.assertIsNone(add(1, [0, 0, 0], kind=WB).confirmed_levels_db)
        confirmed = add(1, [0, 0, 25])
        np.testing.assert_array_equal(confirmed.confirmed_levels_db, [0, 0, 15])
        np.testing.assert_array_equal(confirmed.levels_db, [0, 0, 25])
        for result in (add(2, [0, 0, 0], generation=2),
                       add(3, [0, 0, 0], generation=2, suppress=True),
                       add(4, [0, 0, 0], generation=2, suppress=True, frequencies=axis+1)):
            self.assertIsNone(result.confirmed_levels_db)
            self.assertEqual(result.confirmation_count, 1)

    def test_live_control_joins_the_session_before_clearing_targets(self):
        from receiver.ku115_targets import build_batch, canonical_empty_target

        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as board:
            board.bind(("127.0.0.1", 0))
            board.settimeout(3)
            control = KudpSpectrumReceiver(board.getsockname(), ("127.0.0.1", 0),
                                           mask=1, control_only=True)
            cancelled = threading.Event()
            payload = build_batch([canonical_empty_target()])
            try:
                with ThreadPoolExecutor(max_workers=1) as executor:
                    pending = executor.submit(control.send_target_result, payload, cancelled)
                    try:
                        packet, source = board.recvfrom(2048)
                        subscribe = decode_datagram(packet)
                        self.assertEqual((subscribe.kind, subscribe.payload), (SUBSCRIBE, b"\x01\0\0\0"))
                        # Only a fragment is needed to confirm the subscription.
                        board.sendto(fragment_message(WB, subscribe.session, 7, spectrum_packet(WB))[0], source)
                        while True:
                            packet, source_next = board.recvfrom(2048)
                            result = decode_datagram(packet)
                            if result.kind == RESULT:
                                break
                        self.assertEqual((source_next, result.session, result.payload),
                                         (source, subscribe.session, payload))
                        reply = fragment_message(ACK, result.session, result.message_id,
                                                 ACK_BODY.pack(ACK_APPLIED, 11, 0, 0))[0]
                        board.sendto(reply, source)
                        self.assertEqual(pending.result(timeout=2), 11)
                        self.assertIsNone(control.take_frame())
                        self.assertIsNone(control._decode_worker)
                    finally:
                        cancelled.set()
            finally:
                control.close()
            for _ in range(6):
                packet, _ = board.recvfrom(2048)
                release = decode_datagram(packet)
                if release.kind == SUBSCRIBE and release.payload == bytes(4):
                    break
            else:
                self.fail("control session did not unsubscribe")

    def test_control_only_sends_result_without_subscribing(self):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as board:
            board.bind(("127.0.0.1", 0))
            board.settimeout(3)
            control = KudpSpectrumReceiver(board.getsockname(), ("127.0.0.1", 0), mask=0)
            cancelled = threading.Event()
            try:
                with ThreadPoolExecutor(max_workers=1) as executor:
                    pending = executor.submit(control.send_target_result, bytes(32), cancelled)
                    try:
                        packet, source = board.recvfrom(2048)
                        message = decode_datagram(packet)
                        self.assertEqual(message.kind, RESULT)
                        body = ACK_BODY.pack(ACK_APPLIED, 1, 0, 0)
                        board.sendto(fragment_message(ACK, message.session, message.message_id, body)[0], source)
                        self.assertEqual(pending.result(timeout=2), 1)
                    finally:
                        cancelled.set()
            finally:
                control.close()
            board.settimeout(.1)
            with self.assertRaises(socket.timeout):
                board.recvfrom(2048)

    def test_frozen_spectrum_discards_frames_but_processes_matching_task_ack(self):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as board:
            board.bind(("127.0.0.1", 0))
            board.settimeout(3)
            receiver = KudpSpectrumReceiver(board.getsockname(), ("127.0.0.1", 0), mask=1)
            cancelled = threading.Event()
            try:
                initial, source = board.recvfrom(2048)
                session = decode_datagram(initial).session
                receiver.freeze_spectra(True)
                for packet in fragment_message(WB, session, 9, spectrum_packet(WB)):
                    board.sendto(packet, source)
                with ThreadPoolExecutor(max_workers=1) as executor:
                    pending = executor.submit(receiver.send_target_result, bytes(32), cancelled)
                    try:
                        def get_result():
                            while True:
                                result = decode_datagram(board.recvfrom(2048)[0])
                                if result.kind == RESULT:
                                    return result

                        first = get_result()
                        busy = ACK_BODY.pack(ACK_BUSY, 1, 0, 0)
                        board.sendto(fragment_message(ACK, session, first.message_id, busy)[0], source)
                        second = get_result()
                        self.assertEqual((second.session, second.message_id), (first.session, first.message_id))
                        applied = ACK_BODY.pack(ACK_APPLIED, 2, 0, 0)
                        board.sendto(fragment_message(ACK, session, first.message_id + 1, applied)[0], source)
                        board.sendto(fragment_message(ACK, session, first.message_id, applied)[0], source)
                        self.assertEqual(pending.result(timeout=3), 2)
                        self.assertIsNone(receiver.take_frame())
                    finally:
                        cancelled.set()
                receiver.freeze_spectra(False)
                for packet in fragment_message(WB, session, 10, spectrum_packet(WB)):
                    board.sendto(packet, source)
                deadline = time.monotonic() + 3
                frame = None
                while frame is None and time.monotonic() < deadline:
                    time.sleep(.01)
                    frame = receiver.take_frame()
                self.assertIsNotNone(frame)
                self.assertEqual(frame.message_id, 10)
            finally:
                receiver.close()

    def test_narrow_snapshot_requires_all_channels_and_stitches_frequency_order(self):
        session, message_id = 42, 8
        receiver = SpectrumReassembler(session)
        for channel in reversed(range(64)):
            fragments = fragment_message(NB, session, message_id, spectrum_packet(NB, channel), channel)
            for datagram in reversed(fragments):
                frame = receiver.add(datagram)
                if channel or datagram != fragments[0]:
                    self.assertIsNone(frame)
        spectrum = decode_spectrum(frame, EnergyDetector(smoothing=0))
        frequency = spectrum.frequencies_hz
        self.assertEqual(len(frequency), 524288)
        self.assertEqual(frequency[0], -204.8e6)
        np.testing.assert_array_equal(np.diff(frequency), 781.25)
        # (Channel, signed channel centre, expected tone), from the FPGA
        # verification frequencies, including both branches and Nyquist wrap.
        tones = [
            (0, 0, 3125), (1, 12_800_000, 12_790_625),
            (15, 192_000_000, 191_903_125), (16, -204_800_000, -204_696_875),
            (31, -12_800_000, -12_996_875), (32, -6_400_000, -6_196_875),
            (48, 198_400_000, 198_703_125), (49, -198_400_000, -198_709_375),
            (63, -19_200_000, -19_596_875),
        ]
        for channel, center, tone in tones:
            index = np.searchsorted(frequency, tone)
            self.assertEqual(frequency[index], tone)
            self.assertAlmostEqual(float(spectrum.levels_db[index]), 20 * np.log10(channel + 2), places=4)
            passband_start = (center - 3_200_000 + 204_800_000) % 409_600_000 - 204_800_000
            self.assertEqual(spectrum.levels_db[np.searchsorted(frequency, passband_start)], 20)
        self.assertLess(float(np.max(spectrum.levels_db)), 60)
        self.assertIsNone(receiver.add(fragments[0]))

    def test_stitch_uses_header_centers_and_splits_the_boundary_channel(self):
        assembler = NarrowSpectrumAssembler()
        for sequence in range(64):
            channel = {0: 16, 16: 0}.get(sequence, sequence)
            packet = bytearray(spectrum_packet(NB, channel))
            packet[9] = sequence
            power = np.frombuffer(packet, dtype="<u8", offset=32)
            power[0], power[-1] = channel + 1000, channel + 2000
            assembled = assembler.add(*parse_narrow_packet(packet))
        frequency, power = assembled
        self.assertEqual((frequency[0], power[0]), (-204_800_000, 1016))
        self.assertEqual((frequency[-1], power[-1]), (204_799_218.75, 2016))
        self.assertEqual(power[np.searchsorted(frequency, 0)], 1000)
        first = parse_narrow_packet(spectrum_packet(NB, 0))
        repeated = bytearray(spectrum_packet(NB, 1))
        struct.pack_into("<i", repeated, 10, 0)
        assembler.add(*first)
        with self.assertRaisesRegex(ValueError, "重复"):
            assembler.add(*parse_narrow_packet(repeated))

    def test_narrow_dc_filter_removes_comb_and_preserves_the_occupied_plateau(self):
        packets = []
        for channel in range(64):
            packet = bytearray(spectrum_packet(NB, channel))
            power = np.frombuffer(packet, dtype="<u8", offset=32)
            power.fill(10_000)
            if channel == 0:
                power[:256] = power[-256:] = 100_000
                power[32] = 1_000_000
            power[0] = 100_000_000
            packets.append(bytes(packet))
        snapshot = SpectrumSnapshot(NB, 42, 9, tuple(packets))
        detector = EnergyDetector(smoothing=0)
        corrected = decode_spectrum(snapshot, detector, suppress_narrow_dc=True)
        original = decode_spectrum(snapshot, detector)
        self.assertEqual(corrected.dc_spurs_removed, 64)
        dc = np.arange(0, len(original.levels_db), 8192)
        np.testing.assert_array_equal(original.levels_db[dc], 80)
        unchanged = np.ones(len(original.levels_db), dtype=bool)
        unchanged[dc] = False
        np.testing.assert_array_equal(corrected.levels_db[unchanged], original.levels_db[unchanged])
        self.assertEqual(corrected.levels_db[np.searchsorted(corrected.frequencies_hz, 0)], 50)
        self.assertEqual(corrected.levels_db[np.searchsorted(corrected.frequencies_hz, 25_000)], 60)

        # One real centre-frequency tone does not meet the comb condition.
        isolated = []
        for channel in range(64):
            packet = bytearray(spectrum_packet(NB, channel))
            np.frombuffer(packet, dtype="<u8", offset=32).fill(10_000)
            if channel == 0:
                struct.pack_into("<Q", packet, 32, 100_000_000)
            isolated.append(bytes(packet))
        result = decode_spectrum(SpectrumSnapshot(NB, 42, 10, tuple(isolated)), detector,
                                 suppress_narrow_dc=True)
        self.assertEqual(result.dc_spurs_removed, 0)
        self.assertEqual(result.levels_db[np.searchsorted(result.frequencies_hz, 0)], 80)

    def test_socket_subscription_refresh_complete_frame_and_unsubscribe(self):
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as board:
            board.bind(("127.0.0.1", 0))
            board.settimeout(3)
            receiver = KudpSpectrumReceiver(board.getsockname(), ("127.0.0.1", 0), mask=1)
            try:
                initial, source = board.recvfrom(2048)
                subscription = decode_datagram(initial)
                self.assertEqual(subscription.kind, SUBSCRIBE)
                self.assertEqual(subscription.payload, struct.pack("<I", 1))
                self.assertEqual(source, receiver.listen)
                for datagram in reversed(fragment_message(WB, subscription.session, 99, spectrum_packet(WB))):
                    board.sendto(datagram, source)
                deadline = time.monotonic() + 3
                frame = receiver.take_frame()
                while frame is None and time.monotonic() < deadline:
                    time.sleep(.01)
                    frame = receiver.take_frame()
                self.assertIsNotNone(frame)
                self.assertEqual(frame.message_id, 99)
                self.assertAlmostEqual(frame.frequencies_hz[np.argmax(frame.levels_db)], -650_000)
                renewal = decode_datagram(board.recvfrom(2048)[0])
                self.assertEqual(renewal.session, subscription.session)
                self.assertGreater(renewal.message_id, subscription.message_id)
            finally:
                receiver.close()
            while True:
                final = decode_datagram(board.recvfrom(2048)[0])
                if final.payload == struct.pack("<I", 0):
                    break
            self.assertEqual(final.session, subscription.session)
