"""Live FPGA spectrum over KUDP1. One socket owns the board's PC port."""
from collections import deque
from dataclasses import dataclass, replace
from queue import Empty, Queue
import secrets
import select
import socket
import threading
import time

import numpy as np

from fpga_closed_loop import (EnergyDetector, NarrowSpectrumAssembler,
                              NARROW_CHANNELS, NARROW_DISPLAY_POINTS_PER_CHANNEL,
                              SYSTEM_SAMPLE_RATE_HZ, parse_narrow_packet,
                              parse_wide_packet)
from .kudp_protocol import (ACK, ACK_APPLIED, ACK_BODY, ACK_BUSY, ACK_PROTOCOL_ERROR,
                            HEADER_BYTES, NB, RESULT, WB,
                            ProtocolError, SpectrumReassembler, decode_datagram, newer_u32,
                            fragment_message, subscription_datagram)


STREAM_MASKS = {WB: 1, NB: 2}
LEASE_INTERVAL_S = .2
NARROW_FRESH_S = 1.0
FINE_CONFIRMATION_FRAMES = 3


@dataclass(frozen=True)
class KudpSpectrum:
    kind: int
    message_id: int
    frequencies_hz: np.ndarray
    levels_db: np.ndarray
    targets: tuple
    narrow_dc_filter: bool = False
    dc_spurs_removed: int = 0
    power: np.ndarray | None = None
    confirmed_levels_db: np.ndarray | None = None
    confirmation_count: int = 0


class FineSpectrumConfirmation:
    """Confirm peaks across distinct snapshots, not fragments or display updates."""

    def __init__(self):
        self.frames = deque(maxlen=FINE_CONFIRMATION_FRAMES)
        self.key = self.last_id = self.axis = None

    def reset(self):
        self.frames.clear()
        self.key = self.last_id = self.axis = None

    def add(self, generation, frame):
        if frame.kind != NB:
            return frame
        key = generation, frame.narrow_dc_filter
        if self.key != key or not np.array_equal(self.axis, frame.frequencies_hz):
            self.reset()
            self.key, self.axis = key, frame.frequencies_hz
        if self.last_id is not None and not newer_u32(frame.message_id, self.last_id):
            return replace(frame, confirmation_count=min(len(self.frames), FINE_CONFIRMATION_FRAMES - 1))
        self.last_id = frame.message_id
        self.frames.append(frame.levels_db)
        count = len(self.frames)
        confirmed = None
        if count == FINE_CONFIRMATION_FRAMES:
            # The median in dB equals the dB of the median linear power.
            # It rejects a large peak appearing only once in the window.
            confirmed = np.median(np.stack(self.frames), axis=0, overwrite_input=True)
        return replace(frame, confirmation_count=count, confirmed_levels_db=confirmed)


def _suppress_narrow_dc_comb(power):
    """Suppress isolated DC spikes only when a comb is present across channels."""
    # The signed axis starts at channel 16's centre (-204.8 MHz).
    centers = np.arange(0, power.size, NARROW_DISPLAY_POINTS_PER_CHANNEL)
    offsets = np.array([-3, -2, -1, 1, 2, 3])
    neighbors = power[(centers[:, None] + offsets) % power.size].astype(np.float64)
    largest_neighbor = np.maximum(neighbors.max(axis=1), 1.0)
    spikes = power[centers] > largest_neighbor * 10 ** (15 / 10)
    count = int(np.count_nonzero(spikes))
    if count < centers.size // 2:
        return power, 0
    corrected = power.copy()
    corrected[centers[spikes]] = np.median(neighbors[spikes], axis=1)
    return corrected, count


def decode_spectrum(snapshot, detector, *, suppress_narrow_dc=False):
    """Convert validated FPGA power words into a baseband trace and detections."""
    if snapshot.kind == WB:
        _, raw_power = parse_wide_packet(snapshot.channels[0])
        power = np.fft.fftshift(raw_power)
        frequency = np.fft.fftshift(np.fft.fftfreq(len(power), 1 / SYSTEM_SAMPLE_RATE_HZ))
    else:
        if len(snapshot.channels) != NARROW_CHANNELS:
            raise ValueError(f"细频谱快照必须包含 {NARROW_CHANNELS} 路")
        assembler = NarrowSpectrumAssembler()
        for sequence, packet in enumerate(snapshot.channels):
            header, channel_power = parse_narrow_packet(packet)
            if header["sequence"] != sequence:
                raise ValueError(f"细频谱快照第 {sequence} 路序号不匹配")
            assembled = assembler.add(header, channel_power)
        frequency, power = assembled
    narrow_dc_filter = snapshot.kind == NB and suppress_narrow_dc
    removed = 0
    if narrow_dc_filter:
        power, removed = _suppress_narrow_dc_comb(power)
    # Use a fixed unit-power reference across frames.
    levels = (10 * np.log10(np.maximum(power.astype(np.float64), 1))).astype(np.float32)
    targets = detector.detect(power, 0, SYSTEM_SAMPLE_RATE_HZ, "narrow", len(power)) if detector else ()
    return KudpSpectrum(snapshot.kind, snapshot.message_id, frequency, levels,
                        tuple(targets), narrow_dc_filter, removed, power)


def _replace_latest(queue, item):
    try:
        queue.get_nowait()
    except Empty:
        pass
    queue.put_nowait(item)


class KudpSpectrumReceiver:
    """Receive independently of decoding and rendering, with bounded mailboxes."""

    def __init__(self, board, listen, *, mask=3, board_tx_port=None, control_only=False):
        self.board = (socket.gethostbyname(board[0]), board[1])
        self.board_source = (self.board[0], board[1] if board_tx_port is None else board_tx_port)
        self.session = secrets.randbits(32)
        self.mask = mask
        self._control_only = control_only
        self._lease_sent = threading.Event()
        self._lease_confirmed = threading.Event()
        self.suppress_narrow_dc = False
        self.defer_detection = False
        self.confirm_narrow = False
        self.error = None
        self._stop = threading.Event()
        self._frame_gate = (0, False)
        self._result_lock = threading.Lock()
        self._result_id = 0
        self._pending_ack = None
        self._snapshots = Queue(maxsize=1)
        self._frames = Queue(maxsize=1)
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                self._socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            self._socket.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 16 * 1024 * 1024)
            self._socket.bind(listen)
            self._socket.setblocking(False)
        except Exception:
            self._socket.close()
            raise
        self.listen = self._socket.getsockname()
        self._receive_worker = threading.Thread(target=self._receive, name="kudp-spectrum-rx", daemon=True)
        self._decode_worker = None
        if not control_only:
            self._decode_worker = threading.Thread(target=self._decode, name="kudp-spectrum-decode", daemon=True)
            self._decode_worker.start()
        self._receive_worker.start()

    def _receive(self):
        reassembler = SpectrumReassembler(self.session)
        message_id = 0
        renew_at = 0.0
        last_narrow = -float("inf")
        wide_id = None
        last_published = -float("inf")
        last_generation = 0
        try:
            while not self._stop.is_set():
                now = time.monotonic()
                if self.mask and now >= renew_at:
                    self._socket.sendto(subscription_datagram(self.session, message_id, self.mask), self.board)
                    self._lease_sent.set()
                    message_id = (message_id + 1) & 0xFFFFFFFF
                    renew_at = now + LEASE_INTERVAL_S
                reassembler.expire(now)
                readable, _, _ = select.select([self._socket], [], [], .05)
                if not readable:
                    continue
                for _ in range(64):
                    try:
                        data, source = self._socket.recvfrom(65536)
                    except (BlockingIOError, InterruptedError):
                        break
                    if source != self.board_source:
                        continue
                    if (self._control_only and self._lease_confirmed.is_set()
                            and len(data) != HEADER_BYTES + ACK_BODY.size):
                        continue  # Only RESULT ACK packets are needed after lease confirmation.
                    try:
                        fragment = decode_datagram(data)
                        if fragment.session != self.session:
                            continue
                        if fragment.kind == ACK:
                            pending = self._pending_ack
                            if pending and fragment.message_id == pending[0]:
                                _replace_latest(pending[1], ACK_BODY.unpack(fragment.payload))
                            continue
                        stream = STREAM_MASKS.get(fragment.kind, 0)
                        if stream & self.mask:
                            self._lease_confirmed.set()
                        if self._control_only:
                            continue  # No FPGA spectrum is decoded, queued, or used for detection.
                        generation, frozen = self._frame_gate
                        if frozen or not stream & self.mask:
                            continue
                        if generation != last_generation:
                            reassembler.reset_session(self.session)
                            last_generation = generation
                            # After thaw, give fine spectra a fresh chance when
                            # both streams are subscribed. A fast coarse frame
                            # must not always claim the first slot of a round.
                            last_narrow = time.monotonic() if self.mask == 3 else -float("inf")
                            last_published = -float("inf")
                            wide_id = None
                        now = time.monotonic()
                        if fragment.kind == WB:
                            if now - last_narrow < NARROW_FRESH_S:
                                continue
                            # Limit completed wide snapshots to the display cadence.
                            if fragment.message_id != wide_id:
                                if now - last_published < .1:
                                    continue
                                wide_id = fragment.message_id
                        snapshot = reassembler.add_fragment(fragment, now)
                    except ProtocolError:
                        continue
                    if snapshot is not None:
                        if snapshot.kind == NB:
                            last_narrow = now
                        last_published = now
                        _replace_latest(self._snapshots, (generation, snapshot))
        except OSError as error:
            if not self._stop.is_set():
                self.error = error
        finally:
            if self.mask:
                try:
                    self._socket.sendto(subscription_datagram(self.session, message_id, 0), self.board)
                except OSError:
                    pass
            self._socket.close()
            self._stop.set()

    def _decode(self):
        detector = EnergyDetector(smoothing=0)
        confirmation = FineSpectrumConfirmation()
        while not self._stop.is_set():
            try:
                generation, snapshot = self._snapshots.get(timeout=.1)
            except Empty:
                continue
            if self._frame_gate != (generation, False):
                continue
            try:
                frame = decode_spectrum(snapshot, None if self.defer_detection else detector,
                                        suppress_narrow_dc=self.suppress_narrow_dc)
                if self.confirm_narrow:
                    frame = confirmation.add(generation, frame)
                else:
                    confirmation.reset()
            except (RuntimeError, ValueError) as error:
                self.error = error
                self._stop.set()
                return
            _replace_latest(self._frames, (generation, frame))

    def take_frame(self):
        try:
            generation, frame = self._frames.get_nowait()
            return frame if self._frame_gate == (generation, False) else None
        except Empty:
            return None

    def freeze_spectra(self, frozen):
        """Discard spectrum work for this generation while continuing to receive ACKs."""
        self._frame_gate = (self._frame_gate[0] + 1, frozen)

    @property
    def spectra_frozen(self):
        return self._frame_gate[1]

    def send_target_result(self, payload, cancelled, *, busy_timeout=90):
        """Send one RESULT with same-ID retries and require the matching board ACK."""
        with self._result_lock:
            if self.mask and not self._result_id:
                # Follow the reference client: open the subscription before
                # sending RESULT from the same endpoint and session. A WB
                # fragment can confirm the lease, but don't require a usable spectrum.
                deadline = time.monotonic() + 1.0
                while not self._lease_sent.wait(.05):
                    if cancelled.is_set() or self._stop.is_set():
                        raise InterruptedError("目标下发已停止")
                    if time.monotonic() >= deadline:
                        raise TimeoutError("尚未发送 FPGA 会话订阅")
                deadline = time.monotonic() + 2 * LEASE_INTERVAL_S
                while not self._lease_confirmed.wait(.05) and time.monotonic() < deadline:
                    if cancelled.is_set() or self._stop.is_set():
                        raise InterruptedError("目标下发已停止")
            self._result_id = (self._result_id + 1) & 0xffffffff
            message_id = self._result_id
            packets = fragment_message(RESULT, self.session, message_id, payload)
            replies = Queue(maxsize=1)
            self._pending_ack = (message_id, replies)
            busy_since = None
            attempts = 0
            try:
                while True:
                    if cancelled.is_set() or self._stop.is_set():
                        raise InterruptedError("目标下发已停止")
                    if attempts == 6:
                        raise TimeoutError(f"FPGA 批次 {message_id} ACK 超时，生效状态未知")
                    attempts += 1
                    for packet in packets:
                        self._socket.sendto(packet, self.board)
                    deadline = time.monotonic() + 1
                    while time.monotonic() < deadline:
                        if cancelled.is_set() or self._stop.is_set():
                            raise InterruptedError("已停止等待 FPGA ACK")
                        try:
                            status, commit, abort, reject = replies.get(timeout=.05)
                        except Empty:
                            continue
                        if status == ACK_APPLIED:
                            return commit
                        if status == ACK_PROTOCOL_ERROR:
                            lease = "已收到同会话回包" if self._lease_confirmed.is_set() else "未收到同会话回包"
                            raise RuntimeError(
                                f"FPGA 拒绝批次 {message_id}：协议错误 "
                                f"(ACK=3, abort={abort}, reject={reject}, "
                                f"session=0x{self.session:08X}，{lease})")
                        if status != ACK_BUSY:
                            raise RuntimeError(f"FPGA 拒绝批次 {message_id} (ACK={status}, abort={abort}, reject={reject})")
                        now = time.monotonic()
                        if busy_since is None:
                            busy_since = now
                        if now - busy_since >= busy_timeout:
                            raise TimeoutError(f"FPGA 批次 {message_id} 持续返回 ACK_BUSY")
                        attempts = 0
                        cancelled.wait(.25)
                        break
            finally:
                self._pending_ack = None

    def close(self):
        self._stop.set()
        self._receive_worker.join()
        if self._decode_worker is not None:
            self._decode_worker.join(timeout=.1)
