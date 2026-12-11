"""FPGA closed-loop spectrum detection and DDC IQ acquisition.

Protocol implementation based on the supplied FPGA message/register documents:

* C2H0: 32-byte header + 8192 uint64 wideband power values;
* C2H1: 32-byte header + 16384 uint64 narrowband power values (64 channels);
* H2C1: one atomic batch of 32-byte Type 0x01/0x02 target records;
* C2H2/C2H3: 32-byte header + 4 MiB {int16 I, int16 Q} DDC IQ packet.

No C2H channel is shared between threads or processes.  Start this module as
the application's single owner of C2H0..C2H3.
"""

from __future__ import annotations

import ctypes
import errno
import mmap
import os
import struct
import sys
import threading
import time
import traceback
from dataclasses import dataclass
from queue import Empty, Full, Queue
from typing import Callable, Optional

import numpy as np

from protocol import SpectrumMessage


SYNC_WORD = 0x1ACF_FC1D
HEADER_BYTES = 32
WIDE_NFFT, NARROW_NFFT = 8192, 16384
NARROW_CHANNELS = 64
SYSTEM_SAMPLE_RATE_HZ = 409_600_000
NARROW_CHANNEL_BANDWIDTH_HZ = 12_800_000
NARROW_DISPLAY_POINTS_PER_CHANNEL = NARROW_NFFT // 2
WIDE_PACKET_BYTES = HEADER_BYTES + WIDE_NFFT * 8
NARROW_PACKET_BYTES = HEADER_BYTES + NARROW_NFFT * 8
IQ_BYTES = 4 * 1024 * 1024
IQ_PACKET_BYTES = HEADER_BYTES + IQ_BYTES
IQ_MESSAGE_LENGTH = 0x0040000D

WIDE_DEVICE = "/dev/xdma0_c2h_0"
NARROW_DEVICE = "/dev/xdma0_c2h_1"
WIDE_IQ_DEVICE = "/dev/xdma0_c2h_2"
NARROW_IQ_DEVICE = "/dev/xdma0_c2h_3"
H2C_TARGET_DEVICE = "/dev/xdma0_h2c_1"
USER_DEVICE = "/dev/xdma0_user"

TARGET_RECORD_BYTES = 32
TARGET_MESSAGE_LENGTH = 13
MAX_WIDE_TARGETS, MAX_NARROW_TARGETS = 2, 128
BASEBAND_LIMIT_HZ = 204_800_000
O_SYNC = getattr(os, "O_SYNC", 0)

if os.name == "posix":
    _libc = ctypes.CDLL(None, use_errno=True)
    _native_read = _libc.read
    _native_read.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_size_t]
    _native_read.restype = ctypes.c_ssize_t
else:
    _native_read = None


@dataclass(frozen=True)
class Target:
    """A requested DDC target; centre frequency is signed baseband Hz."""

    target_type: str  # ``wide`` or ``narrow``
    sequence: int
    center_hz: int
    bandwidth_hz: int
    sample_rate_hz: int


@dataclass(frozen=True)
class TargetFilter:
    """Host-side bandwidth range for deciding which detections request IQ."""

    bandwidth_min_hz: Optional[float] = None
    bandwidth_max_hz: Optional[float] = None

    def __post_init__(self):
        for value in (self.bandwidth_min_hz, self.bandwidth_max_hz):
            if value is not None and (not np.isfinite(value) or value < 0):
                raise ValueError('识别带宽必须是非负有限值')
        if (self.bandwidth_min_hz is not None and self.bandwidth_max_hz is not None
                and self.bandwidth_min_hz > self.bandwidth_max_hz):
            raise ValueError('最小识别带宽不能大于最大识别带宽')

    def allows(self, target: Target) -> bool:
        return self.allows_bandwidth(target.bandwidth_hz)

    def allows_bandwidth(self, bandwidth_hz: float) -> bool:
        return (
            (self.bandwidth_min_hz is None or bandwidth_hz >= self.bandwidth_min_hz)
            and (self.bandwidth_max_hz is None or bandwidth_hz <= self.bandwidth_max_hz)
        )


@dataclass
class IQPacket:
    target_type: str
    sequence: int
    center_hz: int
    bandwidth_hz: int
    sample_rate_hz: int
    i_data: np.ndarray
    q_data: np.ndarray


@dataclass
class FPGASpectrumMessage(SpectrumMessage):
    """Spectrum message with source metadata needed by the target detector."""

    target_type: str = "wide"
    sequence: int = 0
    detected_targets: tuple[Target, ...] = ()
    selected_targets: tuple[Target, ...] = ()
    raw_power: Optional[np.ndarray] = None
    _power_db: Optional[np.ndarray] = None
    _frequency_hz: Optional[np.ndarray] = None

    @property
    def spectrum_db(self) -> np.ndarray:  # type: ignore[override]
        return self._power_db if self._power_db is not None else self.samples.astype(np.float32)

    @property
    def freq_axis_hz(self) -> np.ndarray:  # type: ignore[override]
        if self._frequency_hz is not None:
            return self._frequency_hz
        return super().freq_axis_hz


def _parse_header(packet: bytes, expected_type: int, expected_length: int, expected_nfft: Optional[int] = None) -> dict[str, int]:
    if len(packet) != expected_length:
        raise RuntimeError(f"packet length={len(packet)}, expected={expected_length}")
    header = {
        "sync": struct.unpack_from("<I", packet, 0)[0],
        "type": packet[4],
        "msg_len": struct.unpack_from("<I", packet, 5)[0],
        "sequence": packet[9],
        "center_hz": struct.unpack_from("<i", packet, 10)[0],
        "bandwidth_hz": struct.unpack_from("<I", packet, 14)[0],
        "sample_rate_hz": struct.unpack_from("<I", packet, 18)[0],
        "fft_points": struct.unpack_from("<H", packet, 22)[0],
    }
    if header["sync"] != SYNC_WORD or header["type"] != expected_type:
        raise RuntimeError(f"invalid header sync/type: 0x{header['sync']:08X}/0x{header['type']:02X}")
    if header["msg_len"] != expected_length or any(packet[24:HEADER_BYTES]):
        raise RuntimeError("invalid message length or non-zero reserved header bytes")
    if expected_nfft is not None and header["fft_points"] != expected_nfft:
        raise RuntimeError(f"FFT points={header['fft_points']}, expected={expected_nfft}")
    return header


def parse_wide_packet(packet: bytes) -> tuple[dict[str, int], np.ndarray]:
    header = _parse_header(packet, 0x01, WIDE_PACKET_BYTES, WIDE_NFFT)
    return header, np.frombuffer(packet, dtype="<u8", count=WIDE_NFFT, offset=HEADER_BYTES).copy()


def parse_narrow_packet(packet: bytes) -> tuple[dict[str, int], np.ndarray]:
    header = _parse_header(packet, 0x02, NARROW_PACKET_BYTES, NARROW_NFFT)
    if not 0 <= header["sequence"] < 64:
        raise RuntimeError(f"narrow sequence={header['sequence']}, expected 0..63")
    return header, np.frombuffer(packet, dtype="<u8", count=NARROW_NFFT, offset=HEADER_BYTES).copy()


class NarrowSpectrumAssembler:
    """Stitch one 64-channel snapshot in header-frequency order.

    Retain the central 8192 bins of each 16384-bin raw FFT. Split the
    -204.8 MHz channel at DC to cover both ends of the circular band.
    """

    def __init__(self) -> None:
        self._channels: dict[int, np.ndarray] = {}

    @staticmethod
    def _passband_bins(power: np.ndarray) -> np.ndarray:
        half = NARROW_DISPLAY_POINTS_PER_CHANNEL // 2
        # Equivalent to fftshift followed by cropping to [-3.2, +3.2) MHz.
        return np.concatenate((power[-half:], power[:half]))

    def add(self, header: dict[str, int], power: np.ndarray) -> Optional[tuple[np.ndarray, np.ndarray]]:
        sequence = header["sequence"]
        # The sequence identifies the frame boundary, while the packet's
        # signed centre identifies where the channel belongs on the axis.
        if sequence == 0:
            self._channels.clear()
        if sequence != len(self._channels):
            self._channels.clear()
            return None
        center = header["center_hz"]
        half_span = SYSTEM_SAMPLE_RATE_HZ // 2
        channel_spacing = SYSTEM_SAMPLE_RATE_HZ // NARROW_CHANNELS
        if not -half_span <= center < half_span or (center + half_span) % channel_spacing:
            self._channels.clear()
            raise ValueError(f"细频谱第 {sequence} 路中心频率 {center} Hz 不在 6.4 MHz 网格上")
        if center in self._channels:
            self._channels.clear()
            raise ValueError(f"细频谱中心频率 {center} Hz 重复")
        self._channels[center] = self._passband_bins(power)
        if len(self._channels) != NARROW_CHANNELS:
            return None

        boundary = self._channels.pop(-half_span)
        mid = NARROW_DISPLAY_POINTS_PER_CHANNEL // 2
        middle = [segment for _, segment in sorted(self._channels.items())]
        stitched = np.concatenate([boundary[mid:], *middle, boundary[:mid]])
        self._channels.clear()
        bin_hz = NARROW_CHANNEL_BANDWIDTH_HZ / NARROW_NFFT
        axis = np.arange(stitched.size, dtype=np.float64) * bin_hz - half_span
        return axis, stitched


def parse_iq_packet(packet: bytes, target_type: str) -> IQPacket:
    if len(packet) != IQ_PACKET_BYTES:
        raise RuntimeError(f"IQ packet length={len(packet)}, expected={IQ_PACKET_BYTES}")
    # IQ header's message-length field is a protocol constant, not byte count.
    if struct.unpack_from("<I", packet, 0)[0] != SYNC_WORD or packet[4] != 0x04:
        raise RuntimeError("invalid IQ packet sync/type")
    if struct.unpack_from("<I", packet, 5)[0] != IQ_MESSAGE_LENGTH or any(packet[22:HEADER_BYTES]):
        raise RuntimeError("invalid IQ packet header")
    samples = np.frombuffer(packet, dtype="<i2", offset=HEADER_BYTES).reshape(-1, 2).copy()
    return IQPacket(
        target_type=target_type,
        sequence=packet[9],
        center_hz=struct.unpack_from("<i", packet, 10)[0],
        bandwidth_hz=struct.unpack_from("<I", packet, 14)[0],
        sample_rate_hz=struct.unpack_from("<I", packet, 18)[0],
        i_data=samples[:, 0], q_data=samples[:, 1],
    )


class StreamPacketReader:
    """Packet-size reads with sync recovery; one instance owns one C2H fd."""

    def __init__(
        self,
        device: str,
        packet_bytes: int,
        parser: Callable[[bytes], object],
        *,
        packet_mode: bool = False,
        page_aligned: bool = False,
    ):
        self.device, self.packet_bytes, self.parser = device, packet_bytes, parser
        flags = (os.O_RDWR | os.O_TRUNC | O_SYNC) if packet_mode else (os.O_RDONLY | O_SYNC)
        self.fd = os.open(device, flags)
        self.buffer = bytearray()
        self._closed = False
        self._read_count = 0
        self._packet_count = 0
        self._reject_count = 0
        self._empty_reads = 0
        self._dma_mmap = None
        self._dma_view = None
        self._dma_address = None
        self._page_aligned = page_aligned
        self._request_bytes = packet_bytes
        if page_aligned:
            if _native_read is None:
                raise RuntimeError("page-aligned XDMA read requires Linux native read(2)")
            # EOP/TLAST packet channels need a page-sized request capacity;
            # C2H1 uses one full 131104-byte channel-packet request.
            self._request_bytes = (
                (packet_bytes + mmap.PAGESIZE - 1) // mmap.PAGESIZE
            ) * mmap.PAGESIZE if packet_mode else packet_bytes
            allocation = (
                (self._request_bytes + mmap.PAGESIZE - 1) // mmap.PAGESIZE
            ) * mmap.PAGESIZE
            self._dma_mmap = mmap.mmap(-1, allocation, access=mmap.ACCESS_WRITE)
            self._dma_view = memoryview(self._dma_mmap)[:self._request_bytes]
            self._dma_address = ctypes.addressof(
                ctypes.c_ubyte.from_buffer(self._dma_mmap)
            )
            if self._dma_address % mmap.PAGESIZE:
                self.close()
                raise RuntimeError(f"{device} DMA buffer is not page-aligned")
        mode = "EOP packet" if packet_mode else "spectrum stream"
        print(
            f"[FPGA RX] opened {device}: fd={self.fd}, mode={mode}, "
            f"packet_bytes={packet_bytes}, page_aligned={page_aligned}, "
            f"read_request={self._request_bytes}",
            flush=True,
        )

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            try:
                os.close(self.fd)
            finally:
                if self._dma_view is not None:
                    self._dma_view.release()
                    self._dma_view = None
                if self._dma_mmap is not None:
                    self._dma_mmap.close()
                    self._dma_mmap = None

    def _read_once(self) -> bytes:
        if not self._page_aligned:
            return os.read(self.fd, max(self.packet_bytes, 32))
        ctypes.set_errno(0)
        count = _native_read(self.fd, self._dma_address, self._request_bytes)
        if count < 0:
            error = ctypes.get_errno()
            raise OSError(error, os.strerror(error))
        if count > self._request_bytes:
            raise RuntimeError(f"{self.device} returned oversized DMA read: {count}")
        return bytes(self._dma_view[:count])

    def next(self):
        sync = struct.pack("<I", SYNC_WORD)
        while True:
            while len(self.buffer) < self.packet_bytes:
                try:
                    data = self._read_once()
                except OSError as exc:
                    if exc.errno in (errno.EINTR, 512):
                        continue
                    raise
                if not data:
                    # C2H2/C2H3 return zero bytes until an accepted target
                    # actually completes one 4 MiB IQ packet.  Keep waiting.
                    self._empty_reads += 1
                    if self._empty_reads == 1:
                        print(
                            f"[FPGA RX] {self.device} has no complete packet yet; waiting",
                            flush=True,
                        )
                    time.sleep(0.01)
                    continue
                self._read_count += 1
                if self._read_count <= 3:
                    print(
                        f"[FPGA RX] {self.device} read#{self._read_count}: "
                        f"{len(data)} bytes",
                        flush=True,
                    )
                self.buffer.extend(data)
            offset = self.buffer.find(sync)
            if offset < 0:
                del self.buffer[:-3]
                continue
            if offset:
                del self.buffer[:offset]
                continue
            packet = bytes(self.buffer[:self.packet_bytes])
            try:
                result = self.parser(packet)
            except RuntimeError as exc:
                self._reject_count += 1
                if self._reject_count <= 3:
                    print(
                        f"[FPGA RX] {self.device} rejected packet candidate "
                        f"#{self._reject_count}: {exc}; header={packet[:32].hex()}",
                        file=sys.stderr,
                        flush=True,
                    )
                del self.buffer[:1]
                continue
            del self.buffer[:self.packet_bytes]
            self._packet_count += 1
            if self._packet_count <= 3:
                header = result[0] if isinstance(result, tuple) else None
                print(
                    f"[FPGA RX] {self.device} accepted packet#{self._packet_count}: "
                    f"header={header}",
                    flush=True,
                )
            return result


class EnergyDetector:
    """Low-SNR detector with bandwidth-adaptive protection and smoothing.

    The running power average avoids dropping weak edge bins on one FFT frame.
    Noise is estimated in dB from the lowest-power population, not from a
    linear-power percentile: a mostly occupied wideband signal would otherwise
    incorrectly raise its own signal plateau to the reported noise floor.
    The fine-spectrum path reports measured occupied intervals without DDC
    guard margins. Broadband envelope/notch handling precedes narrow-carrier
    segmentation; interval midpoints keep displayed edges aligned with data.
    The legacy coarse OBW path retains its separate capture guard settings.
    """

    def __init__(
        self,
        snr_db: float = 4.0,
        min_guard_hz: float = 25_000.0,
        relative_guard: float = 0.10,
        max_guard_hz: float = 2_000_000.0,
        merge_gap_hz: float = 12_500.0,
        component_merge_gap_hz: float = 0.0,
        min_bins: int = 2,
        smoothing: float = 0.65,
        occupied_bandwidth_percent: float = 0.99,
        wide_min_bandwidth_hz: float = 1_000_000.0,
        *,
        track_fft_noise_floor: bool = False,
    ):
        if (
            snr_db <= 0
            or min_guard_hz < 0
            or not 0 <= relative_guard <= 1
            or max_guard_hz < min_guard_hz
            or merge_gap_hz < 0
            or component_merge_gap_hz < 0
            or min_bins < 1
            or not 0.5 < occupied_bandwidth_percent < 1.0
            or wide_min_bandwidth_hz <= 0
        ):
            raise ValueError("invalid energy-detector configuration")
        if not 0.0 <= smoothing < 1.0:
            raise ValueError("smoothing must be in [0, 1)")
        self.snr_db = snr_db
        self.min_guard_hz = min_guard_hz
        self.relative_guard = relative_guard
        self.max_guard_hz = max_guard_hz
        self.merge_gap_hz = merge_gap_hz
        # Zero preserves the receiver's normal, carrier-by-carrier mode.
        # File replay can opt into grouping components whose inter-carrier
        # valley is demonstrably above the global noise floor.
        self.component_merge_gap_hz = component_merge_gap_hz
        self.min_bins = min_bins
        self.smoothing = smoothing
        self.occupied_bandwidth_percent = occupied_bandwidth_percent
        self.wide_min_bandwidth_hz = wide_min_bandwidth_hz
        self.track_fft_noise_floor = track_fft_noise_floor
        self._smoothed: dict[object, np.ndarray] = {}
        self._settings_lock = threading.Lock()

    def set_snr_db(self, snr_db: float) -> None:
        """Update the relative energy threshold used by subsequent FFT frames."""
        if snr_db <= 0:
            raise ValueError("snr_db must be greater than zero")
        with self._settings_lock:
            self.snr_db = float(snr_db)

    @staticmethod
    def estimate_noise_floor_db(
        values: np.ndarray,
        noise_fraction: float = 0.15,
        *,
        exclude_filter_stopband: bool = False,
    ) -> float:
        """Estimate noise in dB, optionally excluding a filter stopband.

        Wideband captures often have a deep digital-filter stopband outside
        the usable analysis band.  That floor (for example -70 dB) is not the
        in-band noise platform (about -16 dB in the 300 MHz test capture), so
        wide detection first selects its largest contiguous passband within
        30 dB of the maximum and takes its 20th-percentile level.  Narrowband
        detection retains the quietest-population estimator.
        """
        if not 0.0 < noise_fraction <= 0.5:
            raise ValueError("noise_fraction must be in (0, 0.5]")
        db = 10.0 * np.log10(np.maximum(values.astype(np.float64), np.finfo(np.float64).tiny))
        if not exclude_filter_stopband:
            cutoff = float(np.quantile(db, noise_fraction))
            quiet = db[db <= cutoff]
            return float(np.median(quiet))

        relative_db = db - float(db.max())
        candidate = np.flatnonzero(relative_db >= -30.0)
        if not candidate.size:
            return float(np.percentile(db, 20.0))
        groups: list[tuple[int, int]] = []
        start = last = int(candidate[0])
        for index in candidate[1:]:
            index = int(index)
            if index == last + 1:
                last = index
            else:
                groups.append((start, last))
                start = last = index
        groups.append((start, last))
        start, last = max(groups, key=lambda item: item[1] - item[0])
        return float(np.percentile(db[start:last + 1], 20.0))

    def detect(self, power: np.ndarray, center_hz: float, bandwidth_hz: float, target_type: str,
               max_targets: int, stream_id: object = None, *,
               narrow_peak_gate: tuple[int, float] | None = None,
               receiver_profile: bool = False, stitched_profile: bool = False) -> list[Target]:
        """Measure occupied regions, with optional stricter live-receiver rules."""
        values = power.astype(np.float64)
        if stream_id is not None:
            previous = self._smoothed.get(stream_id)
            if previous is not None and previous.shape == values.shape:
                values = self.smoothing * previous + (1.0 - self.smoothing) * values
            self._smoothed[stream_id] = values.copy()
        with self._settings_lock:
            snr_db = self.snr_db
        if target_type == "wide":
            return self._detect_wide_obw(values, center_hz, bandwidth_hz, max_targets)
        noise_floor_db = self.estimate_noise_floor_db(
            values,
            exclude_filter_stopband=False,
        )
        levels_db = 10.0 * np.log10(np.maximum(values, np.finfo(np.float64).tiny))
        return self._detect_occupied_regions(values, levels_db, noise_floor_db,
                                             snr_db, center_hz, bandwidth_hz,
                                             target_type, max_targets, narrow_peak_gate,
                                             receiver_profile=receiver_profile,
                                             stitched_profile=stitched_profile)

    @staticmethod
    def _ordered_background(levels_db, usable, left, right, bin_hz):
        """Estimate background from neighbouring bins outside the candidate and its guard."""
        training = min(64, max(16, round(400_000 / bin_hz)))
        guard = max(2, int(np.ceil(25_000 / bin_hz)))
        low = max(0, left - guard)
        high = min(len(levels_db), right + 1 + guard)
        a = slice(max(0, low - training), low)
        b = slice(high, high + training)
        samples = np.concatenate((levels_db[a][usable[a]], levels_db[b][usable[b]]))
        if len(samples) < 16:
            return -np.inf  # Band edge or a nearby occupied channel: use the block estimate.
        rank = (len(samples) - 1) // 2
        return float(np.partition(samples, rank)[rank])

    @staticmethod
    def _group_receiver_components(components, levels_db, local_noise, bin_hz, narrow_max_hz, snr_db):
        """Join closely spaced peaks only when most of the valley stays occupied."""
        grouped = []
        for left, right in components:
            if grouped:
                first, previous_right = grouped[-1]
                valley = slice(previous_right+1, left)
                gap = left-previous_right-1
                if (0 < gap * bin_hz <= 500_000
                        and round((right-first+1)*bin_hz) <= narrow_max_hz):
                    occupied = levels_db[valley] >= local_noise[valley] + max(6.0, snr_db)
                    if np.count_nonzero(occupied) >= .75 * gap:
                        grouped[-1] = (first, right)
                        continue
            grouped.append((left, right))
        return grouped

    @staticmethod
    def _fft_noise_background(envelope, bin_hz, snr_db, *, quiet_slack_db=None):
        """Interpolate the noise platform between quiet FFT blocks."""
        block_bins = max(16, round(1_000_000 / bin_hz))
        starts = np.arange(0, len(envelope), block_bins)
        stops = np.minimum(starts + block_bins, len(envelope))
        centers = (starts + stops - 1) / 2
        floors = np.array([np.median(envelope[start:stop]) for start, stop in zip(starts, stops)])
        # Track gradual background tilt (up to 1 dB per 10 MHz). Blocks
        # that rise too far above nearby quiet blocks cannot train the floor.
        drift = centers * bin_hz / 10_000_000
        from_left = np.minimum.accumulate(floors - drift) + drift
        from_right = np.minimum.accumulate((floors + drift)[::-1])[::-1] - drift
        slack = snr_db / 2 if quiet_slack_db is None else quiet_slack_db
        quiet = floors <= np.minimum(from_left, from_right) + slack
        return np.interp(np.arange(len(envelope)), centers[quiet], floors[quiet])

    def _detect_occupied_regions(self, values, levels_db, noise_floor_db,
                                 snr_db, center_hz, bandwidth_hz,
                                 target_type, max_targets, narrow_peak_gate=None, *,
                                 receiver_profile=False, stitched_profile=False):
        """Measure occupied intervals independently of DDC capture margins.

        Resolve broadband plateaus before narrow peaks. A robust envelope keeps
        weak skirts from joining separate emissions. Only small, balanced
        notches inside two wide plateaus may be closed; ordinary carrier gaps
        retain the narrow merge-gap setting.
        """
        if not len(values) or max_targets < 1:
            return []
        bin_hz = bandwidth_hz / len(values)

        def intervals(mask, gap_bins=0):
            indices = np.flatnonzero(mask)
            if not indices.size:
                return []
            cuts = np.flatnonzero(np.diff(indices) > gap_bins + 1) + 1
            return [(int(group[0]), int(group[-1])) for group in np.split(indices, cuts)]

        # Median in dB rejects isolated strong carriers instead of smearing
        # their linear power across a nearby weak plateau.
        window = (min(257, max(3, int(round(200_000 / bin_hz)) | 1)) if stitched_profile
                  else min(101, max(3, int(round(100_000 / bin_hz)) | 1)))
        windows = np.lib.stride_tricks.sliding_window_view(
            np.pad(levels_db, window // 2, mode='edge'), window)
        # NumPy copies a window block during median calculation. Bound that
        # scratch space for a full 524288-bin FPGA snapshot.
        block_rows = max(1, 2_000_000 // window)
        envelope = np.empty_like(levels_db)
        upper_envelope = np.empty_like(levels_db) if stitched_profile else None
        mid, upper = window//2, int(.80*(window-1))
        for start in range(0, len(envelope), block_rows):
            stop = min(start + block_rows, len(envelope))
            if stitched_profile:
                # The median can follow the gaps in a sparse/rippled wide
                # signal. Also track the 80th percentile at the same fixed
                # 200 kHz resolution, without using display pixel maxima.
                ranks = np.partition(windows[start:stop], (mid, upper), axis=1)
                envelope[start:stop] = ranks[:, mid]
                upper_envelope[start:stop] = ranks[:, upper]
            else:
                envelope[start:stop] = np.median(windows[start:stop], axis=1)
        detection_floor_db = noise_floor_db
        if stitched_profile:
            detection_floor_db = self._fft_noise_background(envelope, bin_hz, snr_db, quiet_slack_db=1.0)
            upper_floor = self._fft_noise_background(upper_envelope, bin_hz, snr_db, quiet_slack_db=1.0)
            upper_support = upper_envelope - upper_floor
        elif self.track_fft_noise_floor:
            detection_floor_db = self._fft_noise_background(envelope, bin_hz, snr_db)
        broad = []
        median_support = envelope - detection_floor_db
        broad_support = median_support
        if stitched_profile:
            # Measure the whole occupied shape before testing its strength.
            # A shallow dip within a raised envelope is not a second signal.
            # Bridging is limited to short holes; genuine quiet gaps stay split.
            broad_support = np.maximum(broad_support, upper_support)
            regions = intervals(broad_support >= 1.5, int(50_000 / bin_hz))
        else:
            regions = intervals(broad_support >= snr_db)
        for left, right in regions:
            if (right-left+1)*bin_hz < self.wide_min_bandwidth_hz:
                continue
            segment = envelope[left:right+1]
            if stitched_profile:
                if np.mean(broad_support[left:right+1] >= 2.5) >= .45:
                    # The upper envelope can extend a sharp step by part of
                    # its window. Refine only the outer edges when there is
                    # independent median support near them, not in the core.
                    half = window//2
                    start = np.flatnonzero(median_support[left:left+half+1] >= 1.5)
                    stop = np.flatnonzero(median_support[right-half:right+1] >= 1.5)
                    if start.size:
                        left += int(start[0])
                    if stop.size:
                        right += int(stop[-1])-half
                    broad.append((left, right))
                continue
            edge_level = float(np.percentile(segment, 90)) - 26.0
            for start, stop in intervals(segment >= edge_level):
                if (stop-start+1)*bin_hz >= self.wide_min_bandwidth_hz:
                    broad.append((left+start, left+stop))
        merged = []
        for left, right in broad:
            if merged:
                prev_left, prev_right = merged[-1]
                gap_hz = (left-prev_right-1)*bin_hz
                notch_limit = min(250_000, .05*min(prev_right-prev_left+1, right-left+1)*bin_hz)
                level_difference = abs(float(np.median(envelope[prev_left:prev_right+1]))
                                       - float(np.median(envelope[left:right+1])))
                valley = broad_support[prev_right+1:left]
                raised_valley = not stitched_profile or not len(valley) or np.mean(valley >= .75) >= .75
                if gap_hz <= notch_limit and level_difference <= 6.0 and raised_valley:
                    merged[-1] = (prev_left, right)
                    continue
            merged.append((left, right))

        # A single quietest-bin floor underestimates coloured noise / residual
        # skirts elsewhere in the band. Estimate a local lower population in
        # bounded blocks, without a large rolling-window allocation.
        noise_block = max(16, int(round(1_000_000 / bin_hz)))
        anchors, floors = [], []
        for start in range(0, len(values), noise_block):
            stop = min(len(values), start+noise_block)
            anchors.append((start+stop-1)/2)
            floors.append(float(np.percentile(levels_db[start:stop], 20)))
        local_noise = np.maximum(detection_floor_db, np.interp(np.arange(len(values)), anchors, floors))
        active = levels_db >= local_noise + snr_db
        usable_training = np.ones(len(values), dtype=bool) if receiver_profile else None
        for left, right in merged:
            # Exclude transition skirts from becoming secondary detections.
            margin = max(1, window)
            occupied = slice(max(0, left-margin), right+margin+1)
            active[occupied] = False
            if usable_training is not None:
                usable_training[occupied] = False
        if stitched_profile:
            # Refer the gate to the upper noise population, not to the many
            # low bins underneath it. Train only where the envelope is quiet.
            training = np.abs(broad_support) <= 1.5
            if usable_training is not None:
                training &= usable_training
            residuals = levels_db[training] - detection_floor_db[training]
            ripple = max(0.0, float(np.percentile(residuals, 95))) if residuals.size else 0.0
            gate_floor = detection_floor_db + ripple
            supported_peaks = np.median(np.lib.stride_tricks.sliding_window_view(
                np.pad(levels_db, 1, mode='edge'), 3), axis=1)
            broad_regions = set(merged)
        narrow_components = []
        for left, right in intervals(active, int(np.ceil(self.merge_gap_hz / bin_hz))):
            if right - left + 1 < self.min_bins:
                continue
            local = levels_db[left:right+1]
            # Remove strong-carrier skirts and re-segment valleys, rather than
            # counting the entire noise-threshold footprint as signal bandwidth.
            threshold = np.maximum(local_noise[left:right+1] + snr_db, float(local.max()) - 26.0)
            for start, stop in intervals(local >= threshold,
                                         int(np.ceil(self.merge_gap_hz / bin_hz))):
                if stop-start+1 >= self.min_bins:
                    narrow_components.append((left+start, left+stop))
        if receiver_profile and narrow_peak_gate is not None:
            narrow_components = self._group_receiver_components(
                narrow_components, levels_db, local_noise, bin_hz, narrow_peak_gate[0], snr_db)
        measured = merged + narrow_components
        # A modulated emission can present several tall carriers with a raised
        # valley between them.  The narrow threshold deliberately resolves the
        # individual carriers, then this optional pass restores one occupied
        # signal only when the bridge itself is real energy (not quiet space).
        if self.component_merge_gap_hz and not receiver_profile:
            clustered = []
            bridge_level = noise_floor_db + max(6.0, snr_db)
            for left, right in sorted(measured):
                if clustered:
                    previous_left, previous_right = clustered[-1]
                    gap = left - previous_right - 1
                    gap_hz = gap * bin_hz
                    if 0 < gap_hz <= self.component_merge_gap_hz:
                        bridge = levels_db[previous_right + 1:left]
                        # Use the upper part of the bridge: it admits a shaped
                        # emission with ripple, while a noise-only channel gap
                        # remains below this level.
                        if bridge.size and float(np.percentile(bridge, 75)) >= bridge_level:
                            clustered[-1] = (previous_left, right)
                            continue
                clustered.append((left, right))
            measured = clustered

        candidates = []
        for left, right in measured:
            # FFT values live at bin centres. Symmetric half-bin edges make
            # centre +/- bandwidth/2 exactly reproduce the measured interval.
            frequency = center_hz - bandwidth_hz/2 + (left+right)*bin_hz/2
            width = (right-left+1)*bin_hz
            if narrow_peak_gate is not None:
                max_narrow_hz, min_peak_db = narrow_peak_gate
                if stitched_profile:
                    # Gate a grouped plateau once using its envelope. Peaks
                    # inside a rejected plateau cannot become narrow tasks.
                    if (left, right) in broad_regions:
                        # Compare the same statistic on both sides of the
                        # gate. A median signal envelope versus raw-bin P95
                        # background used to over-penalize weak broad signals.
                        # Require a raised portion of the group, not the
                        # strongest frequency or a single processing window.
                        margin = float(np.percentile(upper_support[left:right+1], 80))
                    else:
                        margin = (supported_peaks[left:right+1] - gate_floor[left:right+1]).max()
                    if margin + 1e-8 < min_peak_db:
                        continue
                elif round(width) <= max_narrow_hz:
                    estimated_noise = local_noise[left:right+1]
                    if receiver_profile:
                        background = self._ordered_background(levels_db, usable_training, left, right, bin_hz)
                        estimated_noise = np.maximum(estimated_noise, background)
                    peak_above_noise = (levels_db[left:right+1] - estimated_noise).max()
                    if peak_above_noise < min_peak_db:
                        continue
            candidates.append((float(values[left:right+1].max()), frequency, width))
        candidates.sort(reverse=True, key=lambda item: item[0])
        targets = []
        for sequence, (_, frequency, width) in enumerate(candidates[:max_targets]):
            freq = int(round(frequency))
            if -BASEBAND_LIMIT_HZ <= freq < BASEBAND_LIMIT_HZ:
                targets.append(Target(target_type, sequence, freq, int(round(width)), int(round(bandwidth_hz))))
        return targets

    def _detect_wide_obw(
        self,
        values: np.ndarray,
        center_hz: float,
        bandwidth_hz: float,
        max_targets: int,
    ) -> list[Target]:
        """Find wide emissions by filter-aware 99% occupied bandwidth.

        This mirrors the measurement approach used by spectrum analysers:
        select the usable passband first, then find the two frequencies that
        leave equal residual integrated power outside the requested OBW.
        A threshold crossing is intentionally not used to define wide-signal
        bandwidth because modulation ripple would fragment one emission.
        """
        if max_targets < 1:
            return []
        levels_db = 10.0 * np.log10(np.maximum(values, np.finfo(np.float64).tiny))
        relative_db = levels_db - float(levels_db.max())
        indices = np.flatnonzero(relative_db >= -30.0)
        if not indices.size:
            return []
        groups: list[tuple[int, int]] = []
        start = last = int(indices[0])
        for index in indices[1:]:
            index = int(index)
            if index == last + 1:
                last = index
            else:
                groups.append((start, last))
                start = last = index
        groups.append((start, last))

        bin_hz = bandwidth_hz / len(values)
        candidates: list[tuple[float, float, float]] = []
        for start, stop in groups:
            if (
                stop - start + 1 < self.min_bins
                or (stop - start + 1) * bin_hz < self.wide_min_bandwidth_hz
            ):
                continue
            band_power = values[start:stop + 1]
            total_power = float(band_power.sum())
            if total_power <= 0.0:
                continue
            cumulative = np.cumsum(band_power, dtype=np.float64)
            tail_power = (1.0 - self.occupied_bandwidth_percent) * total_power / 2.0
            left = start + int(np.searchsorted(cumulative, tail_power, side="left"))
            right = start + int(np.searchsorted(cumulative, total_power - tail_power, side="left"))
            right = min(right, stop)
            occupied_hz = max(bin_hz, (right - left + 1) * bin_hz)
            guard_hz = min(
                self.max_guard_hz,
                max(self.min_guard_hz, occupied_hz * self.relative_guard),
            )
            left = max(0, left - int(np.ceil(guard_hz / bin_hz)))
            right = min(len(values) - 1, right + int(np.ceil(guard_hz / bin_hz)))
            frequency = center_hz - bandwidth_hz / 2.0 + (left + right + 1) * bin_hz / 2.0
            width = max(bin_hz, (right - left + 1) * bin_hz)
            candidates.append((total_power, frequency, width))

        candidates.sort(reverse=True, key=lambda item: item[0])
        targets = []
        for sequence, (_, frequency, width) in enumerate(candidates[:max_targets]):
            freq = int(round(frequency))
            if -BASEBAND_LIMIT_HZ <= freq < BASEBAND_LIMIT_HZ:
                targets.append(Target("wide", sequence, freq, int(round(width)), int(round(bandwidth_hz))))
        return targets


def build_target_batch(targets: list[Target]) -> bytes:
    """Build the exact PCR1 H2C1 batch. Empty means one canonical Type-02 record."""
    if not targets:
        targets = [Target("narrow", 0, 0, 0, 0)]
    if len(targets) > MAX_WIDE_TARGETS + MAX_NARROW_TARGETS:
        raise ValueError("too many targets")
    for kind, limit in (("wide", MAX_WIDE_TARGETS), ("narrow", MAX_NARROW_TARGETS)):
        group = [t for t in targets if t.target_type == kind]
        if len(group) > limit or len({t.sequence for t in group}) != len(group):
            raise ValueError("too many or duplicate target slots")
        if any(not 0 <= t.sequence < limit for t in group):
            raise ValueError("target slot outside channel capacity")
    records = []
    for target in targets:
        if target.target_type not in ("wide", "narrow"):
            raise ValueError("target_type must be wide or narrow")
        if not -BASEBAND_LIMIT_HZ <= target.center_hz < BASEBAND_LIMIT_HZ:
            raise ValueError("target centre outside baseband")
        if target.bandwidth_hz == 0:
            if target != Target("narrow", 0, 0, 0, 0):
                raise ValueError("only canonical empty target may have zero bandwidth")
        elif target.bandwidth_hz < 1 or (target.target_type == "narrow" and target.bandwidth_hz > 20_000_000) or (target.target_type == "wide" and target.bandwidth_hz <= 20_000_000):
            raise ValueError("invalid target bandwidth")
        record = bytearray(TARGET_RECORD_BYTES)
        struct.pack_into("<I", record, 0, SYNC_WORD)
        record[4] = 0x01 if target.target_type == "wide" else 0x02
        struct.pack_into("<I", record, 5, TARGET_MESSAGE_LENGTH)
        record[9] = target.sequence
        struct.pack_into("<i", record, 10, target.center_hz)
        struct.pack_into("<I", record, 14, target.bandwidth_hz)
        struct.pack_into("<I", record, 18, target.sample_rate_hz)
        records.append(bytes(record))
    return b"".join(records)


def send_target_batch(targets: list[Target], device: str = H2C_TARGET_DEVICE) -> int:
    """Write all targets exactly once; FPGA treats one write as one target set."""
    packet = build_target_batch(targets)
    allocation = ((len(packet) + mmap.PAGESIZE - 1) // mmap.PAGESIZE) * mmap.PAGESIZE
    mapping = mmap.mmap(-1, allocation, access=mmap.ACCESS_WRITE)
    view = memoryview(mapping)[:len(packet)]
    try:
        mapping[:len(packet)] = packet
        fd = os.open(device, os.O_WRONLY | O_SYNC)
        try:
            written = os.write(fd, view)
        finally:
            os.close(fd)
        if written != len(packet):
            raise RuntimeError(f"H2C1 short write {written}/{len(packet)} bytes")
        return written
    finally:
        view.release()
        mapping.close()


class SpectrumDDCClosedLoop:
    """Single-process owner of spectrum input, target H2C1 and DDC IQ output."""

    def __init__(
        self,
        detector: Optional[EnergyDetector] = None,
        target_filter: Optional[TargetFilter] = None,
        target_interval_s: float = 0.25,
        queue_size: int = 64,
        iq_timeout_s: float = 30.0,
    ):
        self.detector = detector or EnergyDetector()
        self.target_filter = target_filter or TargetFilter()
        self.target_interval_s = target_interval_s
        self._iq_rate_multiplier = 4.0
        self._queue: Queue[FPGASpectrumMessage] = Queue(maxsize=queue_size)
        self._narrow_assembler = NarrowSpectrumAssembler()
        self._iq_queue: Queue[IQPacket] = Queue(maxsize=16)
        self._running = False
        self._threads: list[threading.Thread] = []
        self._error_callback: Optional[Callable[[Exception], None]] = None
        self._iq_callback: Optional[Callable[[IQPacket], None]] = None
        self._latest_targets: dict[tuple[str, int], list[Target]] = {}
        self._latest_detected: dict[tuple[str, int], list[Target]] = {}
        self._last_sent: tuple[Target, ...] = ()
        self._last_send_s = 0.0
        self._lock = threading.Lock()
        self._send_lock = threading.Lock()
        from recognition_schedule import RecognitionSchedule
        self._iq_timeout_s = iq_timeout_s
        self._schedule = RecognitionSchedule(timeout_s=iq_timeout_s)
        self._stats = {"spectrum_ok": 0, "signal_ok": 0, "bad_crc": 0, "drops": 0, "bytes_dropped": 0, "target_batches": 0, "iq_packets": 0}

    def set_error_callback(self, callback: Callable[[Exception], None]) -> None:
        self._error_callback = callback

    def set_iq_callback(self, callback: Callable[[IQPacket], None]) -> None:
        """Synchronous callback: return only after recognition/result persistence.

        For an asynchronous GPU consumer, use get_iq_packet() and explicitly
        complete_iq_recognition() after that packet has a saved result.
        """
        self._iq_callback = callback

    def set_detector_snr_db(self, snr_db: float) -> None:
        """Set the live energy-detection threshold; takes effect next frame."""
        self.detector.set_snr_db(snr_db)

    def set_iq_rate_multiplier(self, multiplier: float) -> None:
        if not np.isfinite(multiplier) or not 3 <= multiplier <= 4:
            raise ValueError('IQ采样率倍数必须在3～4之间')
        with self._lock:
            self._iq_rate_multiplier = float(multiplier)

    def set_bandwidth_filter(
        self,
        minimum_hz: Optional[float],
        maximum_hz: Optional[float],
    ) -> None:
        """Update eligibility at the next round; never overwrite in-flight slots."""
        if minimum_hz is not None and minimum_hz < 0:
            raise ValueError("minimum bandwidth must not be negative")
        if maximum_hz is not None and maximum_hz < 0:
            raise ValueError("maximum bandwidth must not be negative")
        if minimum_hz is not None and maximum_hz is not None and minimum_hz > maximum_hz:
            raise ValueError("minimum bandwidth must not exceed maximum bandwidth")
        with self._lock:
            self.target_filter = TargetFilter(minimum_hz, maximum_hz)
            self._latest_targets = {
                key: [target for target in detected if self.target_filter.allows(target)]
                for key, detected in self._latest_detected.items()
            }

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        print(
            "[FPGA] starting closed loop: C2H0/C2H1 spectrum, "
            "C2H2/C2H3 IQ, H2C1 targets",
            flush=True,
        )
        from recognition_schedule import RecognitionSchedule
        self._schedule = RecognitionSchedule(timeout_s=self._iq_timeout_s)
        for name, fn in (("WideSpectrum", self._wide_loop), ("NarrowSpectrum", self._narrow_loop), ("WideIQ", lambda: self._iq_loop("wide")), ("NarrowIQ", lambda: self._iq_loop("narrow")), ("TargetScheduler", self._target_loop)):
            thread = threading.Thread(target=self._guarded, args=(fn,), name=name, daemon=True)
            thread.start()
            self._threads.append(thread)

    def stop(self) -> None:
        self._running = False
        self._send_targets([])
        for thread in self._threads:
            thread.join(timeout=1.0)
        self._threads.clear()

    def get_message(self, timeout: float = 0.0) -> Optional[FPGASpectrumMessage]:
        try:
            return self._queue.get(timeout=timeout) if timeout > 0 else self._queue.get_nowait()
        except Empty:
            return None

    def get_iq_packet(self, timeout: float = 0.0) -> Optional[IQPacket]:
        """Fetch a ready lane; fetching/queuing never acknowledges recognition."""
        try:
            return self._iq_queue.get(timeout=timeout) if timeout > 0 else self._iq_queue.get_nowait()
        except Empty:
            return None

    def complete_iq_recognition(self, iq: IQPacket) -> bool:
        """Acknowledge a successful, persisted result before slots can be reused."""
        with self._send_lock:
            key = (iq.target_type, iq.sequence)
            if self._schedule.received.get(key) is not iq or not self._schedule.complete(iq):
                return False
            self._stats['iq_results'] = self._stats.get('iq_results', 0)+1
        self._maybe_send_targets()
        return True

    def get_stats(self) -> dict:
        return dict(self._stats)

    def _guarded(self, fn: Callable[[], None]) -> None:
        try:
            fn()
        except Exception as exc:
            print(
                f"[FPGA ERROR] {threading.current_thread().name}: "
                f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}",
                file=sys.stderr,
                flush=True,
            )
            if self._running and self._error_callback:
                self._error_callback(exc)

    def _push(self, queue: Queue, item: object) -> None:
        try:
            queue.put_nowait(item)
        except Full:
            try:
                queue.get_nowait()
            except Empty:
                pass
            self._stats["drops"] += 1
            queue.put_nowait(item)

    def _wide_loop(self) -> None:
        reader = StreamPacketReader(WIDE_DEVICE, WIDE_PACKET_BYTES, parse_wide_packet)
        try:
            while self._running:
                header, power = reader.next()
                self._handle_spectrum(header, power, "wide")
        finally:
            reader.close()

    def _narrow_loop(self) -> None:
        reader = StreamPacketReader(
            NARROW_DEVICE, NARROW_PACKET_BYTES, parse_narrow_packet,
            page_aligned=True,
        )
        try:
            while self._running:
                header, power = reader.next()
                assembled = self._narrow_assembler.add(header, power)
                if assembled is None:
                    continue
                frequency_hz, assembled_power = assembled
                # The C2H1 header belongs to one 12.8 MHz channel only.  Once
                # Main0..31 and Shift0..31 have been assembled, this synthetic
                # header describes the true, sorted 409.6 MHz fine spectrum.
                self._handle_spectrum(
                    {
                        "sequence": 0,
                        "center_hz": 0,
                        "bandwidth_hz": SYSTEM_SAMPLE_RATE_HZ,
                        "sample_rate_hz": SYSTEM_SAMPLE_RATE_HZ,
                        "fft_points": assembled_power.size,
                    },
                    assembled_power,
                    "narrow",
                    frequency_hz=frequency_hz,
                )
        finally:
            reader.close()

    def _handle_spectrum(
        self,
        header: dict[str, int],
        power: np.ndarray,
        target_type: str,
        *,
        frequency_hz: Optional[np.ndarray] = None,
    ) -> None:
        peak = max(float(power.max()), np.finfo(np.float64).tiny)
        db = np.maximum(10.0 * np.log10(np.maximum(power.astype(np.float64), np.finfo(np.float64).tiny) / peak), -120.0).astype(np.float32)
        maximum = len(power)  # Capacity limits apply to batches, never detections.
        detected = self.detector.detect(
            power, header["center_hz"], header["bandwidth_hz"], target_type,
            maximum, stream_id=(target_type, header["sequence"]),
        )
        from recognition_schedule import classify_target
        detected = [classify_target(t) for t in detected]
        # Coarse wide detection and stitched fine detection have separate roles.
        detected = [t for t in detected if t.target_type == target_type]
        selected = [
            target
            for target in detected
            if self.target_filter.allows(target)
        ]
        with self._lock:
            self._latest_detected[(target_type, header["sequence"])] = detected
            self._latest_targets[(target_type, header["sequence"])] = selected
        # C2H0 is a coarse analysis path only.  GUI rendering receives C2H1.
        if target_type == "narrow":
            message = FPGASpectrumMessage(
                center_freq_hz=header["center_hz"],
                bandwidth_hz=header["bandwidth_hz"],
                fft_points=header["fft_points"],
                samples=db,
                crc_ok=True,
                target_type=target_type,
                sequence=header["sequence"],
                detected_targets=tuple(detected),
                selected_targets=tuple(selected),
                raw_power=power,
                _power_db=db,
                _frequency_hz=frequency_hz,
            )
            self._push(self._queue, message)
            print(
                f"[FPGA] C2H1 assembled: bins={power.size}, "
                f"range={frequency_hz[0] / 1e6:.3f}..{frequency_hz[-1] / 1e6:.3f} MHz, "
                f"detected={len(detected)}, IQ-selected={len(selected)}",
                flush=True,
            )
        else:
            if self._stats["spectrum_ok"] < 3:
                print(
                    f"[FPGA] C2H0 wide spectrum: peak={int(power.max())}, "
                    f"detected={len(detected)}, IQ-selected={len(selected)}",
                    flush=True,
                )
            # C2H0 is not the primary GUI source, but it is delivered as a
            # reference trace so the user can validate C2H1 channel stitching.
            self._push(
                self._queue,
                FPGASpectrumMessage(
                    center_freq_hz=header["center_hz"],
                    bandwidth_hz=header["bandwidth_hz"],
                    fft_points=header["fft_points"],
                    samples=db,
                    crc_ok=True,
                    target_type="wide",
                    sequence=header["sequence"],
                    detected_targets=tuple(detected),
                    selected_targets=tuple(selected),
                    raw_power=power,
                    _power_db=db,
                ),
            )
        self._stats["spectrum_ok"] += 1
        self._maybe_send_targets()

    def _maybe_send_targets(self) -> None:
        now = time.monotonic()
        if now - self._last_send_s >= self.target_interval_s:
            self._send_current_targets()

    def _send_current_targets(self) -> None:
        with self._send_lock:
            if not self._running:
                return
            self._schedule.check_timeout()
            with self._lock:
                all_targets = [t for group in self._latest_detected.values() for t in group]
                selected_filter = self.target_filter
                multiplier = self._iq_rate_multiplier
            from ddc_rates import prepare_targets
            all_targets, rejected = prepare_targets(all_targets, SYSTEM_SAMPLE_RATE_HZ, multiplier)
            self._stats['iq_rate_rejected'] = len(rejected)
            batch = self._schedule.next_batch(all_targets, selected_filter)
            if batch is None or (not batch and not self._last_sent):
                return
            try:
                send_target_batch(list(batch))
            except Exception:
                self._schedule.halted = True
                raise
            self._last_sent, self._last_send_s = batch, time.monotonic()
            self._stats.update(target_batches=self._stats['target_batches']+1,
                               signal_ok=len(batch), recognition_round=self._schedule.round,
                               recognition_batch=self._schedule.index,
                               recognition_batches=len(self._schedule.batches))

    def _target_loop(self):
        while self._running:
            self._maybe_send_targets()
            time.sleep(.05)

    def _send_targets(self, targets: list[Target]) -> None:
        with self._send_lock:
            canonical = tuple(targets)
            if canonical == self._last_sent:
                return
            send_target_batch(targets)
            self._last_sent, self._last_send_s = canonical, time.monotonic()
            self._stats["target_batches"] += 1
            self._stats["signal_ok"] = len(targets)

    def _iq_loop(self, target_type: str) -> None:
        device = WIDE_IQ_DEVICE if target_type == "wide" else NARROW_IQ_DEVICE
        reader = StreamPacketReader(
            device,
            IQ_PACKET_BYTES,
            lambda packet: parse_iq_packet(packet, target_type),
            packet_mode=True,
            page_aligned=True,
        )
        try:
            while self._running:
                iq = reader.next()
                with self._send_lock:
                    if not self._schedule.receive(iq):
                        continue  # Duplicate, old batch, wrong slot or incomplete payload.
                if self._iq_callback:
                    try:
                        self._iq_callback(iq)
                    except Exception:
                        with self._send_lock:
                            self._schedule.halted = True
                        raise
                    self.complete_iq_recognition(iq)
                else:
                    # Backpressure: do not drop an unrecognised 4 MiB payload.
                    while self._running:
                        try:
                            self._iq_queue.put(iq, timeout=.1)
                            break
                        except Full:
                            continue
                    if not self._running:
                        break
                self._stats["iq_packets"] += 1
        finally:
            reader.close()
