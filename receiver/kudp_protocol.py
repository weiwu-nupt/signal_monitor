"""KUDP1 framing and bounded spectrum reassembly from the board reference."""
from __future__ import annotations

import math
import struct
import time
from dataclasses import dataclass, field

MAGIC = 0x5044554B
VERSION = 1
WB, NB, RESULT, SUBSCRIBE, ACK = range(1, 6)
CONTROL_CHANNEL = 0xFFFF
HEADER = struct.Struct("<IBBHIIHHHHII")
HEADER_BYTES = HEADER.size
FRAGMENT_BYTES = 1440
MAX_DATAGRAM_BYTES = HEADER_BYTES + FRAGMENT_BYTES
WB_BYTES = 65568
NB_CHANNEL_BYTES = 131104
NB_CHANNELS = 64
NB_SNAPSHOT_BYTES = NB_CHANNEL_BYTES * NB_CHANNELS
RESULT_MAX_BYTES = 130 * 32
ACK_BODY = struct.Struct("<IIII")
ACK_APPLIED, ACK_REJECTED, ACK_BUSY, ACK_PROTOCOL_ERROR = range(4)


class ProtocolError(ValueError):
    """UDP分片报文或重组后的原始消息不符合协议规范。"""




def newer_u32(value: int, reference: int) -> bool:
    """按32位无符号模回绕规则判断value是否比reference更新。"""
    return 0 < ((value - reference) & 0xFFFFFFFF) < 0x80000000


@dataclass(frozen=True)
class Fragment:
    """KUDP单个分片报文数据结构。"""

    kind: int
    session: int
    message_id: int
    channel: int
    index: int
    count: int
    total_len: int
    offset: int
    payload: bytes

    def validate(self) -> None:
        """校验分片头部字段与净荷切片长度是否合法。"""
        if self.kind not in (WB, NB, RESULT, SUBSCRIBE, ACK):
            raise ProtocolError("unknown KUDP type")
        if not 0 <= self.session <= 0xFFFFFFFF or not 0 <= self.message_id <= 0xFFFFFFFF:
            raise ProtocolError("session/message_id must be uint32")
        if self.kind == NB:
            if not 0 <= self.channel < NB_CHANNELS or self.total_len != NB_CHANNEL_BYTES:
                raise ProtocolError("NB channel or length is invalid")
        elif self.channel != CONTROL_CHANNEL:
            raise ProtocolError("WB/control channel must be 0xFFFF")
        if self.kind == WB and self.total_len != WB_BYTES:
            raise ProtocolError("WB length must be 65568")
        if self.kind == RESULT and (not 32 <= self.total_len <= RESULT_MAX_BYTES or self.total_len % 32):
            raise ProtocolError("RESULT must contain 1..130 physical 32-byte records")
        if self.kind == SUBSCRIBE and self.total_len != 4:
            raise ProtocolError("SUBSCRIBE body must be uint32")
        if self.kind == ACK and self.total_len != ACK_BODY.size:
            raise ProtocolError("ACK body must contain four uint32 words")
        expected_count = math.ceil(self.total_len / FRAGMENT_BYTES)
        if self.count != expected_count or not 0 <= self.index < self.count:
            raise ProtocolError("fragment count/index does not match fixed 1440-byte slicing")
        if self.offset != self.index * FRAGMENT_BYTES:
            raise ProtocolError("fragment offset does not match index")
        expected_len = min(FRAGMENT_BYTES, self.total_len - self.offset)
        if len(self.payload) != expected_len:
            raise ProtocolError("fragment payload length is invalid")
        if self.kind == SUBSCRIBE and struct.unpack("<I", self.payload)[0] & ~3:
            raise ProtocolError("SUBSCRIBE supports only WB/NB mask bits")
        if self.kind == ACK and ACK_BODY.unpack(self.payload)[0] > ACK_PROTOCOL_ERROR:
            raise ProtocolError("unknown ACK status")

    def encode(self) -> bytes:
        """校验并将当前分片打包为线上UDP字节串。"""
        self.validate()
        return HEADER.pack(MAGIC, VERSION, self.kind, 0, self.session,
                           self.message_id, self.channel, self.index, self.count,
                           len(self.payload), self.total_len, self.offset) + self.payload


def decode_datagram(datagram: bytes) -> Fragment:
    """解码单条UDP报文并校验所有KUDP信封字段。"""
    if not HEADER_BYTES <= len(datagram) <= MAX_DATAGRAM_BYTES:
        raise ProtocolError("UDP payload length is outside 32..1472 bytes")
    magic, version, kind, flags, session, message_id, channel, index, count, length, total, offset = HEADER.unpack_from(datagram)
    if magic != MAGIC or version != VERSION or flags != 0:
        raise ProtocolError("bad KUDP magic/version/flags")
    if len(datagram) != HEADER_BYTES + length:
        raise ProtocolError("UDP payload does not match fragment length")
    fragment = Fragment(kind, session, message_id, channel, index, count,
                        total, offset, datagram[HEADER_BYTES:])
    fragment.validate()
    return fragment


def fragment_message(kind: int, session: int, message_id: int, payload: bytes,
                     channel: int = CONTROL_CHANNEL) -> list[bytes]:
    """将一条完整业务消息按1440字节固定步长切分为KUDP报文列表。"""
    count = math.ceil(len(payload) / FRAGMENT_BYTES)
    if not count:
        raise ProtocolError("zero-byte messages are not permitted; use canonical empty RESULT")
    return [Fragment(kind, session, message_id, channel, index, count, len(payload),
                     offset, payload[offset:offset + FRAGMENT_BYTES]).encode()
            for index, offset in enumerate(range(0, len(payload), FRAGMENT_BYTES))]


def subscription_datagram(session: int, message_id: int, mask: int) -> bytes:
    """构造宽窄带频谱订阅续租报文（mask取0..3）。"""
    if mask not in range(4):
        raise ProtocolError("subscription mask must be 0..3")
    return fragment_message(SUBSCRIBE, session, message_id, struct.pack("<I", mask))[0]


def validate_spectrum_payload(kind: int, channel: int, payload: bytes) -> dict:
    """纯标准库校验重组后的原始频谱32字节帧头。"""
    expected = WB_BYTES if kind == WB else NB_CHANNEL_BYTES
    if kind not in (WB, NB) or len(payload) != expected:
        raise ProtocolError("original spectrum message length is invalid")
    sync = struct.unpack_from("<I", payload)[0]
    length = struct.unpack_from("<I", payload, 5)[0]
    center, bandwidth, rate, points = struct.unpack_from("<iIIH", payload, 10)
    if sync != 0x1ACFFC1D or payload[4] != kind or length != expected or any(payload[24:32]):
        raise ProtocolError("original spectrum header is invalid")
    if kind == WB:
        valid = center == 0 and bandwidth == rate == 409600000 and points == 8192
    else:
        valid = payload[9] == channel and bandwidth == rate == 12800000 and points == 16384
    if not valid:
        raise ProtocolError("original spectrum metadata is invalid")
    return {"sequence": payload[9], "center_hz": center, "bandwidth_hz": bandwidth,
            "sample_rate_hz": rate, "fft_points": points, "msg_len": length}


@dataclass(frozen=True)
class SpectrumSnapshot:
    """已完成整组重组的频谱快照（宽带1路或窄带完整64路）。"""

    kind: int
    session: int
    message_id: int
    channels: tuple[bytes, ...]


@dataclass
class _Channel:
    count: int
    total_len: int
    fragments: dict[int, bytes] = field(default_factory=dict)
    complete: bytes | None = None


@dataclass
class _Snapshot:
    created: float
    channels: dict[int, _Channel] = field(default_factory=dict)
    stored_bytes: int = 0
    completed_channels: int = 0


class SpectrumReassembler:
    """有界频谱快照滑动重组窗口，窄带必须凑齐全部64个通道才整组输出。"""

    def __init__(self, session: int, timeout_s: float = 1.0, max_pending: int = 4,
                 max_bytes: int = 18 * 1024 * 1024):
        if not 0 <= session <= 0xFFFFFFFF or timeout_s <= 0 or max_pending < 1 or max_bytes < NB_SNAPSHOT_BYTES:
            raise ValueError("invalid bounded reassembly settings")
        self.session = session
        self.timeout_s = timeout_s
        self.max_pending = max_pending
        self.max_bytes = max_bytes
        self.pending: dict[tuple[int, int], _Snapshot] = {}
        self.floor: dict[int, int] = {}
        self.stored_bytes = 0
        self.dropped = 0
        self._oldest_created = math.inf

    def reset_session(self, session: int) -> None:
        if not 0 <= session <= 0xFFFFFFFF:
            raise ValueError("session must be uint32")
        self.session = session
        self.pending.clear()
        self.floor.clear()
        self.stored_bytes = 0
        self._oldest_created = math.inf

    def _close(self, key: tuple[int, int], completed: bool = False) -> None:
        kind, message_id = key
        if kind not in self.floor or newer_u32(message_id, self.floor[kind]):
            self.floor[kind] = message_id
        for candidate in list(self.pending):
            if candidate[0] == kind and not newer_u32(candidate[1], self.floor[kind]):
                state = self.pending.pop(candidate)
                self.stored_bytes -= state.stored_bytes
                if not (completed and candidate == key):
                    self.dropped += 1
        self._oldest_created = min((state.created for state in self.pending.values()),
                                   default=math.inf)

    def expire(self, now: float | None = None) -> None:
        """清理超过重组等待时限的未完成快照。"""
        now = time.monotonic() if now is None else now
        #仅在最老挂起帧到达超时门限时才拷贝遍历列表，避免逐包扫描开销
        if not self.pending or now - self._oldest_created < self.timeout_s:
            return
        for key, snapshot in list(self.pending.items()):
            if key in self.pending and now - snapshot.created >= self.timeout_s:
                self._close(key)

    def add(self, datagram: bytes, now: float | None = None) -> SpectrumSnapshot | None:
        """解码校验原始UDP报文并将频谱分片送入重组窗口。"""
        return self.add_fragment(decode_datagram(datagram), now)

    def add_fragment(self, fragment: Fragment, now: float | None = None) -> SpectrumSnapshot | None:
        """将已完成结构校验的分片送入重组窗口，凑齐整帧后返回快照。"""
        if fragment.kind not in (WB, NB):
            raise ProtocolError("spectrum reassembler accepts only WB/NB")
        if fragment.session != self.session:
            return None
        now = time.monotonic() if now is None else now
        self.expire(now)
        key = (fragment.kind, fragment.message_id)
        floor = self.floor.get(fragment.kind)
        if floor is not None and not newer_u32(fragment.message_id, floor):
            return None
        if key not in self.pending:
            while len(self.pending) >= self.max_pending:
                self._close(min(self.pending, key=lambda item: self.pending[item].created))
            floor = self.floor.get(fragment.kind)
            if floor is not None and not newer_u32(fragment.message_id, floor):
                return None
            self.pending[key] = _Snapshot(now)
            self._oldest_created = min(self._oldest_created, now)
        snapshot = self.pending[key]
        channel = snapshot.channels.get(fragment.channel)
        if channel is None:
            channel = _Channel(fragment.count, fragment.total_len)
            snapshot.channels[fragment.channel] = channel
        if channel.complete is not None:
            previous = channel.complete[fragment.offset:fragment.offset + len(fragment.payload)]
        else:
            previous = channel.fragments.get(fragment.index)
        if previous is not None:
            if previous != fragment.payload:
                self._close(key)
                raise ProtocolError("conflicting duplicate fragment; snapshot discarded")
            return None
        channel.fragments[fragment.index] = fragment.payload
        snapshot.stored_bytes += len(fragment.payload)
        self.stored_bytes += len(fragment.payload)
        while self.stored_bytes > self.max_bytes:
            self._close(min(self.pending, key=lambda item: self.pending[item].created))
        if key not in self.pending:
            return None
        if len(channel.fragments) != channel.count:
            return None
        payload = b"".join(channel.fragments[index] for index in range(channel.count))
        try:
            validate_spectrum_payload(fragment.kind, fragment.channel, payload)
        except ProtocolError:
            self._close(key)
            raise
        channel.complete = payload
        channel.fragments.clear()
        snapshot.completed_channels += 1
        required_count = 1 if fragment.kind == WB else NB_CHANNELS
        if snapshot.completed_channels != required_count:
            return None
        #按0..63固定顺序导出全部已校验通道数据
        required = (CONTROL_CHANNEL,) if fragment.kind == WB else range(NB_CHANNELS)
        result = SpectrumSnapshot(fragment.kind, self.session, fragment.message_id,
                                  tuple(snapshot.channels[index].complete for index in required))
        self._close(key, completed=True)
        return result
