"""零依赖的 Standard MIDI File (SMF) 读写。

为什么不用 music21 / mido：
    1. 本项目只需要 SMF 的 note / tempo / time-signature 信息，music21 体量大、解析慢（92 首约 1 分钟以上），
       而且它对格式异常的 MIDI 容忍度低，会静默丢音符。
    2. 训练与推理环境应当可复现：只依赖 numpy + torch，避免解析结果随第三方库版本漂移。

支持范围：
    读取：format 0/1（format 2 罕见，逐轨合并）、running status、delta-time 变长编码、
          note-on/note-off、velocity=0 视为 note-off、meta tempo/time-signature/track-name。
    写出：format 1，两个 track（tempo map + 音符）。
不支持：SMPTE 时间基准、SysEx（读取时跳过）、RPN 等控制器语义。
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

__all__ = [
    "Note",
    "TempoChange",
    "TimeSignature",
    "Piece",
    "read_smf",
    "write_smf",
    "write_notes",
    "DEFAULT_PPQ",
]

DEFAULT_PPQ = 480


@dataclass(frozen=True)
class Note:
    """一个音符。时间和时长都以 tick 为单位。"""

    pitch: int
    start: int
    duration: int
    velocity: int
    channel: int = 0

    @property
    def end(self) -> int:
        return self.start + self.duration


@dataclass(frozen=True)
class TempoChange:
    tick: int
    us_per_quarter: int

    @property
    def bpm(self) -> float:
        return 60_000_000.0 / self.us_per_quarter


@dataclass(frozen=True)
class TimeSignature:
    tick: int
    numerator: int
    denominator: int


@dataclass
class Piece:
    """一首曲子的符号表示（与 MIDI 文件解耦，便于缓存与测试）。"""

    notes: List[Note]
    ppq: int = DEFAULT_PPQ
    tempos: List[TempoChange] = field(default_factory=list)
    time_signatures: List[TimeSignature] = field(default_factory=list)
    name: str = ""
    source: str = ""

    def __post_init__(self) -> None:
        self.notes.sort(key=lambda n: (n.start, n.pitch))
        if not self.tempos:
            self.tempos = [TempoChange(0, 500_000)]  # 120 BPM
        if not self.time_signatures:
            self.time_signatures = [TimeSignature(0, 4, 4)]

    # ---- 便捷属性 -------------------------------------------------------
    @property
    def duration_ticks(self) -> int:
        return max((n.end for n in self.notes), default=0)

    @property
    def n_beats(self) -> float:
        """按第一个拍号估算的小节内总拍数，用于统计每小节密度。"""
        return self.duration_ticks / self.ppq

    def pitch_range(self) -> Tuple[int, int]:
        if not self.notes:
            return (0, 0)
        return (min(n.pitch for n in self.notes), max(n.pitch for n in self.notes))

    def tempo_bpm_at(self, tick: int) -> float:
        bpm = 60_000_000.0 / self.tempos[0].us_per_quarter
        for tempo in self.tempos:
            if tempo.tick <= tick:
                bpm = tempo.bpm
            else:
                break
        return bpm

    def to_dict(self) -> Dict:
        return {
            "ppq": self.ppq,
            "name": self.name,
            "source": self.source,
            "notes": [
                [n.pitch, n.start, n.duration, n.velocity, n.channel] for n in self.notes
            ],
            "tempos": [[t.tick, t.us_per_quarter] for t in self.tempos],
            "time_signatures": [
                [t.tick, t.numerator, t.denominator] for t in self.time_signatures
            ],
        }

    @classmethod
    def from_dict(cls, data: Dict) -> "Piece":
        return cls(
            notes=[Note(*row) for row in data["notes"]],
            ppq=int(data["ppq"]),
            tempos=[TempoChange(*row) for row in data["tempos"]],
            time_signatures=[TimeSignature(*row) for row in data["time_signatures"]],
            name=data.get("name", ""),
            source=data.get("source", ""),
        )


# ---------------------------------------------------------------------------
# 读取
# ---------------------------------------------------------------------------
def _read_varlen(buf: bytes, pos: int) -> Tuple[int, int]:
    value = 0
    while True:
        if pos >= len(buf):
            raise ValueError("unexpected end of track while reading varlen")
        byte = buf[pos]
        pos += 1
        value = (value << 7) | (byte & 0x7F)
        if not byte & 0x80:
            return value, pos


def read_smf(
    path: str | Path,
    *,
    skip_channel_10: bool = True,
    apply_sustain_pedal: bool = False,
) -> Piece:
    """解析 SMF 文件。失败时抛 ValueError，调用方可选择跳过该文件。"""
    raw = Path(path).read_bytes()
    if len(raw) < 14 or raw[:4] != b"MThd":
        raise ValueError("not a standard MIDI file (missing MThd)")

    header_len = struct.unpack(">I", raw[4:8])[0]
    fmt, ntrks, division = struct.unpack(">HHH", raw[8:14])
    if division & 0x8000:
        raise ValueError("SMPTE time division is not supported")
    ppq = division

    pos = 8 + header_len
    notes: List[Tuple[int, int, int, int, int]] = []  # (start, end, pitch, vel, ch)
    tempos: List[TempoChange] = []
    time_sigs: List[TimeSignature] = []
    name = Path(path).stem
    has_track_name = False

    for _ in range(ntrks):
        if pos + 8 > len(raw):
            break
        chunk_id = raw[pos : pos + 4]
        chunk_len = struct.unpack(">I", raw[pos + 4 : pos + 8])[0]
        body = raw[pos + 8 : pos + 8 + chunk_len]
        pos += 8 + chunk_len
        if chunk_id != b"MTrk":
            continue

        tick = 0
        status = 0
        i = 0
        # (channel, pitch) -> 等待 note-off 的音符堆栈
        open_notes: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
        # CC64 延音踏板状态与等待抬踏板闭合的音符
        sustain_down: Dict[int, bool] = {}
        sustained: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
        while i < len(body):
            delta, i = _read_varlen(body, i)
            tick += delta
            if i >= len(body):
                break
            byte = body[i]

            if byte & 0x80:  # 显式 status
                i += 1
                if byte == 0xFF:  # meta（不覆盖 running status）
                    if i >= len(body):
                        raise ValueError("unexpected end of track while reading meta event type")
                    meta_type = body[i]
                    i += 1
                    length, i = _read_varlen(body, i)
                    if i + length > len(body):
                        raise ValueError("unexpected end of track while reading meta event data")
                    data = body[i : i + length]
                    i += length
                    if meta_type == 0x51 and length == 3:
                        us = int.from_bytes(data, "big")
                        if 0 < us < 60_000_000:
                            tempos.append(TempoChange(tick, us))
                    elif meta_type == 0x58 and length >= 2:
                        num = data[0]
                        den = 1 << data[1]
                        if num > 0:
                            time_sigs.append(TimeSignature(tick, num, den))
                    elif meta_type == 0x03 and not has_track_name and data:
                        try:
                            decoded = data.decode("utf-8").strip("\x00").strip()
                        except UnicodeDecodeError:
                            decoded = data.decode("latin-1").strip("\x00").strip()
                        if decoded:
                            name = decoded
                            has_track_name = True
                    elif meta_type == 0x2F:
                        break
                    continue
                if byte in (0xF0, 0xF7):  # SysEx，跳过并清除 running status
                    status = 0
                    length, i = _read_varlen(body, i)
                    if i + length > len(body):
                        raise ValueError("unexpected end of track while reading SysEx event")
                    i += length
                    continue
                status = byte
            # 到这里 status 是 channel message
            kind = status & 0xF0
            channel = status & 0x0F

            if kind in (0x80, 0x90, 0xA0, 0xB0, 0xE0):
                if i + 1 >= len(body):
                    break
                d1, d2 = body[i], body[i + 1]
                i += 2
                if kind == 0x90 and d2 > 0:
                    if skip_channel_10 and channel == 9:
                        continue
                    if apply_sustain_pedal:
                        held = sustained.pop((channel, d1), None)
                        if held:
                            for start, vel in held:
                                if tick > start:
                                    notes.append((start, tick, d1, vel, channel))
                    open_notes.setdefault((channel, d1), []).append((tick, d2))
                elif kind == 0x80 or (kind == 0x90 and d2 == 0):
                    stack = open_notes.get((channel, d1))
                    if stack:
                        start, vel = stack.pop(0)
                        if apply_sustain_pedal and sustain_down.get(channel, False):
                            sustained.setdefault((channel, d1), []).append((start, vel))
                        elif tick > start:
                            notes.append((start, tick, d1, vel, channel))
                elif kind == 0xB0 and d1 == 64 and apply_sustain_pedal:
                    is_down = d2 >= 64
                    was_down = sustain_down.get(channel, False)
                    sustain_down[channel] = is_down
                    if was_down and not is_down:
                        for key in [k for k in sustained if k[0] == channel]:
                            _, pitch = key
                            for start, vel in sustained.pop(key):
                                if tick > start:
                                    notes.append((start, tick, pitch, vel, channel))
            elif kind in (0xC0, 0xD0):
                i += 1
            else:
                i += 1  # 未知 status，保守跳一个字节

        # 未闭合的音符：以最后一个已知 tick 收尾（很多 OST 转录文件存在这种情况）
        for (channel, pitch), stack in open_notes.items():
            for start, vel in stack:
                if tick > start:
                    notes.append((start, tick, pitch, vel, channel))
        for (channel, pitch), stack in sustained.items():
            for start, vel in stack:
                if tick > start:
                    notes.append((start, tick, pitch, vel, channel))

    notes.sort(key=lambda n: (n[0], n[2]))
    return Piece(
        notes=[Note(p, s, e - s, v, c) for s, e, p, v, c in notes],
        ppq=ppq,
        tempos=sorted(tempos, key=lambda t: t.tick) or [TempoChange(0, 500_000)],
        time_signatures=sorted(time_sigs, key=lambda t: t.tick)
        or [TimeSignature(0, 4, 4)],
        name=name,
        source=str(path),
    )


# ---------------------------------------------------------------------------
# 写出
# ---------------------------------------------------------------------------
def _varlen(value: int) -> bytes:
    if value < 0:
        raise ValueError("negative delta")
    buf = bytearray([value & 0x7F])
    value >>= 7
    while value:
        buf.append((value & 0x7F) | 0x80)
        value >>= 7
    buf.reverse()
    return bytes(buf)


def _track_chunk(events: Sequence[Tuple[int, int, bytes]]) -> bytes:
    """events: (tick, priority, payload)。priority 小者先写，用于稳定排序。"""
    body = bytearray()
    last = 0
    for tick, _, payload in sorted(events, key=lambda e: (e[0], e[1])):
        body += _varlen(tick - last)
        body += payload
        last = tick
    body += _varlen(0) + b"\xff\x2f\x00"
    return b"MTrk" + struct.pack(">I", len(body)) + bytes(body)


def write_smf(piece: Piece, path: str | Path, *, program: int = 0) -> Path:
    """把 Piece 写成 format-1 MIDI（track0=tempo/拍号，track1=音符）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    tempo_events: List[Tuple[int, int, bytes]] = []
    for tempo in piece.tempos:
        payload = b"\xff\x51\x03" + int(tempo.us_per_quarter).to_bytes(3, "big")
        tempo_events.append((tempo.tick, 0, payload))
    for sig in piece.time_signatures:
        den_pow = max(0, min(7, (sig.denominator.bit_length() - 1)))
        payload = b"\xff\x58\x04" + bytes([sig.numerator, den_pow, 24, 8])
        tempo_events.append((sig.tick, 1, payload))
    if piece.name:
        raw_name = piece.name.encode("utf-8")[:120]
        tempo_events.append((0, 2, b"\xff\x03" + _varlen(len(raw_name)) + raw_name))

    note_events: List[Tuple[int, int, bytes]] = []
    for channel in sorted({n.channel for n in piece.notes} | {0}):
        note_events.append((0, 3, bytes([0xC0 | channel, program])))
    negative = [n for n in piece.notes if n.start < 0]
    if negative:
        raise ValueError(
            f"有 {len(negative)} 个音符起点为负（最小 {min(n.start for n in negative)}），"
            "通常是续写片段解码时起始小节号没扣掉「以 Bar 开头」的那一小节"
        )
    for note in piece.notes:
        pitch = max(0, min(127, int(note.pitch)))
        vel = max(1, min(127, int(note.velocity)))
        ch = note.channel & 0x0F
        # 同 tick 时 note-off(priority 1) 先于 note-on(priority 2)，避免零长音符
        note_events.append((note.start, 2, bytes([0x90 | ch, pitch, vel])))
        note_events.append((note.end, 1, bytes([0x80 | ch, pitch, 0])))

    header = b"MThd" + struct.pack(">IHHH", 6, 1, 2, piece.ppq)
    data = header + _track_chunk(tempo_events) + _track_chunk(note_events)
    path.write_bytes(data)
    return path


def write_notes(
    notes: Iterable[Note],
    path: str | Path,
    *,
    ppq: int = DEFAULT_PPQ,
    bpm: float = 120.0,
    name: str = "generated",
) -> Path:
    """最常用的写出入口：给一串音符，直接落成可播放的 MIDI。"""
    piece = Piece(
        notes=list(notes),
        ppq=ppq,
        tempos=[TempoChange(0, int(60_000_000 / bpm))],
        name=name,
    )
    return write_smf(piece, path)
