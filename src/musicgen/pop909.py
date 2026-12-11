"""POP909 数据集真实节拍对齐、CC64 延音踏板展开与空小节压缩。

POP909 的原始 MIDI 文件存在三个会影响 REMI 预训练质量的问题：
    1. 617/909 首 MIDI 头部拍号被写成 ``1/4``，且含音频同步前导偏移（如 ``001.mid``
       首拍在 ``0.055333s`` = 40 ticks，导致所有音符整体偏离 1/16 网格 1/3 格）；
    2. 365/909 首含多段 tempo map 变化（最多 178 段），直接按 raw tick 量化会漂移；
    3. 832/909 首广泛使用 CC64 延音踏板，忽略踏板会导致 1 格极短音暴涨至 34.5%。

本模块仅依赖 Python 标准库与仓库既有 ``musicgen`` 模块，完成：
    - 精确分段积分 MIDI tempo map（``ticks_to_seconds``）；
    - 解析 ``beat_midi.txt`` 的三列结构（时间 / 半小节或三拍强拍 / 四拍强拍），
      推断真实拍号（4/4、3/4、2/4）并处理开头弱起拍（anacrusis）；
    - 将所有强拍严格锚定到 ``bar_idx * beats_per_bar * target_ppq``，对音符起止时间
      做分段线性插值并保持局部节拍比例不失真；
    - 启用 ``read_smf(..., apply_sustain_pedal=True)`` 展开 CC64 延音踏板；
    - 压缩曲首空白小节与曲中超过 ``max_consecutive_empty`` 的连续全休止空小节
      （呼应 NotaGen §3.1，避免空小节退化）。
"""

from __future__ import annotations

import bisect
import collections
import math
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

from .events import CANONICAL_PPQ, DEFAULT_STEPS_PER_BEAT
from .midi_io import Note, Piece, TempoChange, TimeSignature, read_smf

__all__ = [
    "AlignStats",
    "ticks_to_seconds",
    "parse_beat_midi",
    "assign_beat_indices",
    "seconds_to_beat_position",
    "grid_fit_ratio",
    "compress_empty_bars",
    "align_piece_to_beats",
    "load_pop909_piece",
]

DEFAULT_US_PER_QUARTER = 500_000  # 120 BPM（SMF 默认值）
DEFAULT_GRID_TOL_STEPS = 0.15


@dataclass
class AlignStats:
    """单首 POP909 曲目的节拍对齐与清洗审计统计。"""

    song_id: str
    n_notes: int
    n_beats: int
    n_downbeats: int
    beats_per_bar: int
    inferred_bpm: float
    first_beat_sec: float
    anacrusis_beats: int
    grid_fit_before: float
    grid_fit_after: float
    grid_tol_steps: float = DEFAULT_GRID_TOL_STEPS
    removed_leading_bars: int = 0
    removed_middle_empty_bars: int = 0
    sustain_applied: bool = True


# ---------------------------------------------------------------------------
# Tempo map 分段积分：tick -> seconds
# ---------------------------------------------------------------------------
def _normalize_tempos(tempos: Sequence[TempoChange]) -> List[TempoChange]:
    """按 tick 排序并去重（同 tick 保留后写入者），确保 tick=0 处有初始速度。"""
    if not tempos:
        return [TempoChange(0, DEFAULT_US_PER_QUARTER)]
    ordered = sorted(tempos, key=lambda tc: tc.tick)
    deduped: List[TempoChange] = []
    for tc in ordered:
        if deduped and deduped[-1].tick == tc.tick:
            deduped[-1] = tc
        else:
            deduped.append(tc)
    if deduped[0].tick > 0:
        deduped.insert(0, TempoChange(0, DEFAULT_US_PER_QUARTER))
    return deduped


class _TempoMap:
    """预计算每段 tempo 起点的累计秒数，支持 O(log M) 批量转换 tick -> seconds。"""

    def __init__(self, ppq: int, tempos: Sequence[TempoChange]) -> None:
        if ppq <= 0:
            raise ValueError(f"ppq 必须为正整数，收到 {ppq}")
        self.ppq = float(ppq)
        norm = _normalize_tempos(tempos)
        self.ticks: List[int] = [tc.tick for tc in norm]
        self.us_per_quarter: List[int] = [tc.us_per_quarter for tc in norm]
        self.cum_secs: List[float] = [0.0]
        acc = 0.0
        for i in range(1, len(norm)):
            dtick = self.ticks[i] - self.ticks[i - 1]
            acc += (dtick / self.ppq) * (self.us_per_quarter[i - 1] / 1_000_000.0)
            self.cum_secs.append(acc)

    def to_seconds(self, tick: int | float) -> float:
        if tick <= self.ticks[0]:
            return ((tick - self.ticks[0]) / self.ppq) * (self.us_per_quarter[0] / 1_000_000.0)
        idx = bisect.bisect_right(self.ticks, tick) - 1
        dtick = tick - self.ticks[idx]
        return self.cum_secs[idx] + (dtick / self.ppq) * (self.us_per_quarter[idx] / 1_000_000.0)


def ticks_to_seconds(
    tick: int | float,
    ppq: int,
    tempos: Sequence[TempoChange],
) -> float:
    """精确分段积分 MIDI tempo map，将任意 tick 转换为秒。"""
    if ppq <= 0:
        raise ValueError(f"ppq 必须为正整数，收到 {ppq}")
    norm = _normalize_tempos(tempos)
    if tick <= norm[0].tick:
        return ((tick - norm[0].tick) / float(ppq)) * (norm[0].us_per_quarter / 1_000_000.0)

    seconds = 0.0
    prev_tick = norm[0].tick
    prev_us = norm[0].us_per_quarter
    for tc in norm[1:]:
        if tc.tick >= tick:
            break
        seconds += ((tc.tick - prev_tick) / float(ppq)) * (prev_us / 1_000_000.0)
        prev_tick = tc.tick
        prev_us = tc.us_per_quarter
    seconds += ((tick - prev_tick) / float(ppq)) * (prev_us / 1_000_000.0)
    return seconds


# ---------------------------------------------------------------------------
# beat_midi.txt 解析与节拍序号映射
# ---------------------------------------------------------------------------
def _modal_gap(indices: Sequence[int]) -> int:
    """返回相邻强拍索引差分的众数；不足两个强拍时返回 0。"""
    if len(indices) < 2:
        return 0
    gaps = [indices[i + 1] - indices[i] for i in range(len(indices) - 1) if indices[i + 1] > indices[i]]
    if not gaps:
        return 0
    counts = collections.Counter(gaps)
    max_freq = max(counts.values())
    candidates = [g for g, c in counts.items() if c == max_freq]
    for preferred in (4, 3, 2):
        if preferred in candidates:
            return preferred
    return min(candidates)


def parse_beat_midi(path: str | Path) -> Tuple[List[float], List[bool], int]:
    """解析 POP909 ``beat_midi.txt``。

    POP909 实测格式为三列（空格分隔）：
        - 第 1 列：MIDI 时间轴下的拍点时间（秒）；
        - 第 2 列：次级小节强拍标记（4/4 曲目中每 2 拍为 1.0；3/4 曲目中每 3 拍为 1.0）；
        - 第 3 列：四拍/六拍强拍标记（4/4 曲目中每 4 拍为 1.0，即真实 4/4 小节强拍；
          3/4 曲目中每 6 拍为 1.0，代表两小节超节拍 hypermeter）。

    同时也兼容两列格式（``time downbeat_flag`` 或 ``time beat_order``，如 1/2/3/4）。

    Returns:
        ``(beat_times_sec, is_downbeat_flags, inferred_beats_per_bar)``
    """
    lines = [
        ln.strip()
        for ln in Path(path).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    if len(lines) < 2:
        raise ValueError(f"beat_midi.txt 拍点数不足（至少需要 2 拍）: {path}")

    rows = [ln.split() for ln in lines]
    times = [float(r[0]) for r in rows]
    for i in range(len(times) - 1):
        if times[i + 1] <= times[i]:
            raise ValueError(
                f"beat_midi.txt 时间非严格递增（第 {i} 行 {times[i]} -> {times[i + 1]}）: {path}"
            )

    min_cols = min(len(r) for r in rows)
    if min_cols >= 3:
        c2 = [int(round(float(r[1]))) for r in rows]
        c3 = [int(round(float(r[2]))) for r in rows]
        idx2 = [i for i, v in enumerate(c2) if v == 1]
        idx3 = [i for i, v in enumerate(c3) if v == 1]
        g2 = _modal_gap(idx2)
        g3 = _modal_gap(idx3)

        # 3/4 拍（POP909 中 29 首三拍子：col2 每 3 拍为 1.0，col3 每 6 拍为 1.0）
        if g2 == 3 and g3 in (0, 6):
            return times, [v == 1 for v in c2], 3
        # 4/4（POP909 中 880 首：col2 每 2 拍、col3 每 4 拍）或 col3 直接标出 2/3/4 拍强拍
        if g3 in (2, 3, 4):
            return times, [v == 1 for v in c3], g3
        # 2/4 或仅 col2 标出强拍
        if g2 in (2, 3, 4):
            return times, [v == 1 for v in c2], g2
        if idx3:
            return times, [v == 1 for v in c3], 4
        if idx2:
            return times, [v == 1 for v in c2], 4
        return times, [i % 4 == 0 for i in range(len(times))], 4

    if min_cols == 2:
        vals = [int(round(float(r[1]))) for r in rows]
        is_db = [v == 1 for v in vals]
        idx = [i for i, flag in enumerate(is_db) if flag]
        gap = _modal_gap(idx)
        if gap in (2, 3, 4):
            bpb = gap
        elif max(vals, default=0) in (2, 3, 4):
            bpb = max(vals)
        else:
            bpb = 4
        return times, is_db, bpb

    return times, [i % 4 == 0 for i in range(len(times))], 4


def assign_beat_indices(is_downbeat: Sequence[bool], beats_per_bar: int) -> List[int]:
    """为 ``beat_midi.txt`` 中每一拍分配单调递增的音乐拍序号 ``beat_index``。

    不变量：
        1. ``beat_index[0] >= 0``，无负拍号；
        2. 严格单调递增：``beat_index[k + 1] >= beat_index[k] + 1``；
        3. 每个真实强拍 ``is_downbeat[k] == True`` 严格落在小节起点：
           ``beat_index[k] % beats_per_bar == 0``。

    处理规则：
        - 开头弱起拍（``first_db > 0``）：将首个强拍置于第 ``ceil(first_db / bpb) * bpb`` 拍
          （常规弱起 ``1 <= first_db <= bpb`` 时即为第 ``bpb`` 拍），前导弱起拍依次排入前导小节尾部；
        - 曲中偶发非整小节（如 4/4 流行歌间奏里的 2/4 过渡小节，强拍间隔 ``gap != bpb``）：
          小节号推进 ``ceil(gap / bpb)``，既保证下一个强拍严格对齐新小节起点，
          又不压缩或拉伸前后正常拍的内部节奏。
    """
    if beats_per_bar <= 0:
        raise ValueError(f"beats_per_bar 必须为正整数，收到 {beats_per_bar}")
    n = len(is_downbeat)
    if n == 0:
        return []
    dbs = [i for i, flag in enumerate(is_downbeat) if flag]
    if not dbs:
        return list(range(n))

    first_db = dbs[0]
    first_bar = math.ceil(first_db / beats_per_bar) if first_db > 0 else 0
    indices = [0] * n
    for k in range(first_db):
        indices[k] = first_bar * beats_per_bar - first_db + k

    cur_bar = first_bar
    for m, d_idx in enumerate(dbs):
        indices[d_idx] = cur_bar * beats_per_bar
        next_d = dbs[m + 1] if m + 1 < len(dbs) else n
        for k in range(d_idx + 1, next_d):
            indices[k] = cur_bar * beats_per_bar + (k - d_idx)
        if m + 1 < len(dbs):
            gap = next_d - d_idx
            cur_bar += max(1, math.ceil(gap / beats_per_bar))
    return indices


def _raw_seconds_to_beat(
    sec: float,
    beat_times: Sequence[float],
    beat_indices: Sequence[int],
) -> float:
    """将秒映射到音乐拍坐标（不钳位下界，供起止时间与外推复用）。

    在每个拍区间 ``[t_k, t_{k+1})`` 内按单拍单位斜率插值 ``beat_indices[k] + alpha``，
    保证常规小节（``beat_indices[k+1] == beat_indices[k] + 1``）等价于标准分段线性插值，
    且在偶发 2/4 补齐小节边界处不会把最后一拍错误拉伸为多拍。
    """
    n = len(beat_times)
    if n < 2:
        raise ValueError("至少需要 2 个拍点才能插值")
    if sec < beat_times[0]:
        dt0 = beat_times[1] - beat_times[0]
        return float(beat_indices[0]) + (sec - beat_times[0]) / dt0
    if sec >= beat_times[-1]:
        dt_last = beat_times[-1] - beat_times[-2]
        return float(beat_indices[-1]) + (sec - beat_times[-1]) / dt_last
    idx = bisect.bisect_right(beat_times, sec) - 1
    idx = max(0, min(n - 2, idx))
    dt = beat_times[idx + 1] - beat_times[idx]
    alpha = (sec - beat_times[idx]) / dt
    return float(beat_indices[idx]) + alpha


def seconds_to_beat_position(
    sec: float,
    beat_times: Sequence[float],
    beat_indices: Sequence[int],
) -> float:
    """将秒映射到非负音乐拍坐标（边界外按首/末拍距线性外推并钳位 ``>= 0``）。"""
    return max(0.0, _raw_seconds_to_beat(sec, beat_times, beat_indices))


def grid_fit_ratio(
    notes: Sequence[Note],
    ppq: int,
    *,
    steps_per_beat: int = DEFAULT_STEPS_PER_BEAT,
    tol_steps: float = DEFAULT_GRID_TOL_STEPS,
) -> float:
    """统计音符起点落入 1/16 网格（误差 ``< tol_steps`` 格）的比例。"""
    if not notes:
        return 0.0
    step = float(ppq) / float(steps_per_beat)
    fitted = 0
    for note in notes:
        pos = note.start / step
        if abs(pos - round(pos)) < tol_steps:
            fitted += 1
    return fitted / len(notes)


# ---------------------------------------------------------------------------
# 空小节压缩（NotaGen §3.1）
# ---------------------------------------------------------------------------
def _compress_empty_bars_with_counts(
    piece: Piece,
    max_consecutive_empty: int = 2,
) -> Tuple[Piece, int, int]:
    """内部实现：返回 ``(compressed_piece, removed_leading_bars, removed_middle_empty_bars)``。"""
    if max_consecutive_empty < 0:
        raise ValueError(f"max_consecutive_empty 必须 >= 0，收到 {max_consecutive_empty}")
    if not piece.notes:
        return (
            Piece(
                notes=[],
                ppq=piece.ppq,
                tempos=list(piece.tempos),
                time_signatures=list(piece.time_signatures),
                name=piece.name,
                source=piece.source,
            ),
            0,
            0,
        )

    sig = piece.time_signatures[0]
    bar_ticks = max(1, int(round(sig.numerator * 4.0 / sig.denominator * piece.ppq)))

    occupied_bars = {note.start // bar_ticks for note in piece.notes}
    first_bar = min(occupied_bars)
    last_onset_bar = max(occupied_bars)
    last_end_bar = max((max(note.start, note.end - 1)) // bar_ticks for note in piece.notes)
    last_bar = max(last_onset_bar, last_end_bar)

    removed_leading = first_bar
    removed_middle = 0

    bar_kept: List[bool] = [False] * (last_bar + 1)
    bar_new_idx: List[int] = [0] * (last_bar + 1)
    new_bar_cursor = 0
    consec_empty = 0

    for b in range(last_bar + 1):
        bar_new_idx[b] = new_bar_cursor
        if b < first_bar:
            bar_kept[b] = False
            continue
        if b in occupied_bars:
            bar_kept[b] = True
            new_bar_cursor += 1
            consec_empty = 0
        elif b <= last_onset_bar:
            consec_empty += 1
            if consec_empty <= max_consecutive_empty:
                bar_kept[b] = True
                new_bar_cursor += 1
            else:
                bar_kept[b] = False
                removed_middle += 1
        else:
            # 最后一个有音小节之后的延音尾小节保留，不截断尾音
            bar_kept[b] = True
            new_bar_cursor += 1

    total_kept_bars = new_bar_cursor

    def compress_tick(tick: int) -> int:
        if tick <= 0:
            return 0
        b = tick // bar_ticks
        rem = tick % bar_ticks
        if b > last_bar:
            return (total_kept_bars + (b - last_bar - 1)) * bar_ticks + rem
        if bar_kept[b]:
            return bar_new_idx[b] * bar_ticks + rem
        return bar_new_idx[b] * bar_ticks

    compressed_notes: List[Note] = []
    for note in piece.notes:
        new_start = compress_tick(note.start)
        new_end = max(new_start + 1, compress_tick(note.end))
        compressed_notes.append(
            Note(
                pitch=note.pitch,
                start=new_start,
                duration=new_end - new_start,
                velocity=note.velocity,
                channel=note.channel,
            )
        )

    compressed_piece = Piece(
        notes=compressed_notes,
        ppq=piece.ppq,
        tempos=list(piece.tempos),
        time_signatures=list(piece.time_signatures),
        name=piece.name,
        source=piece.source,
    )
    return compressed_piece, removed_leading, removed_middle


def compress_empty_bars(piece: Piece, max_consecutive_empty: int = 2) -> Piece:
    """移除曲首纯前导空小节，并将曲中连续超过 ``max_consecutive_empty`` 个空小节压缩至上限。

    所有音符的起点均按 ``bar_ticks`` 的整数倍平移，因此小节线与小节内拍位严格保持不变。
    """
    compressed, _, _ = _compress_empty_bars_with_counts(
        piece, max_consecutive_empty=max_consecutive_empty
    )
    return compressed


# ---------------------------------------------------------------------------
# 曲目对齐主流程
# ---------------------------------------------------------------------------
def align_piece_to_beats(
    piece: Piece,
    beat_times: Sequence[float],
    is_downbeat: Sequence[bool],
    beats_per_bar: int,
    *,
    target_ppq: int = CANONICAL_PPQ,
    max_consecutive_empty: int = 2,
    song_id: str = "",
    sustain_applied: bool = True,
    grid_tol_steps: float = DEFAULT_GRID_TOL_STEPS,
) -> Tuple[Piece, AlignStats]:
    """将 ``Piece`` 按 ``beat_midi.txt`` 对齐到标准 ``target_ppq`` 网格。"""
    if len(beat_times) != len(is_downbeat):
        raise ValueError("beat_times 与 is_downbeat 长度不一致")
    if len(beat_times) < 2:
        raise ValueError("至少需要 2 个拍点")

    fit_before = grid_fit_ratio(piece.notes, piece.ppq, tol_steps=grid_tol_steps)

    beat_indices = assign_beat_indices(is_downbeat, beats_per_bar)
    cont_indices = list(range(len(beat_times)))
    tempo_map = _TempoMap(piece.ppq, piece.tempos)

    aligned_notes: List[Note] = []
    for note in piece.notes:
        start_sec = tempo_map.to_seconds(note.start)
        end_sec = tempo_map.to_seconds(note.end)

        raw_start_beat = _raw_seconds_to_beat(start_sec, beat_times, beat_indices)
        cont_start = _raw_seconds_to_beat(start_sec, beat_times, cont_indices)
        cont_end = _raw_seconds_to_beat(end_sec, beat_times, cont_indices)
        dur_beats = max(0.0, cont_end - cont_start)

        # 若音符略早于第 0 拍，起点钳位到 0 且终点保持相对位置
        start_beat = max(0.0, raw_start_beat)
        end_beat = max(start_beat, raw_start_beat + dur_beats)

        start_tick = int(round(start_beat * target_ppq))
        dur_tick = max(1, int(round((end_beat - start_beat) * target_ppq)))
        aligned_notes.append(
            Note(
                pitch=note.pitch,
                start=start_tick,
                duration=dur_tick,
                velocity=note.velocity,
                channel=note.channel,
            )
        )

    dts = [beat_times[i + 1] - beat_times[i] for i in range(len(beat_times) - 1) if beat_times[i + 1] > beat_times[i]]
    median_dt = statistics.median(dts) if dts else 0.5
    us_per_quarter = int(round(median_dt * 1_000_000.0))
    us_per_quarter = max(100_000, min(3_000_000, us_per_quarter))
    inferred_bpm = 60_000_000.0 / us_per_quarter

    aligned = Piece(
        notes=aligned_notes,
        ppq=target_ppq,
        tempos=[TempoChange(0, us_per_quarter)],
        time_signatures=[TimeSignature(0, beats_per_bar, 4)],
        name=song_id or piece.name,
        source=piece.source,
    )

    removed_leading = 0
    removed_middle = 0
    if max_consecutive_empty is not None:
        aligned, removed_leading, removed_middle = _compress_empty_bars_with_counts(
            aligned, max_consecutive_empty=max_consecutive_empty
        )

    fit_after = grid_fit_ratio(aligned.notes, target_ppq, tol_steps=grid_tol_steps)
    first_db = next((i for i, flag in enumerate(is_downbeat) if flag), 0)

    stats = AlignStats(
        song_id=song_id or piece.name,
        n_notes=len(aligned.notes),
        n_beats=len(beat_times),
        n_downbeats=sum(1 for flag in is_downbeat if flag),
        beats_per_bar=beats_per_bar,
        inferred_bpm=round(inferred_bpm, 2),
        first_beat_sec=round(beat_times[0], 6),
        anacrusis_beats=first_db,
        grid_fit_before=round(fit_before, 6),
        grid_fit_after=round(fit_after, 6),
        grid_tol_steps=grid_tol_steps,
        removed_leading_bars=removed_leading,
        removed_middle_empty_bars=removed_middle,
        sustain_applied=sustain_applied,
    )
    return aligned, stats


def _resolve_midi_path(song_dir: Path) -> Path:
    preferred = song_dir / f"{song_dir.name}.mid"
    if preferred.exists():
        return preferred
    candidates = sorted(p for p in song_dir.glob("*.mid") if p.is_file())
    if candidates:
        return candidates[0]
    raise FileNotFoundError(f"在 {song_dir} 中未找到 MIDI 文件")


def load_pop909_piece(
    song_dir: str | Path,
    *,
    apply_sustain_pedal: bool = True,
    max_consecutive_empty: int = 2,
    target_ppq: int = CANONICAL_PPQ,
) -> Tuple[Piece, AlignStats]:
    """读取单首 POP909 曲目目录，完成 CC64 延音展开、节拍网格对齐与空小节压缩。

    Args:
        song_dir: 单首曲目目录（例如 ``data/raw/pop909/POP909/001``），内含
            ``{id}.mid`` 与 ``beat_midi.txt``。
        apply_sustain_pedal: 是否在 ``read_smf`` 中展开 CC64 延音踏板（默认 ``True``）。
        max_consecutive_empty: 允许保留的最大连续空小节数（默认 ``2``）。
        target_ppq: 目标 PPQ（默认 ``480``）。

    Returns:
        ``(aligned_piece, align_stats)``
    """
    song_path = Path(song_dir)
    if not song_path.is_dir():
        raise FileNotFoundError(f"曲目目录不存在: {song_path}")

    mid_path = _resolve_midi_path(song_path)
    beat_path = song_path / "beat_midi.txt"
    if not beat_path.exists():
        raise FileNotFoundError(f"缺少节拍标注文件: {beat_path}")

    raw_piece = read_smf(mid_path, apply_sustain_pedal=apply_sustain_pedal)
    beat_times, is_downbeat, beats_per_bar = parse_beat_midi(beat_path)

    return align_piece_to_beats(
        raw_piece,
        beat_times,
        is_downbeat,
        beats_per_bar,
        target_ppq=target_ppq,
        max_consecutive_empty=max_consecutive_empty,
        song_id=song_path.name,
        sustain_applied=apply_sustain_pedal,
    )
