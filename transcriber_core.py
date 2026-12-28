"""
高精度人聲主旋律採譜核心模組 (Vocal Main Melody Transcriber Core)

設計重點：
1. 自動調音偏移校正 (Auto Tuning Calibration, 修正非 A4=440Hz 的錄音)
2. 能量門檻 + 八度錯誤抑制 (移除氣音、漏音、殘響尾巴與單幀八度跳變)
3. Viterbi 動態規劃音高平滑 (有效消除歌聲抖音 Vibrato 造成的半音亂跳)
4. 音強/頻譜起音偵測 (切分同音重複字，如「一閃一閃」同音連唱)
5. 滑音/碎音過濾 + Krumhansl-Schmuckler 調性偵測 + 溫和調性校正 (保留刻意變化音)
6. 匯出：原始時值 MIDI、拍點量化 MIDI、MusicXML 五線譜、簡譜/音名對照、對照試聽音檔與音高視覺圖
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

import librosa
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import music21
import numpy as np
import pretty_midi
import soundfile as sf
from scipy.ndimage import median_filter


NOTE_NAMES_SHARP = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
NOTE_NAMES_FLAT = ["C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B"]

# Krumhansl-Schmuckler key profiles
MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])

MAJOR_INTERVALS = {0, 2, 4, 5, 7, 9, 11}
MINOR_INTERVALS = {0, 2, 3, 5, 7, 8, 10}

JIANPU_MAP = {
    0: "1", 1: "#1", 2: "2", 3: "#2", 4: "3", 5: "4",
    6: "#4", 7: "5", 8: "#5", 9: "6", 10: "#6", 11: "7",
}


@dataclass
class LyricToken:
    text: str
    start: float          # seconds
    end: float            # seconds


@dataclass
class NoteEvent:
    pitch: int            # MIDI pitch (0-127)
    start: float          # seconds
    end: float            # seconds
    velocity: int         # 1-127
    raw_median_midi: float = 0.0  # continuous median MIDI before rounding
    lyric: str = ""       # optional aligned Chinese character / syllable


@dataclass
class TranscriptionConfig:
    hop_sec: float = 0.01               # 10 ms frame step (160 samples @ 16kHz)
    f0_min: float = 80.0                # ~E2
    f0_max: float = 1050.0              # ~C6
    energy_gate_db: float = -38.0       # gate frames quieter than peak + energy_gate_db
    auto_tune: bool = True              # auto calibrate global A4 tuning offset
    vibrato_smoothing: float = 3.5      # Viterbi pitch transition penalty (higher = smoother)
    min_note_dur: float = 0.08          # minimum note duration in seconds
    max_merge_gap: float = 0.04         # merge same-pitch gaps shorter than this (if no strong onset)
    split_repeated_notes: bool = True   # split repeated syllables on same pitch
    onset_sensitivity: float = 0.55     # 0.0 (less splitting) to 1.0 (more splitting)
    soft_scale_snap: bool = False       # gently snap borderline out-of-scale notes
    quantize_grid: str = "1/16"         # "1/16", "1/8", or "none"
    manual_bpm: float = 0.0             # 0 = auto detect from full mix
    time_signature: str = "4/4"
    filter_outside_lyrics: bool = True  # filter non-lyric shouts/bleed when lyrics are provided
    lyric_pad_sec: float = 0.25         # padding around aligned lyric spans
    one_note_per_lyric: bool = False    # strict 1 Chinese character -> 1 single note mode


def tokenize_chinese_lyrics(raw_text: str) -> List[str]:
    """
    Clean raw Chinese (or mixed Chinese/English) lyrics into singable units:
    - Strips LRC timestamps [00:12.34], section tags [副歌]/[Chorus], and metadata lines
    - Splits each CJK character into its own token so forced alignment gives per-char timings
    - Keeps English words together as single tokens
    """
    if not raw_text or not raw_text.strip():
        return []

    cleaned_lines = []
    for line in raw_text.splitlines():
        # Strip LRC timestamps like [01:23.45] or [01:23]
        line = re.sub(r"\[\d{1,2}:\d{2}(?:\.\d{1,3})?\]", "", line)
        # Strip bracketed section headers like [Chorus], [副歌], (合聲), （間奏）
        line = re.sub(r"\[[^\]]*\]|【[^】]*】|\([^)]*\)|（[^）]*）", "", line)
        line = line.strip()
        if not line:
            continue
        # Skip common lyric credit lines like "作詞：xxx" / "作曲：xxx"
        if re.match(r"^(作詞|作曲|編曲|製作|演唱|詞|曲)\s*[:：]", line):
            continue
        cleaned_lines.append(line)

    text = " ".join(cleaned_lines)
    # Extract individual CJK characters OR contiguous Latin/apostrophe words
    tokens = re.findall(r"[\u4e00-\u9fff\u3400-\u4dbf]|[A-Za-z0-9]+(?:'[A-Za-z]+)?", text)
    return tokens


def midi_to_name(midi_num: int) -> str:
    octave = (midi_num // 12) - 1
    return f"{NOTE_NAMES_SHARP[midi_num % 12]}{octave}"


def hz_to_midi_array(f0_hz: np.ndarray) -> np.ndarray:
    """Convert Hz array to fractional MIDI numbers; <=0 becomes NaN."""
    midi = np.full_like(f0_hz, np.nan, dtype=np.float64)
    valid = f0_hz > 0
    midi[valid] = 69.0 + 12.0 * np.log2(f0_hz[valid] / 440.0)
    return midi


def compute_frame_rms_db(audio: np.ndarray, sr: int, n_frames: int, hop_sec: float) -> np.ndarray:
    """Compute frame-aligned RMS energy in dB relative to the track peak."""
    hop_length = max(1, int(round(sr * hop_sec)))
    frame_length = max(hop_length * 4, 1024)
    rms = librosa.feature.rms(y=audio, frame_length=frame_length, hop_length=hop_length, center=True)[0]
    # Align length to n_frames
    if len(rms) < n_frames:
        rms = np.pad(rms, (0, n_frames - len(rms)), mode="edge")
    else:
        rms = rms[:n_frames]
    peak = float(np.max(rms)) if np.max(rms) > 1e-9 else 1e-9
    rms_db = 20.0 * np.log10(np.maximum(rms, 1e-9) / peak)
    return rms_db


def _smooth_voiced_segments(midi_f0: np.ndarray, win_frames: int = 17) -> np.ndarray:
    """
    Smooth each contiguous voiced segment with a moving average (~170ms)
    to cancel out 5-7 Hz singing vibrato before estimating global tuning.
    """
    smoothed = np.full_like(midi_f0, np.nan, dtype=np.float64)
    valid = ~np.isnan(midi_f0)
    if not np.any(valid):
        return smoothed

    idx = np.where(valid)[0]
    splits = np.where(np.diff(idx) > 1)[0] + 1
    for run in np.split(idx, splits):
        seg = midi_f0[run]
        if len(seg) < 5:
            continue
        w = min(win_frames, len(seg))
        if w % 2 == 0:
            w = max(1, w - 1)
        kernel = np.ones(w, dtype=np.float64) / w
        pad = w // 2
        padded = np.pad(seg, (pad, pad), mode="edge")
        smoothed[run] = np.convolve(padded, kernel, mode="valid")
    return smoothed


def estimate_tuning_offset(midi_f0: np.ndarray, rms_db: np.ndarray) -> float:
    """
    Estimate global tuning offset in semitones in [-0.45, +0.45].
    First smooths voiced segments (~170ms) so singing vibrato (±40-80 cents)
    averages to zero and does not invert the circular mean, then takes the
    weighted circular mean on locally stable frames.
    """
    # Remove isolated octave glitches first so smoothing isn't corrupted
    pre_clean = suppress_octave_glitches(midi_f0, median_win=5)
    smoothed = _smooth_voiced_segments(pre_clean, win_frames=17)

    valid = ~np.isnan(smoothed) & (rms_db > -28.0)
    if np.sum(valid) < 20:
        valid = ~np.isnan(smoothed)
    if np.sum(valid) < 10:
        return 0.0

    # Keep only frames where the vibrato-smoothed pitch is steady (not sliding between notes)
    diff = np.abs(np.diff(smoothed, prepend=smoothed[0]))
    stable = valid & (~np.isnan(diff)) & (diff < 0.08)
    mask = stable if np.sum(stable) >= 15 else valid

    frac = smoothed[mask] - np.round(smoothed[mask])  # in [-0.5, 0.5]
    angles = frac * (2.0 * np.pi)
    weights = np.clip((rms_db[mask] + 40.0) / 40.0, 0.1, 1.0)
    sin_sum = float(np.sum(weights * np.sin(angles)))
    cos_sum = float(np.sum(weights * np.cos(angles)))
    mean_angle = math.atan2(sin_sum, cos_sum)
    offset_semitones = mean_angle / (2.0 * np.pi)
    return float(np.clip(offset_semitones, -0.45, 0.45))


def suppress_octave_glitches(midi_f0: np.ndarray, median_win: int = 5) -> np.ndarray:
    """
    Apply short median filter inside voiced segments and suppress isolated
    short octave jumps (±12 semitones).
    """
    cleaned = midi_f0.copy()
    valid = ~np.isnan(cleaned)
    if not np.any(valid):
        return cleaned

    # Find contiguous voiced runs
    idx = np.where(valid)[0]
    splits = np.where(np.diff(idx) > 1)[0] + 1
    runs = np.split(idx, splits)

    for run in runs:
        if len(run) < 3:
            cleaned[run] = np.nan
            continue
        seg = cleaned[run]
        if len(seg) >= median_win:
            seg = median_filter(seg, size=median_win, mode="nearest")

        # Fix isolated short octave jumps compared to local 25-frame median
        if len(seg) >= 15:
            local_med = median_filter(seg, size=min(25, len(seg) | 1), mode="nearest")
            diff = seg - local_med
            jump_up = (diff > 10.5) & (diff < 13.5)
            jump_dn = (diff < -10.5) & (diff > -13.5)
            seg[jump_up] -= 12.0
            seg[jump_dn] += 12.0

        cleaned[run] = seg

    return cleaned


def viterbi_decode_segment(midi_seg: np.ndarray, transition_penalty: float) -> np.ndarray:
    """
    Decode a contiguous voiced fractional-MIDI segment into integer MIDI pitches
    using Viterbi dynamic programming to eliminate vibrato oscillation while
    preserving genuine melodic steps.
    """
    n = len(midi_seg)
    p_min = int(math.floor(np.min(midi_seg))) - 1
    p_max = int(math.ceil(np.max(midi_seg))) + 1
    states = np.arange(p_min, p_max + 1, dtype=np.int32)
    n_states = len(states)

    if n_states == 1:
        return np.full(n, states[0], dtype=np.int32)

    # Emission cost: squared error in semitones
    # shape: (n, n_states)
    emit = (midi_seg[:, None] - states[None, :]) ** 2

    dp = np.zeros((n, n_states), dtype=np.float64)
    backptr = np.zeros((n, n_states), dtype=np.int32)
    dp[0] = emit[0]

    for t in range(1, n):
        prev = dp[t - 1]
        best_prev_idx = int(np.argmin(prev))
        best_prev_val = prev[best_prev_idx]

        # Option 1: stay in same state (cost 0); Option 2: switch from best previous state (+penalty)
        switch_cost = best_prev_val + transition_penalty
        stay_better = prev <= switch_cost
        dp[t] = np.where(stay_better, prev, switch_cost) + emit[t]
        backptr[t] = np.where(stay_better, np.arange(n_states), best_prev_idx)

    path = np.zeros(n, dtype=np.int32)
    path[-1] = int(np.argmin(dp[-1]))
    for t in range(n - 2, -1, -1):
        path[t] = backptr[t + 1, path[t + 1]]

    return states[path]


def detect_vocal_onset_frames(
    audio: np.ndarray,
    sr: int,
    n_frames: int,
    hop_sec: float,
    sensitivity: float = 0.55,
) -> np.ndarray:
    """
    Detect vocal syllable attack frames using BOTH:
    1. Spectral flux onset strength (consonants / sharp attacks)
    2. RMS loudness dips / valleys (re-articulated vowels on the same pitch)
    Returns sorted array of frame indices.
    """
    hop_length = max(1, int(round(sr * hop_sec)))
    onset_env = librosa.onset.onset_strength(y=audio, sr=sr, hop_length=hop_length)
    if len(onset_env) < n_frames:
        onset_env = np.pad(onset_env, (0, n_frames - len(onset_env)))
    else:
        onset_env = onset_env[:n_frames]

    if np.max(onset_env) > 1e-8:
        onset_env = onset_env / np.max(onset_env)

    sens = float(np.clip(sensitivity, 0.0, 1.0))
    delta = 0.30 - 0.20 * sens  # 0.30 (strict) down to 0.10 (sensitive)
    wait_frames = max(1, int(round(0.10 / hop_sec)))  # >= 100 ms between splits

    flux_peaks = librosa.util.peak_pick(
        onset_env,
        pre_max=3,
        post_max=3,
        pre_avg=6,
        post_avg=6,
        delta=delta,
        wait=wait_frames,
    )

    # Also detect prominent RMS energy valleys (dips followed by rising energy)
    rms_db = compute_frame_rms_db(audio, sr, n_frames, hop_sec)
    # Smooth RMS slightly (30ms) so minor waveform ripple doesn't trigger false dips
    rms_smooth = median_filter(rms_db, size=3, mode="nearest")
    # Dip depth threshold in dB: higher sensitivity -> smaller dip needed (range ~12 dB down to ~4.5 dB)
    dip_db_thresh = 12.0 - 7.5 * sens
    valley_frames = []
    win = max(4, int(round(0.08 / hop_sec)))  # look 80ms left and right
    for i in range(win, n_frames - win):
        if rms_smooth[i] <= rms_smooth[i - 1] and rms_smooth[i] <= rms_smooth[i + 1]:
            left_peak = float(np.max(rms_smooth[i - win : i]))
            right_peak = float(np.max(rms_smooth[i + 1 : i + win + 1]))
            prominence = min(left_peak, right_peak) - float(rms_smooth[i])
            if prominence >= dip_db_thresh and right_peak > -35.0:
                valley_frames.append(i)

    # Merge flux peaks and RMS valleys with minimum spacing
    all_candidates = sorted(set(flux_peaks.tolist()) | set(valley_frames))
    deduped = []
    for f in all_candidates:
        if not deduped or (f - deduped[-1]) >= wait_frames:
            deduped.append(f)

    return np.asarray(deduped, dtype=np.int32)


def detect_key(notes: List[NoteEvent]) -> Tuple[int, str, float]:
    """
    Detect musical key using duration-weighted Krumhansl-Schmuckler correlation.
    Returns: (tonic_pc [0..11], mode ['major'|'minor'], correlation)
    """
    if not notes:
        return 0, "major", 0.0

    hist = np.zeros(12, dtype=np.float64)
    for n in notes:
        hist[n.pitch % 12] += max(0.01, n.end - n.start)

    if np.sum(hist) <= 0:
        return 0, "major", 0.0

    best_corr = -2.0
    best_tonic = 0
    best_mode = "major"

    for tonic in range(12):
        rotated = np.roll(hist, -tonic)
        for mode, prof in (("major", MAJOR_PROFILE), ("minor", MINOR_PROFILE)):
            corr = float(np.corrcoef(rotated, prof)[0, 1])
            if np.isnan(corr):
                corr = -1.0
            if corr > best_corr:
                best_corr = corr
                best_tonic = tonic
                best_mode = mode

    return best_tonic, best_mode, best_corr


def apply_soft_scale_snap(notes: List[NoteEvent], tonic: int, mode: str) -> List[NoteEvent]:
    """
    Gently snap ONLY borderline out-of-scale notes whose continuous raw median pitch
    was near the semitone boundary (within ±0.18 semitones of the 0.5 midpoint, i.e.
    distance from rounded integer > 0.30 semitones) toward an adjacent in-scale note.
    Intentionally sung accidentals (close to their integer pitch) are preserved!
    """
    scale_pcs = {
        (tonic + iv) % 12 for iv in (MAJOR_INTERVALS if mode == "major" else MINOR_INTERVALS)
    }
    out = []
    for n in notes:
        pitch = n.pitch
        if (pitch % 12) not in scale_pcs and n.raw_median_midi > 0:
            err = n.raw_median_midi - pitch  # in [-0.5, 0.5] roughly
            if err > 0.25 and ((pitch + 1) % 12) in scale_pcs:
                pitch += 1
            elif err < -0.25 and ((pitch - 1) % 12) in scale_pcs:
                pitch -= 1
        out.append(
            NoteEvent(
                pitch=pitch,
                start=n.start,
                end=n.end,
                velocity=n.velocity,
                raw_median_midi=n.raw_median_midi,
                lyric=n.lyric,
            )
        )
    return out


def _attach_lyrics_to_notes(notes: List[NoteEvent], lyric_tokens: List[LyricToken]) -> None:
    """
    Monotonically attach each aligned LyricToken to its best overlapping NoteEvent.
    Preserves melismas (a long lyric spanning multiple notes attaches to the first note).
    """
    if not notes or not lyric_tokens:
        return

    note_idx = 0
    n_notes = len(notes)
    for tok in lyric_tokens:
        tok_mid = 0.5 * (tok.start + tok.end)
        best_i = -1
        best_score = -1e9

        # Search forward from current note_idx (with small tolerance)
        for i in range(note_idx, n_notes):
            n = notes[i]
            if n.start > tok.end + 0.35:
                break
            if n.end < tok.start - 0.35:
                continue
            overlap = max(0.0, min(n.end, tok.end) - max(n.start, tok.start))
            dist = abs(n.start - tok.start) + 0.5 * abs(0.5 * (n.start + n.end) - tok_mid)
            score = overlap * 3.0 - dist
            if score > best_score:
                best_score = score
                best_i = i

        if best_i >= 0:
            if notes[best_i].lyric:
                notes[best_i].lyric += tok.text
            else:
                notes[best_i].lyric = tok.text
            note_idx = best_i + 1


def _extract_one_note_per_lyric(
    cleaned: np.ndarray,
    rms_db: np.ndarray,
    lyric_tokens: List[LyricToken],
    config: TranscriptionConfig,
) -> Tuple[List[NoteEvent], np.ndarray, int]:
    """
    Strict One-Character-One-Note mode:
    For each aligned LyricToken, isolate the steady core vowel voiced frames
    (trimming initial consonant scoops & tail fade-outs) and emit at most ONE
    clean MIDI note per character. Unvoiced/shouted syllables are skipped.
    Returns (notes, decoded_curve, skipped_count).
    """
    n_frames = len(cleaned)
    hop = config.hop_sec
    decoded = np.full(n_frames, -1, dtype=np.int32)
    notes: List[NoteEvent] = []
    skipped = 0

    n_toks = len(lyric_tokens)
    drift_frames = max(2, int(round(0.05 / hop)))  # ±50ms rescue for minor alignment shift

    for idx_t, tok in enumerate(lyric_tokens):
        s_f = max(0, int(round(tok.start / hop)))
        e_f = min(n_frames, int(round(tok.end / hop)))
        if e_f <= s_f:
            e_f = min(n_frames, s_f + max(3, int(round(0.06 / hop))))

        # Respect midpoints with neighbor tokens so rescue window doesn't steal neighbor notes
        prev_end = int(round(lyric_tokens[idx_t - 1].end / hop)) if idx_t > 0 else 0
        next_start = int(round(lyric_tokens[idx_t + 1].start / hop)) if (idx_t + 1) < n_toks else n_frames

        seg_slice = np.arange(s_f, e_f)
        voiced = seg_slice[~np.isnan(cleaned[seg_slice])]

        # Small alignment-drift rescue if primary window has too few voiced frames
        if len(voiced) < 3:
            lo = max(prev_end, s_f - drift_frames)
            hi = min(next_start, e_f + drift_frames)
            if hi > lo:
                ext_slice = np.arange(lo, hi)
                voiced = ext_slice[~np.isnan(cleaned[ext_slice])]

        if len(voiced) < 3:
            skipped += 1
            continue

        # Isolate core vowel frames: trim first 15% (consonant scoop) & last 10% (release),
        # and prefer frames within -8 dB of this character's peak loudness
        core = voiced
        if len(voiced) >= 6:
            trim_l = int(len(voiced) * 0.15)
            trim_r = max(trim_l + 3, int(len(voiced) * 0.90))
            trimmed = voiced[trim_l:trim_r]
            if len(trimmed) >= 3:
                core = trimmed

        core_rms = rms_db[core]
        local_peak = float(np.max(core_rms))
        loud_core = core[core_rms >= (local_peak - 8.0)]
        if len(loud_core) >= 3:
            core = loud_core

        raw_med = float(np.median(cleaned[core]))
        pitch = int(round(raw_med))
        seg_rms = float(np.mean(rms_db[core]))
        vel = int(np.clip(55 + (seg_rms + 40.0) * (60.0 / 40.0), 45, 118))

        n_start_f = int(voiced[0])
        n_end_f = int(voiced[-1]) + 1
        note_start = round(n_start_f * hop, 4)
        note_end = round(max(n_end_f * hop, note_start + 0.05), 4)

        # Prevent overlap with previous character's note
        if notes and note_start < notes[-1].end:
            if note_start - notes[-1].start >= 0.05:
                notes[-1].end = note_start
            else:
                note_start = notes[-1].end
                note_end = max(note_end, round(note_start + 0.05, 4))

        decoded[n_start_f:min(n_frames, max(n_start_f + 1, int(round(note_end / hop))))] = pitch
        notes.append(
            NoteEvent(
                pitch=pitch,
                start=note_start,
                end=note_end,
                velocity=vel,
                raw_median_midi=raw_med,
                lyric=tok.text,
            )
        )

    return notes, decoded, skipped


def f0_to_notes(
    f0_hz: np.ndarray,
    vocal_audio: np.ndarray,
    sr: int,
    config: TranscriptionConfig,
    lyric_tokens: Optional[List[LyricToken]] = None,
) -> Tuple[List[NoteEvent], dict]:
    """
    Full vocal F0 -> NoteEvent list pipeline, with optional aligned Chinese lyrics guidance
    and optional strict One-Character-One-Note mode.
    Returns (notes, metadata_dict).
    """
    n_frames = len(f0_hz)
    rms_db = compute_frame_rms_db(vocal_audio, sr, n_frames, config.hop_sec)
    midi_raw = hz_to_midi_array(f0_hz)

    # 1. Range & Energy Gate
    midi_min = 69.0 + 12.0 * math.log2(max(20.0, config.f0_min) / 440.0)
    midi_max = 69.0 + 12.0 * math.log2(max(config.f0_min + 10.0, config.f0_max) / 440.0)
    gated = midi_raw.copy()
    gated[(rms_db < config.energy_gate_db) | (gated < midi_min) | (gated > midi_max)] = np.nan

    # 2. Auto Tuning Offset Calibration
    tuning_offset = 0.0
    if config.auto_tune:
        tuning_offset = estimate_tuning_offset(gated, rms_db)
        gated = gated - tuning_offset

    # 3. Median & Octave Glitch Suppression
    cleaned = suppress_octave_glitches(gated, median_win=5)

    filtered_by_lyrics = 0
    skipped_unvoiced_lyrics = 0

    # Branch A: Strict One-Character-One-Note Mode (requires aligned lyrics)
    if config.one_note_per_lyric and lyric_tokens:
        notes, decoded, skipped_unvoiced_lyrics = _extract_one_note_per_lyric(
            cleaned=cleaned,
            rms_db=rms_db,
            lyric_tokens=lyric_tokens,
            config=config,
        )
    else:
        # Branch B: Standard Viterbi + Acoustic/Lyric Onset Segmentation (preserves melismas)
        decoded = np.full(n_frames, -1, dtype=np.int32)
        valid = ~np.isnan(cleaned)
        if np.any(valid):
            idx = np.where(valid)[0]
            splits = np.where(np.diff(idx) > 1)[0] + 1
            for run in np.split(idx, splits):
                if len(run) < 3:
                    continue
                decoded[run] = viterbi_decode_segment(cleaned[run], config.vibrato_smoothing)

        # 5. Extract raw note runs
        raw_runs: List[Tuple[int, int, int]] = []  # (pitch, start_frame, end_frame)
        t = 0
        while t < n_frames:
            p = int(decoded[t])
            if p < 0:
                t += 1
                continue
            start_f = t
            while t < n_frames and int(decoded[t]) == p:
                t += 1
            raw_runs.append((p, start_f, t))

        # 6. Merge tiny gaps between identical pitches (before onset splitting)
        acoustic_onsets = (
            set(detect_vocal_onset_frames(vocal_audio, sr, n_frames, config.hop_sec, config.onset_sensitivity).tolist())
            if config.split_repeated_notes
            else set()
        )

        # Add lyric-guided onset frames snapped to nearest local RMS dip within ±80ms
        onset_frames = set(acoustic_onsets)
        if config.split_repeated_notes and lyric_tokens:
            snap_win = max(1, int(round(0.08 / config.hop_sec)))
            for tok in lyric_tokens:
                lf = int(round(tok.start / config.hop_sec))
                if 0 < lf < n_frames - 1:
                    lo = max(0, lf - snap_win)
                    hi = min(n_frames, lf + snap_win + 1)
                    nearby = [o for o in acoustic_onsets if lo <= o < hi]
                    if nearby:
                        best_f = min(nearby, key=lambda o: abs(o - lf))
                    else:
                        best_f = lo + int(np.argmin(rms_db[lo:hi]))
                    onset_frames.add(best_f)

        max_gap_frames = int(round(config.max_merge_gap / config.hop_sec))
        merged_runs: List[Tuple[int, int, int]] = []
        for p, sf_i, ef_i in raw_runs:
            if merged_runs and merged_runs[-1][0] == p and (sf_i - merged_runs[-1][2]) <= max_gap_frames:
                has_onset = any(o in onset_frames for o in range(max(0, sf_i - 2), sf_i + 3))
                if not has_onset:
                    prev_p, prev_s, _ = merged_runs[-1]
                    merged_runs[-1] = (prev_p, prev_s, ef_i)
                    continue
            merged_runs.append((p, sf_i, ef_i))

        # 7. Split repeated notes on same pitch using vocal + lyric onset peaks
        min_frames = max(2, int(round(config.min_note_dur / config.hop_sec)))
        split_runs: List[Tuple[int, int, int]] = []
        for p, sf_i, ef_i in merged_runs:
            if config.split_repeated_notes and (ef_i - sf_i) >= 2 * min_frames:
                internal_onsets = sorted(
                    o for o in onset_frames
                    if (sf_i + min_frames) <= o <= (ef_i - min_frames)
                )
                if internal_onsets:
                    filtered_onsets = []
                    last_cut = sf_i
                    for o in internal_onsets:
                        if (o - last_cut) >= min_frames and (ef_i - o) >= min_frames:
                            filtered_onsets.append(o)
                            last_cut = o
                    cuts = [sf_i] + filtered_onsets + [ef_i]
                    for a, b in zip(cuts[:-1], cuts[1:]):
                        split_runs.append((p, a, b))
                    continue
            split_runs.append((p, sf_i, ef_i))

        # 8. Filter out short slide/scoop artifacts (< min_note_dur)
        notes = []
        for p, sf_i, ef_i in split_runs:
            dur = (ef_i - sf_i) * config.hop_sec
            if dur < config.min_note_dur:
                continue
            seg_vals = cleaned[sf_i:ef_i]
            seg_vals = seg_vals[~np.isnan(seg_vals)]
            raw_med = float(np.median(seg_vals)) if len(seg_vals) > 0 else float(p)
            seg_rms = float(np.mean(rms_db[sf_i:ef_i]))
            vel = int(np.clip(55 + (seg_rms + 40.0) * (60.0 / 40.0), 45, 118))
            notes.append(
                NoteEvent(
                    pitch=p,
                    start=round(sf_i * config.hop_sec, 4),
                    end=round(ef_i * config.hop_sec, 4),
                    velocity=vel,
                    raw_median_midi=raw_med,
                )
            )

        # 8.5. Optional lyric-span noise/shout filtering & lyric attachment
        if lyric_tokens:
            if config.filter_outside_lyrics:
                pad = max(0.05, float(config.lyric_pad_sec))
                spans = sorted((max(0.0, tok.start - pad), tok.end + pad) for tok in lyric_tokens)
                merged_spans: List[Tuple[float, float]] = []
                for s, e in spans:
                    if merged_spans and s <= merged_spans[-1][1]:
                        merged_spans[-1] = (merged_spans[-1][0], max(merged_spans[-1][1], e))
                    else:
                        merged_spans.append((s, e))

                kept_notes = []
                for n in notes:
                    mid = 0.5 * (n.start + n.end)
                    if any(s <= mid <= e for s, e in merged_spans):
                        kept_notes.append(n)
                    else:
                        filtered_by_lyrics += 1
                notes = kept_notes

            _attach_lyrics_to_notes(notes, lyric_tokens)

    # 9. Detect Key & Optional Soft Scale Snap
    tonic, mode, key_corr = detect_key(notes)
    if config.soft_scale_snap and notes:
        notes = apply_soft_scale_snap(notes, tonic, mode)

    meta = {
        "tuning_offset_cents": round(tuning_offset * 100.0, 1),
        "estimated_a4_hz": round(440.0 * (2.0 ** (tuning_offset / 12.0)), 1),
        "key_tonic": tonic,
        "key_mode": mode,
        "key_name": f"{NOTE_NAMES_SHARP[tonic]} {'Major (大調)' if mode == 'major' else 'Minor (小調)'}",
        "key_confidence": round(key_corr, 3),
        "cleaned_midi_curve": cleaned,
        "decoded_midi_curve": decoded,
        "note_count": len(notes),
        "lyric_tokens_aligned": len(lyric_tokens) if lyric_tokens else 0,
        "notes_filtered_outside_lyrics": filtered_by_lyrics,
        "skipped_unvoiced_lyrics": skipped_unvoiced_lyrics,
        "one_note_per_lyric_active": bool(config.one_note_per_lyric and lyric_tokens),
    }
    return notes, meta


def estimate_bpm(full_mix_audio: np.ndarray, sr: int) -> float:
    """Estimate song BPM from full mix (drums/bass make beat tracking much steadier)."""
    try:
        tempo, _ = librosa.beat.beat_track(y=full_mix_audio, sr=sr)
        if isinstance(tempo, np.ndarray):
            tempo = float(tempo.item() if tempo.size == 1 else tempo[0])
        else:
            tempo = float(tempo)
        if tempo < 55.0:
            tempo *= 2.0
        elif tempo > 190.0:
            tempo /= 2.0
        return round(float(np.clip(tempo, 60.0, 180.0)), 1)
    except Exception:
        return 120.0


def quantize_notes(notes: List[NoteEvent], bpm: float, grid: str = "1/16") -> List[NoteEvent]:
    """Quantize note start/end times to a musical beat grid without creating overlaps."""
    if grid == "none" or not notes:
        return list(notes)

    beat_sec = 60.0 / bpm
    subdiv = 4.0 if grid == "1/16" else 2.0  # 1/16 = 4 per beat, 1/8 = 2 per beat
    step = beat_sec / subdiv

    q_notes: List[NoteEvent] = []
    for n in notes:
        qs = round(n.start / step) * step
        qe = round(n.end / step) * step
        if qe <= qs:
            qe = qs + step
        q_notes.append(
            NoteEvent(
                pitch=n.pitch,
                start=round(qs, 4),
                end=round(qe, 4),
                velocity=n.velocity,
                raw_median_midi=n.raw_median_midi,
                lyric=n.lyric,
            )
        )

    # Prevent overlaps in monophonic vocal line
    for i in range(len(q_notes) - 1):
        if q_notes[i].end > q_notes[i + 1].start:
            q_notes[i].end = q_notes[i + 1].start
    q_notes = [n for n in q_notes if (n.end - n.start) >= step * 0.4]
    return q_notes


def export_midi(notes: List[NoteEvent], output_path: str, bpm: float, program: int = 0) -> str:
    """Export NoteEvent list to a clean single-track MIDI file."""
    pm = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    inst = pretty_midi.Instrument(program=program, name="Vocal Melody")
    for n in notes:
        inst.notes.append(
            pretty_midi.Note(
                velocity=int(np.clip(n.velocity, 1, 127)),
                pitch=int(np.clip(n.pitch, 0, 127)),
                start=max(0.0, float(n.start)),
                end=max(float(n.start) + 0.02, float(n.end)),
            )
        )
    pm.instruments.append(inst)
    pm.write(output_path)
    return output_path


def export_musicxml(
    quantized_notes: List[NoteEvent],
    output_path: str,
    bpm: float,
    key_tonic: int,
    key_mode: str,
    time_signature: str = "4/4",
) -> str:
    """Build a clean MusicXML sheet music file using music21 (with optional Chinese lyrics)."""
    score = music21.stream.Score()
    score.insert(0, music21.metadata.Metadata())
    score.metadata.title = "Vocal Main Melody"
    score.metadata.composer = "Auto-Transcribed (BS-RoFormer + FCPE)"

    part = music21.stream.Part()
    part.id = "Vocal"
    part.partName = "Vocal Melody"
    part.insert(0, music21.instrument.Vocalist())
    part.insert(0, music21.tempo.MetronomeMark(number=round(bpm)))
    part.insert(0, music21.meter.TimeSignature(time_signature))

    # Set detected key signature
    tonic_str = NOTE_NAMES_SHARP[key_tonic]
    try:
        m21_key = music21.key.Key(tonic_str, key_mode)
        part.insert(0, m21_key)
    except Exception:
        pass

    # Auto-pick Treble or Treble-8vb clef based on median vocal range
    if quantized_notes:
        med_pitch = float(np.median([n.pitch for n in quantized_notes]))
        if med_pitch < 57:  # below A3 (typical male vocal)
            part.insert(0, music21.clef.Treble8vbClef())
        else:
            part.insert(0, music21.clef.TrebleClef())

    # Snap offsets & durations to 1/16 quarterLength and strictly guarantee non-overlap
    beat_sec = 60.0 / bpm
    ql_items = []
    for n in quantized_notes:
        offset_ql = max(0.0, round((n.start / beat_sec) * 4.0) / 4.0)
        dur_ql = max(0.25, round(((n.end - n.start) / beat_sec) * 4.0) / 4.0)
        ql_items.append([offset_ql, dur_ql, n.pitch, n.lyric])

    for i in range(len(ql_items) - 1):
        cur_end = ql_items[i][0] + ql_items[i][1]
        next_start = ql_items[i + 1][0]
        if cur_end > next_start:
            # Trim current note if possible, otherwise nudge next note forward
            if next_start - ql_items[i][0] >= 0.25:
                ql_items[i][1] = next_start - ql_items[i][0]
            else:
                ql_items[i + 1][0] = cur_end

    for offset_ql, dur_ql, pitch, lyric in ql_items:
        m_note = music21.note.Note(pitch)
        m_note.quarterLength = dur_ql
        if lyric:
            m_note.lyric = lyric
        part.insert(offset_ql, m_note)

    part.makeRests(fillGaps=True, inPlace=True)
    part.makeMeasures(inPlace=True)
    part.makeTies(inPlace=True)
    score.insert(0, part)
    score.write("musicxml", fp=output_path)
    return output_path


def format_jianpu_and_notes(
    quantized_notes: List[NoteEvent],
    bpm: float,
    key_tonic: int,
    key_mode: str,
    beats_per_bar: int = 4,
) -> str:
    """Generate a human-readable bar-by-bar Note Name, Movable-Do Jianpu, and optional Lyrics preview."""
    if not quantized_notes:
        return "（未偵測到人聲旋律音符，請試著調低能量門檻或確認音檔包含人聲。）"

    beat_sec = 60.0 / bpm
    bar_sec = beat_sec * beats_per_bar

    # For minor keys, movable-do reference often uses relative major (tonic + 3) so tonic is '6'
    do_pc = key_tonic if key_mode == "major" else (key_tonic + 3) % 12
    med_pitch = int(round(np.median([n.pitch for n in quantized_notes])))
    base_do = ((med_pitch - do_pc) // 12) * 12 + do_pc
    has_lyrics = any(n.lyric for n in quantized_notes)

    bars: dict[int, List[NoteEvent]] = {}
    for n in quantized_notes:
        bar_idx = int(n.start // bar_sec) + 1
        bars.setdefault(bar_idx, []).append(n)

    lines = [
        f"調性：{NOTE_NAMES_SHARP[key_tonic]} {'大調' if key_mode == 'major' else '小調'}  |  "
        f"速度：約 {bpm:.0f} BPM  |  首調簡譜 1 = {NOTE_NAMES_SHARP[do_pc]}",
        "-" * 60,
    ]
    for bar_idx in sorted(bars.keys()):
        bar_notes = bars[bar_idx]
        names = " ".join(midi_to_name(n.pitch) for n in bar_notes)
        jianpus = []
        for n in bar_notes:
            rel = n.pitch - base_do
            oct_shift = rel // 12
            sym = JIANPU_MAP[rel % 12]
            if oct_shift > 0:
                sym = sym + ("'" * oct_shift)
            elif oct_shift < 0:
                sym = sym + ("," * abs(oct_shift))
            jianpus.append(sym)
        lines.append(f"第 {bar_idx:02d} 小節 | 簡譜: {' '.join(jianpus)}")
        lines.append(f"         | 音名: {names}")
        if has_lyrics:
            lyr_str = " ".join(n.lyric if n.lyric else "·" for n in bar_notes)
            lines.append(f"         | 歌詞: {lyr_str}")

    return "\n".join(lines)


def synthesize_melody_wav(
    notes: List[NoteEvent],
    duration_sec: float,
    sr: int = 22050,
) -> np.ndarray:
    """
    Synthesize clean warm electric-piano-like melody using additive synthesis
    (no external SoundFont / FluidSynth required).
    """
    n_samples = max(1, int(math.ceil(duration_sec * sr)))
    audio = np.zeros(n_samples, dtype=np.float32)

    for n in notes:
        s_idx = max(0, int(round(n.start * sr)))
        e_idx = min(n_samples, int(round(n.end * sr)))
        length = e_idx - s_idx
        if length < 16:
            continue

        t = np.arange(length, dtype=np.float64) / sr
        freq = 440.0 * (2.0 ** ((n.pitch - 69) / 12.0))

        # Warm electric piano harmonic timbre
        wave = (
            1.00 * np.sin(2.0 * np.pi * freq * t)
            + 0.35 * np.sin(2.0 * np.pi * 2.0 * freq * t) * np.exp(-3.0 * t)
            + 0.12 * np.sin(2.0 * np.pi * 3.0 * freq * t) * np.exp(-5.0 * t)
        )

        # Smooth ADSR envelope to avoid clicks
        env = np.ones(length, dtype=np.float64)
        attack = min(int(0.012 * sr), length // 3)
        release = min(int(0.035 * sr), length // 2)
        if attack > 1:
            env[:attack] = np.linspace(0.0, 1.0, attack)
        if release > 1:
            env[-release:] *= np.linspace(1.0, 0.0, release)
        # Gentle natural decay
        env *= np.exp(-0.9 * t)

        amp = (n.velocity / 127.0) * 0.45
        audio[s_idx:e_idx] += (wave * env * amp).astype(np.float32)

    peak = float(np.max(np.abs(audio)))
    if peak > 0.95:
        audio = audio * (0.92 / peak)
    return audio


def render_comparison_audio(
    vocal_audio: np.ndarray,
    vocal_sr: int,
    notes: List[NoteEvent],
    melody_wav_path: str,
    compare_wav_path: str,
    out_sr: int = 22050,
) -> Tuple[str, str]:
    """
    Save:
    1. Pure synthesized melody WAV
    2. Stereo comparison WAV (Left: separated vocal + light melody; Right: melody + light vocal)
       so the user can immediately verify pitch accuracy by ear!
    """
    if vocal_sr != out_sr:
        vocal = librosa.resample(vocal_audio, orig_sr=vocal_sr, target_sr=out_sr)
    else:
        vocal = vocal_audio.astype(np.float32)

    v_peak = float(np.max(np.abs(vocal)))
    if v_peak > 1e-6:
        vocal = vocal * (0.75 / v_peak)

    dur = max(len(vocal) / out_sr, max((n.end for n in notes), default=0.0) + 0.2)
    melody = synthesize_melody_wav(notes, dur, sr=out_sr)

    # Pad to same length
    n_len = max(len(vocal), len(melody))
    v_pad = np.pad(vocal, (0, n_len - len(vocal)))
    m_pad = np.pad(melody, (0, n_len - len(melody)))

    sf.write(melody_wav_path, m_pad, out_sr)

    # Blended stereo: vocal slightly left-centered, synth melody slightly right-centered
    left = 0.75 * v_pad + 0.45 * m_pad
    right = 0.45 * v_pad + 0.75 * m_pad
    stereo = np.stack([left, right], axis=1)
    s_peak = float(np.max(np.abs(stereo)))
    if s_peak > 0.95:
        stereo = stereo * (0.92 / s_peak)
    sf.write(compare_wav_path, stereo, out_sr)
    return melody_wav_path, compare_wav_path


def plot_pitch_and_notes(
    cleaned_midi: np.ndarray,
    notes: List[NoteEvent],
    hop_sec: float,
    output_png: str,
    max_preview_sec: float = 45.0,
) -> str:
    """Plot continuous vocal F0 curve overlaid with extracted MIDI note blocks."""
    times = np.arange(len(cleaned_midi)) * hop_sec
    total_dur = times[-1] if len(times) > 0 else 1.0
    end_t = min(total_dur, max_preview_sec)

    fig, ax = plt.subplots(figsize=(13, 4.5), dpi=130)
    mask = times <= end_t
    ax.plot(times[mask], cleaned_midi[mask], color="#2563EB", linewidth=1.3, alpha=0.85, label="Vocal F0 Curve (Calibrated)")

    visible_pitches = []
    for n in notes:
        if n.start > end_t:
            continue
        vis_end = min(n.end, end_t)
        ax.barh(
            y=n.pitch,
            width=max(0.02, vis_end - n.start),
            left=n.start,
            height=0.72,
            color="#F97316",
            edgecolor="#9A3412",
            linewidth=0.8,
            alpha=0.65,
        )
        visible_pitches.append(n.pitch)

    if visible_pitches:
        p_lo = min(visible_pitches) - 2
        p_hi = max(visible_pitches) + 2
        ax.set_ylim(p_lo, p_hi)
        yticks = list(range(int(p_lo), int(p_hi) + 1))
        ax.set_yticks(yticks)
        ax.set_yticklabels([midi_to_name(p) for p in yticks], fontsize=8)

    ax.set_xlim(0, end_t)
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Pitch (MIDI Note)")
    title_suffix = f" (First {end_t:.0f}s)" if total_dur > max_preview_sec else ""
    ax.set_title(f"Vocal Pitch Curve vs. Transcribed Notes{title_suffix}")
    ax.grid(True, linestyle="--", alpha=0.35)
    # Custom legend entry for note blocks
    from matplotlib.patches import Patch
    handles, labels = ax.get_legend_handles_labels()
    handles.append(Patch(facecolor="#F97316", edgecolor="#9A3412", alpha=0.65, label="Extracted MIDI Notes"))
    ax.legend(handles=handles, loc="upper right")
    plt.tight_layout()
    fig.savefig(output_png)
    plt.close(fig)
    return output_png


# ==============================================================================
# 去除人聲／純伴奏＆卡拉OK混音與多格式匯出工具
# ==============================================================================


def ensure_stereo(audio: np.ndarray) -> np.ndarray:
    """Normalize any 1D/2D audio array into (samples, 2) float32 stereo."""
    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        return np.stack([arr, arr], axis=1)
    if arr.shape[1] == 1:
        return np.repeat(arr, 2, axis=1)
    if arr.shape[1] > 2:
        return arr[:, :2]
    return arr


def shift_pitch_stereo(audio_stereo: np.ndarray, sr: int, semitones: float) -> np.ndarray:
    """Shift pitch of a stereo (samples, 2) float32 track by semitones (0 = lossless bypass)."""
    if abs(float(semitones)) < 1e-4:
        return audio_stereo
    st = ensure_stereo(audio_stereo)
    left = librosa.effects.pitch_shift(st[:, 0], sr=sr, n_steps=float(semitones))
    right = librosa.effects.pitch_shift(st[:, 1], sr=sr, n_steps=float(semitones))
    n_len = min(len(left), len(right))
    return np.stack([left[:n_len], right[:n_len]], axis=1).astype(np.float32)


def mix_instrumental_and_backing(
    inst_path: str,
    backing_path: Optional[str] = None,
    backing_gain: float = 1.0,
    key_shift: float = 0.0,
) -> Tuple[np.ndarray, int]:
    """
    Build either:
    - Pure Instrumental (when backing_path is None or backing_gain <= 0)
    - Karaoke track (Pure Instrumental + backing_gain * Backing Vocals)
    with optional stereo pitch shift (±6 semitones) and soft peak safety limiting.
    """
    inst_data, sr = sf.read(inst_path, dtype="float32", always_2d=True)
    mixed = ensure_stereo(inst_data)

    if backing_path and float(backing_gain) > 0.0:
        back_data, b_sr = sf.read(backing_path, dtype="float32", always_2d=True)
        back = ensure_stereo(back_data)
        if b_sr != sr:
            b_l = librosa.resample(back[:, 0], orig_sr=b_sr, target_sr=sr)
            b_r = librosa.resample(back[:, 1], orig_sr=b_sr, target_sr=sr)
            back = np.stack([b_l, b_r], axis=1).astype(np.float32)
        n_len = max(len(mixed), len(back))
        if len(mixed) < n_len:
            mixed = np.pad(mixed, ((0, n_len - len(mixed)), (0, 0)))
        if len(back) < n_len:
            back = np.pad(back, ((0, n_len - len(back)), (0, 0)))
        mixed = mixed + (float(backing_gain) * back)

    if abs(float(key_shift)) >= 1e-4:
        mixed = shift_pitch_stereo(mixed, sr, float(key_shift))

    peak = float(np.max(np.abs(mixed))) if mixed.size > 0 else 0.0
    if peak > 0.98:
        mixed = mixed * (0.97 / peak)
    return mixed.astype(np.float32), int(sr)


def export_audio_file(
    audio_stereo: np.ndarray,
    sr: int,
    base_path_no_ext: str,
    fmt: str = "WAV",
) -> str:
    """
    Export stereo audio to WAV (16-bit PCM), FLAC (lossless), or MP3 (320kbps via ffmpeg).
    Falls back to WAV if MP3 requested when ffmpeg is unavailable.
    """
    import shutil as _shutil
    import subprocess as _subprocess

    fmt_u = (fmt or "WAV").strip().upper()
    st = ensure_stereo(audio_stereo)

    if fmt_u == "FLAC":
        out_path = f"{base_path_no_ext}.flac"
        sf.write(out_path, st, sr, format="FLAC")
        return out_path

    wav_path = f"{base_path_no_ext}.wav"
    sf.write(wav_path, st, sr, subtype="PCM_16")

    if fmt_u == "MP3" and _shutil.which("ffmpeg"):
        mp3_path = f"{base_path_no_ext}.mp3"
        try:
            _subprocess.run(
                ["ffmpeg", "-y", "-loglevel", "error", "-i", wav_path, "-b:a", "320k", mp3_path],
                check=True,
            )
            return mp3_path
        except Exception:
            return wav_path

    return wav_path


# ==============================================================================
# GAME (OpenVPI Generative Adaptive MIDI Extractor) 安全分段與後處理模組
# ==============================================================================


def slice_audio_smart(
    audio: np.ndarray,
    sr: int,
    max_chunk_sec: float = 28.0,
    min_chunk_sec: float = 10.0,
) -> List[Tuple[int, int]]:
    """
    Slice long audio into safe chunks (<= max_chunk_sec) by picking the quietest
    RMS breath/silence valley inside [min_chunk_sec, max_chunk_sec].
    Prevents memory overflow on long continuous vocal tracks.
    Returns list of (start_sample, end_sample).
    """
    n_samples = len(audio)
    max_s = int(round(max_chunk_sec * sr))
    min_s = int(round(min_chunk_sec * sr))
    pref_s = int(round(max(min_chunk_sec, max_chunk_sec * 0.6) * sr))

    if n_samples <= max_s:
        return [(0, n_samples)]

    # Compute 20ms hop RMS envelope for finding breath/silence valleys
    hop = max(1, int(round(0.02 * sr)))
    rms = librosa.feature.rms(y=audio, frame_length=hop * 4, hop_length=hop, center=True)[0]
    rms_smooth = median_filter(rms, size=5, mode="nearest")

    chunks: List[Tuple[int, int]] = []
    cur = 0
    while cur < n_samples:
        if (n_samples - cur) <= max_s:
            chunks.append((cur, n_samples))
            break

        # Prefer cutting in [cur + pref_s, cur + max_s] for balanced chunk sizes
        search_lo = min(n_samples - 1, cur + pref_s)
        search_hi = min(n_samples, cur + max_s)
        f_lo = max(0, search_lo // hop)
        f_hi = min(len(rms_smooth), max(f_lo + 1, search_hi // hop))

        best_f = f_lo + int(np.argmin(rms_smooth[f_lo:f_hi]))
        cut = min(n_samples, max(cur + min_s, best_f * hop))
        chunks.append((cur, cut))
        cur = cut

    return chunks


def estimate_tuning_offset_from_notes(raw_notes: List[Tuple[float, float, float]]) -> float:
    """
    Estimate global tuning offset (in semitones, [-0.45, +0.45]) from GAME's
    duration-weighted floating-point MIDI predictions.
    """
    if len(raw_notes) < 3:
        return 0.0
    sin_sum = 0.0
    cos_sum = 0.0
    for s, e, midi_val in raw_notes:
        dur = max(0.02, float(e - s))
        frac = float(midi_val) - round(float(midi_val))
        ang = frac * (2.0 * np.pi)
        sin_sum += dur * math.sin(ang)
        cos_sum += dur * math.cos(ang)
    if abs(sin_sum) < 1e-9 and abs(cos_sum) < 1e-9:
        return 0.0
    offset = math.atan2(sin_sum, cos_sum) / (2.0 * np.pi)
    return float(np.clip(offset, -0.45, 0.45))


def postprocess_game_notes(
    raw_game_notes: List[Tuple[float, float, float]],
    vocal_audio: np.ndarray,
    sr: int,
    config: TranscriptionConfig,
    lyric_tokens: Optional[List[LyricToken]] = None,
) -> Tuple[List[NoteEvent], dict]:
    """
    Apply our musical post-processing pipeline to GAME's raw (start, end, float_midi) predictions:
    1. Vocal range & RMS energy gate
    2. Global Auto-Tuning calibration (cents)
    3. Optional One-Note-Per-Lyric mode OR standard lyric filtering & attachment
    4. Key detection & optional Soft Scale Snap
    5. Synthesize frame-level pitch curve for visualization compatibility
    """
    hop = config.hop_sec
    total_dur = len(vocal_audio) / float(sr) if sr > 0 else max((e for _, e, _ in raw_game_notes), default=1.0)
    n_frames = max(1, int(math.ceil(total_dur / hop)) + 1)
    rms_db = compute_frame_rms_db(vocal_audio, sr, n_frames, hop)

    midi_min = 69.0 + 12.0 * math.log2(max(20.0, config.f0_min) / 440.0)
    midi_max = 69.0 + 12.0 * math.log2(max(config.f0_min + 10.0, config.f0_max) / 440.0)

    # 1. Range + duration + energy gate filtering
    valid_raw: List[Tuple[float, float, float, float]] = []  # (start, end, float_midi, mean_rms_db)
    for s, e, m_val in raw_game_notes:
        if m_val < midi_min or m_val > midi_max:
            continue
        if (e - s) < max(0.03, config.min_note_dur * 0.75):
            continue
        sf_i = max(0, min(n_frames - 1, int(round(s / hop))))
        ef_i = max(sf_i + 1, min(n_frames, int(round(e / hop))))
        seg_rms = float(np.mean(rms_db[sf_i:ef_i]))
        if seg_rms < config.energy_gate_db:
            continue
        valid_raw.append((float(s), float(e), float(m_val), seg_rms))

    # 2. Auto tuning calibration on GAME's floating-point semitones
    tuning_offset = 0.0
    if config.auto_tune and valid_raw:
        tuning_offset = estimate_tuning_offset_from_notes([(s, e, m) for s, e, m, _ in valid_raw])

    calibrated = [(s, e, m - tuning_offset, r_db) for s, e, m, r_db in valid_raw]

    # Build frame-level curve for pitch comparison plot
    cleaned_curve = np.full(n_frames, np.nan, dtype=np.float64)
    decoded_curve = np.full(n_frames, -1, dtype=np.int32)
    for s, e, m_cal, _ in calibrated:
        sf_i = max(0, min(n_frames - 1, int(round(s / hop))))
        ef_i = max(sf_i + 1, min(n_frames, int(round(e / hop))))
        cleaned_curve[sf_i:ef_i] = m_cal

    filtered_by_lyrics = 0
    skipped_unvoiced_lyrics = 0
    notes: List[NoteEvent] = []

    # 3A. Strict One-Character-One-Note mode using GAME's floating-point note predictions
    if config.one_note_per_lyric and lyric_tokens:
        drift_sec = 0.06
        for tok in lyric_tokens:
            overlaps = []
            for s, e, m_cal, r_db in calibrated:
                ov = min(e, tok.end) - max(s, tok.start)
                if ov > 0.01:
                    overlaps.append((ov, s, e, m_cal, r_db))
            if not overlaps:
                # Small ±60ms alignment drift rescue
                for s, e, m_cal, r_db in calibrated:
                    ov = min(e, tok.end + drift_sec) - max(s, tok.start - drift_sec)
                    if ov > 0.01:
                        overlaps.append((ov, s, e, m_cal, r_db))
            if not overlaps:
                skipped_unvoiced_lyrics += 1
                continue

            # Pick duration-weighted median pitch among overlapping GAME notes
            overlaps.sort(key=lambda x: x[3])
            total_w = sum(x[0] for x in overlaps)
            acc = 0.0
            raw_med = overlaps[0][3]
            for w, _, _, m_cal, _ in overlaps:
                acc += w
                if acc >= 0.5 * total_w:
                    raw_med = m_cal
                    break
            pitch = int(round(raw_med))
            mean_rms = float(np.mean([x[4] for x in overlaps]))
            vel = int(np.clip(55 + (mean_rms + 40.0) * (60.0 / 40.0), 45, 118))

            n_s = round(max(0.0, tok.start), 4)
            n_e = round(max(n_s + 0.05, tok.end), 4)
            if notes and n_s < notes[-1].end:
                if n_s - notes[-1].start >= 0.05:
                    notes[-1].end = n_s
                else:
                    n_s = notes[-1].end
                    n_e = max(n_e, round(n_s + 0.05, 4))

            sf_i = max(0, min(n_frames - 1, int(round(n_s / hop))))
            ef_i = max(sf_i + 1, min(n_frames, int(round(n_e / hop))))
            decoded_curve[sf_i:ef_i] = pitch
            notes.append(
                NoteEvent(
                    pitch=pitch,
                    start=n_s,
                    end=n_e,
                    velocity=vel,
                    raw_median_midi=raw_med,
                    lyric=tok.text,
                )
            )
    else:
        # 3B. Standard GAME note output + optional lyric filtering & attachment
        for s, e, m_cal, r_db in calibrated:
            if (e - s) < config.min_note_dur:
                continue
            pitch = int(round(m_cal))
            vel = int(np.clip(55 + (r_db + 40.0) * (60.0 / 40.0), 45, 118))
            n_s = round(max(0.0, s), 4)
            n_e = round(max(n_s + 0.03, e), 4)
            if notes and n_s < notes[-1].end:
                notes[-1].end = n_s
            notes.append(
                NoteEvent(
                    pitch=pitch,
                    start=n_s,
                    end=n_e,
                    velocity=vel,
                    raw_median_midi=m_cal,
                )
            )

        if lyric_tokens:
            if config.filter_outside_lyrics:
                pad = max(0.05, float(config.lyric_pad_sec))
                spans = sorted((max(0.0, tok.start - pad), tok.end + pad) for tok in lyric_tokens)
                merged_spans: List[Tuple[float, float]] = []
                for s, e in spans:
                    if merged_spans and s <= merged_spans[-1][1]:
                        merged_spans[-1] = (merged_spans[-1][0], max(merged_spans[-1][1], e))
                    else:
                        merged_spans.append((s, e))

                kept = []
                for n in notes:
                    mid = 0.5 * (n.start + n.end)
                    if any(s <= mid <= e for s, e in merged_spans):
                        kept.append(n)
                    else:
                        filtered_by_lyrics += 1
                notes = kept

            _attach_lyrics_to_notes(notes, lyric_tokens)

        for n in notes:
            sf_i = max(0, min(n_frames - 1, int(round(n.start / hop))))
            ef_i = max(sf_i + 1, min(n_frames, int(round(n.end / hop))))
            decoded_curve[sf_i:ef_i] = n.pitch

    # 4. Detect Key & Optional Soft Scale Snap
    tonic, mode, key_corr = detect_key(notes)
    if config.soft_scale_snap and notes:
        notes = apply_soft_scale_snap(notes, tonic, mode)

    meta = {
        "tuning_offset_cents": round(tuning_offset * 100.0, 1),
        "estimated_a4_hz": round(440.0 * (2.0 ** (tuning_offset / 12.0)), 1),
        "key_tonic": tonic,
        "key_mode": mode,
        "key_name": f"{NOTE_NAMES_SHARP[tonic]} {'Major (大調)' if mode == 'major' else 'Minor (小調)'}",
        "key_confidence": round(key_corr, 3),
        "cleaned_midi_curve": cleaned_curve,
        "decoded_midi_curve": decoded_curve,
        "note_count": len(notes),
        "lyric_tokens_aligned": len(lyric_tokens) if lyric_tokens else 0,
        "notes_filtered_outside_lyrics": filtered_by_lyrics,
        "skipped_unvoiced_lyrics": skipped_unvoiced_lyrics,
        "one_note_per_lyric_active": bool(config.one_note_per_lyric and lyric_tokens),
    }
    return notes, meta

