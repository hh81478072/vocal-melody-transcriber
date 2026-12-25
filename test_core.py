"""Synthetic singing voice verification test for transcriber_core.py."""

import os
import tempfile
import numpy as np
import pretty_midi
import music21

from transcriber_core import (
    TranscriptionConfig,
    f0_to_notes,
    quantize_notes,
    export_midi,
    export_musicxml,
    format_jianpu_and_notes,
    render_comparison_audio,
    plot_pitch_and_notes,
    midi_to_name,
)


def synthesize_test_vocal(sr: int = 16000, hop_sec: float = 0.01):
    """
    Create realistic singing voice audio & F0 curve for:
    C4, C4, G4, G4, A4, A4, G4 (120 BPM, 0.5s per note, last note 1.0s)
    With:
    - +18 cents global detuning
    - ±55 cents vibrato at 5.8 Hz
    - Soft amplitude dip between repeated same-pitch notes (like consonants / re-articulation)
    - Short 40ms portamento slide into A4
    - 2-frame octave glitch (+12 semitones)
    - Quiet -48 dB background noise
    """
    expected = [
        (60, 0.20, 0.68),  # C4
        (60, 0.70, 1.18),  # C4 (repeated!)
        (67, 1.20, 1.68),  # G4
        (67, 1.70, 2.18),  # G4 (repeated!)
        (69, 2.20, 2.68),  # A4
        (69, 2.70, 3.18),  # A4 (repeated!)
        (67, 3.20, 4.15),  # G4 (long)
    ]
    total_dur = 4.6
    n_samples = int(total_dur * sr)
    n_frames = int(total_dur / hop_sec)

    rng = np.random.default_rng(42)
    audio = rng.normal(0, 0.002, n_samples).astype(np.float32)  # quiet noise floor
    f0_hz = np.zeros(n_frames, dtype=np.float64)

    detune_semitones = 0.18  # +18 cents sharp

    for idx_n, (midi_p, s_t, e_t) in enumerate(expected):
        s_samp = int(s_t * sr)
        e_samp = int(e_t * sr)
        t = np.arange(e_samp - s_samp) / sr

        # Pitch curve with vibrato & optional 40ms scoop-in on A4
        vib = 0.55 * np.sin(2.0 * np.pi * 5.8 * t)
        scoop = np.zeros_like(t)
        if idx_n == 4:  # portamento scoop from G4 -> A4 over first 40ms
            scoop_len = min(int(0.04 * sr), len(t))
            scoop[:scoop_len] = np.linspace(-2.0, 0.0, scoop_len)

        midi_inst = midi_p + detune_semitones + vib + scoop
        freq_inst = 440.0 * (2.0 ** ((midi_inst - 69.0) / 12.0))
        phase = 2.0 * np.pi * np.cumsum(freq_inst) / sr

        # Vocal-like harmonic signal with syllable attack envelope
        sig = 0.7 * np.sin(phase) + 0.35 * np.sin(2 * phase) + 0.15 * np.sin(3 * phase)
        env = np.ones_like(t)
        att = min(int(0.025 * sr), len(t) // 3)
        rel = min(int(0.04 * sr), len(t) // 3)
        env[:att] = np.linspace(0.05, 1.0, att)
        env[-rel:] = np.linspace(1.0, 0.05, rel)
        audio[s_samp:e_samp] += (sig * env * 0.6).astype(np.float32)

        # Populate frame-level F0
        s_f = int(round(s_t / hop_sec))
        e_f = int(round(e_t / hop_sec))
        for f in range(s_f, min(e_f, n_frames)):
            lt = (f * hop_sec) - s_t
            v = 0.55 * np.sin(2.0 * np.pi * 5.8 * lt)
            sc = (-2.0 * (1.0 - lt / 0.04)) if (idx_n == 4 and lt < 0.04) else 0.0
            m_val = midi_p + detune_semitones + v + sc
            f0_hz[f] = 440.0 * (2.0 ** ((m_val - 69.0) / 12.0))

    # Inject a nasty 2-frame octave glitch inside the first G4
    f0_hz[140:142] *= 2.0

    # Inject quiet background F0 bleed during silence (should be gated out by RMS energy gate)
    f0_hz[430:450] = 330.0

    return audio, sr, f0_hz, [p for p, _, _ in expected]


def main():
    audio, sr, f0_hz, expected_pitches = synthesize_test_vocal()
    cfg = TranscriptionConfig(
        auto_tune=True,
        vibrato_smoothing=3.5,
        split_repeated_notes=True,
        onset_sensitivity=0.60,
        min_note_dur=0.08,
        quantize_grid="1/16",
    )

    notes, meta = f0_to_notes(f0_hz, audio, sr, cfg)
    got_pitches = [n.pitch for n in notes]

    print("Expected pitches:", [midi_to_name(p) for p in expected_pitches])
    print("Detected pitches:", [midi_to_name(p) for p in got_pitches])
    print("Metadata:", {k: v for k, v in meta.items() if "curve" not in k})

    assert abs(meta["tuning_offset_cents"] - 18.0) < 5.0, f"Tuning calibration off: {meta['tuning_offset_cents']}"
    assert got_pitches == expected_pitches, f"Mismatch! expected {expected_pitches}, got {got_pitches}"

    q_notes = quantize_notes(notes, bpm=120.0, grid="1/16")
    print("Quantized count:", len(q_notes))
    assert [n.pitch for n in q_notes] == expected_pitches

    jianpu = format_jianpu_and_notes(q_notes, bpm=120.0, key_tonic=meta["key_tonic"], key_mode=meta["key_mode"])
    print("\n" + jianpu)

    with tempfile.TemporaryDirectory() as tmp:
        mid_path = os.path.join(tmp, "test.mid")
        xml_path = os.path.join(tmp, "test.musicxml")
        mel_wav = os.path.join(tmp, "melody.wav")
        cmp_wav = os.path.join(tmp, "compare.wav")
        png_path = os.path.join(tmp, "plot.png")

        export_midi(q_notes, mid_path, bpm=120.0)
        pm = pretty_midi.PrettyMIDI(mid_path)
        assert len(pm.instruments[0].notes) == len(expected_pitches)

        export_musicxml(q_notes, xml_path, bpm=120.0, key_tonic=meta["key_tonic"], key_mode=meta["key_mode"])
        parsed = music21.converter.parse(xml_path)
        assert len(list(parsed.flatten().notes)) >= len(expected_pitches)

        render_comparison_audio(audio, sr, notes, mel_wav, cmp_wav)
        assert os.path.getsize(mel_wav) > 1000
        assert os.path.getsize(cmp_wav) > 1000

        plot_pitch_and_notes(meta["cleaned_midi_curve"], notes, cfg.hop_sec, png_path)
        assert os.path.getsize(png_path) > 5000

    print("\nALL TESTS PASSED PERFECTLY!")


if __name__ == "__main__":
    main()
