"""Synthetic singing voice verification test for transcriber_core.py."""

import os
import tempfile
import numpy as np
import pretty_midi
import music21

from transcriber_core import (
    LyricToken,
    TranscriptionConfig,
    f0_to_notes,
    quantize_notes,
    export_midi,
    export_musicxml,
    format_jianpu_and_notes,
    render_comparison_audio,
    plot_pitch_and_notes,
    midi_to_name,
    tokenize_chinese_lyrics,
)


def synthesize_test_vocal(sr: int = 16000, hop_sec: float = 0.01):
    """
    Create realistic singing voice audio & F0 curve for:
    C4, C4, G4, G4, A4, A4, G4 (120 BPM, 0.5s per note, last note 1.0s)
    Plus an unscripted loud shout/bleed at t=4.25..4.45s to test lyric-span filtering!
    """
    expected = [
        (60, 0.20, 0.68),  # 一 C4
        (60, 0.70, 1.18),  # 閃 C4 (repeated!)
        (67, 1.20, 1.68),  # 一 G4
        (67, 1.70, 2.18),  # 閃 G4 (repeated!)
        (69, 2.20, 2.68),  # 亮 A4
        (69, 2.70, 3.18),  # 晶 A4 (repeated!)
        (67, 3.20, 3.85),  # 晶 G4 (long)
    ]
    total_dur = 4.9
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

    # Inject an unscripted loud shout/ad-lib at t=4.35..4.60s (outside lyrics!)
    s_shout, e_shout = int(4.35 * sr), int(4.60 * sr)
    t_sh = np.arange(e_shout - s_shout) / sr
    audio[s_shout:e_shout] += (0.5 * np.sin(2.0 * np.pi * 523.25 * t_sh)).astype(np.float32)
    f0_hz[435:460] = 523.25

    return audio, sr, f0_hz, expected


def main():
    # Test Chinese lyric tokenizer
    sample_lrc = """
    作詞：測試
    [00:00.20][主歌] 一閃一閃，亮晶晶！(合聲)
    [00:03.00] Baby 晚安
    """
    toks = tokenize_chinese_lyrics(sample_lrc)
    assert toks == ["一", "閃", "一", "閃", "亮", "晶", "晶", "Baby", "晚", "安"], f"Bad tokens: {toks}"

    audio, sr, f0_hz, expected = synthesize_test_vocal()
    expected_pitches = [p for p, _, _ in expected]
    chars = ["一", "閃", "一", "閃", "亮", "晶", "晶"]
    lyric_tokens = [LyricToken(text=c, start=s, end=e) for c, (_, s, e) in zip(chars, expected)]

    cfg = TranscriptionConfig(
        auto_tune=True,
        vibrato_smoothing=3.5,
        split_repeated_notes=True,
        onset_sensitivity=0.60,
        min_note_dur=0.08,
        quantize_grid="1/16",
        filter_outside_lyrics=True,
        lyric_pad_sec=0.25,
    )

    notes, meta = f0_to_notes(f0_hz, audio, sr, cfg, lyric_tokens=lyric_tokens)
    got_pitches = [n.pitch for n in notes]
    got_lyrics = [n.lyric for n in notes]

    print("Expected pitches:", [midi_to_name(p) for p in expected_pitches])
    print("Detected pitches:", [midi_to_name(p) for p in got_pitches])
    print("Detected lyrics :", got_lyrics)
    print("Metadata:", {k: v for k, v in meta.items() if "curve" not in k})

    assert abs(meta["tuning_offset_cents"] - 18.0) < 5.0, f"Tuning calibration off: {meta['tuning_offset_cents']}"
    assert got_pitches == expected_pitches, f"Mismatch! expected {expected_pitches}, got {got_pitches}"
    assert got_lyrics == chars, f"Lyrics mismatch! expected {chars}, got {got_lyrics}"
    assert meta["notes_filtered_outside_lyrics"] == 1, "Expected unscripted shout to be filtered!"

    q_notes = quantize_notes(notes, bpm=120.0, grid="1/16")
    assert [n.pitch for n in q_notes] == expected_pitches
    assert [n.lyric for n in q_notes] == chars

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
        xml_notes = list(parsed.flatten().notes)
        assert len(xml_notes) >= len(expected_pitches)
        xml_lyrics = [n.lyric for n in xml_notes if n.lyric]
        assert xml_lyrics == chars, f"MusicXML lyrics mismatch: {xml_lyrics}"

        render_comparison_audio(audio, sr, notes, mel_wav, cmp_wav)
        assert os.path.getsize(mel_wav) > 1000
        assert os.path.getsize(cmp_wav) > 1000

        plot_pitch_and_notes(meta["cleaned_midi_curve"], notes, cfg.hop_sec, png_path)
        assert os.path.getsize(png_path) > 5000

    # Test strict One-Character-One-Note mode (including an unvoiced token that should be skipped)
    tokens_with_unvoiced = lyric_tokens + [LyricToken(text="哈", start=4.72, end=4.88)]
    cfg_one = TranscriptionConfig(
        auto_tune=True,
        one_note_per_lyric=True,
        quantize_grid="1/16",
    )
    notes_one, meta_one = f0_to_notes(f0_hz, audio, sr, cfg_one, lyric_tokens=tokens_with_unvoiced)
    assert meta_one["one_note_per_lyric_active"] is True
    assert meta_one["skipped_unvoiced_lyrics"] == 1, f"Expected 1 skipped unvoiced token, got {meta_one['skipped_unvoiced_lyrics']}"
    assert [n.pitch for n in notes_one] == expected_pitches, f"One-note pitch mismatch: {[n.pitch for n in notes_one]}"
    assert [n.lyric for n in notes_one] == chars, f"One-note lyrics mismatch: {[n.lyric for n in notes_one]}"
    print("One-Note-Per-Lyric mode pitches:", [midi_to_name(n.pitch) for n in notes_one])
    print("One-Note-Per-Lyric mode lyrics :", [n.lyric for n in notes_one])

    # Test Vocal Removal / Karaoke stereo mixing, key shift & WAV/FLAC export
    import soundfile as sf
    from transcriber_core import mix_instrumental_and_backing, export_audio_file

    with tempfile.TemporaryDirectory() as tmp:
        t_arr = np.linspace(0, 1.0, 22050, endpoint=False, dtype=np.float32)
        inst_st = np.stack([0.6 * np.sin(2 * np.pi * 220 * t_arr), 0.6 * np.sin(2 * np.pi * 220 * t_arr)], axis=1)
        back_st = np.stack([0.5 * np.sin(2 * np.pi * 440 * t_arr), 0.5 * np.sin(2 * np.pi * 440 * t_arr)], axis=1)
        inst_p = os.path.join(tmp, "inst.wav")
        back_p = os.path.join(tmp, "back.wav")
        sf.write(inst_p, inst_st, 22050)
        sf.write(back_p, back_st, 22050)

        pure_mix, sr_o = mix_instrumental_and_backing(inst_p, backing_path=None, key_shift=0.0)
        assert sr_o == 22050 and pure_mix.shape == inst_st.shape
        assert float(np.max(np.abs(pure_mix))) <= 0.98

        kar_mix, sr_k = mix_instrumental_and_backing(inst_p, backing_path=back_p, backing_gain=0.8, key_shift=-2.0)
        assert sr_k == 22050 and kar_mix.ndim == 2 and kar_mix.shape[1] == 2
        assert float(np.max(np.abs(kar_mix))) <= 0.98

        wav_out = export_audio_file(pure_mix, sr_o, os.path.join(tmp, "out_pure"), fmt="WAV")
        flac_out = export_audio_file(kar_mix, sr_k, os.path.join(tmp, "out_kar"), fmt="FLAC")
        assert wav_out.endswith(".wav") and os.path.getsize(wav_out) > 1000
        assert flac_out.endswith(".flac") and os.path.getsize(flac_out) > 1000

    # Test GAME smart audio slicer on a 160-second audio (prevents Web GAME's 1-chunk crash!)
    from transcriber_core import slice_audio_smart, postprocess_game_notes
    long_sr = 16000
    long_audio = np.ones(160 * long_sr, dtype=np.float32) * 0.2
    # Put clear breath silences at 22s, 45s, 70s, 95s, 120s, 145s
    for sec in [22, 45, 70, 95, 120, 145]:
        long_audio[int((sec - 0.1) * long_sr) : int((sec + 0.1) * long_sr)] = 0.0
    chunks = slice_audio_smart(long_audio, long_sr, max_chunk_sec=28.0, min_chunk_sec=10.0)
    assert len(chunks) >= 6, f"Expected >=6 chunks for 160s audio, got {len(chunks)}"
    assert chunks[0][0] == 0 and chunks[-1][1] == len(long_audio)
    for cs, ce in chunks:
        assert (ce - cs) / long_sr <= 28.05, f"Chunk too long: {(ce - cs) / long_sr}s"
    print(f"Smart slicer split 160s audio into {len(chunks)} safe chunks (max {max((e-s)/long_sr for s,e in chunks):.1f}s)")

    # Test GAME raw floating-point note post-processing (+18 cents detuned + extra shout)
    raw_game = [(s, e, p + 0.18) for p, s, e in expected] + [(4.35, 4.60, 72.18)]
    g_notes, g_meta = postprocess_game_notes(raw_game, audio, sr, cfg, lyric_tokens=lyric_tokens)
    assert abs(g_meta["tuning_offset_cents"] - 18.0) < 2.0, f"GAME tuning off: {g_meta['tuning_offset_cents']}"
    assert [n.pitch for n in g_notes] == expected_pitches
    assert [n.lyric for n in g_notes] == chars
    assert g_meta["notes_filtered_outside_lyrics"] == 1

    g_notes_one, g_meta_one = postprocess_game_notes(raw_game, audio, sr, cfg_one, lyric_tokens=tokens_with_unvoiced)
    assert g_meta_one["one_note_per_lyric_active"] is True
    assert g_meta_one["skipped_unvoiced_lyrics"] == 1
    assert [n.pitch for n in g_notes_one] == expected_pitches
    assert [n.lyric for n in g_notes_one] == chars
    print("GAME post-processing + one-note-per-lyric mode: OK!")

    print("\nALL TESTS (FCPE + GAME + KARAOKE + LYRICS + MUSICXML) PASSED PERFECTLY!")


if __name__ == "__main__":
    main()
