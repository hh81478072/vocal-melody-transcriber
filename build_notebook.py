"""Generates the self-contained Google Colab notebook Vocal_Melody_Transcriber_Colab.ipynb."""

import json
from pathlib import Path


def to_source_lines(text: str):
    return text.splitlines(keepends=True)


def make_markdown_cell(md: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": to_source_lines(md.strip() + "\n"),
    }


def make_code_cell(code: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": to_source_lines(code.strip() + "\n"),
    }


def build_notebook():
    base_dir = Path(__file__).parent
    core_code = (base_dir / "transcriber_core.py").read_text(encoding="utf-8")

    md_intro = """# 🎤 高精度中文人聲採譜 ＆ 去除人聲工具（Google Colab 免費 GPU 版）

這個工具整合了兩大音樂實用功能，共用目前開源最強的 **BS-RoFormer + Mel-Band RoFormer** 模型，可在免費 T4 GPU 上快速執行：

### 功能 1：🎤 人聲主旋律採譜（專為中文歌、和聲與喊叫優化）
- **BS-RoFormer 人聲分離 ＋ Karaoke 去和聲（只留主唱）＋ De-Reverb 去殘響**
- **TorchFCPE 歌聲高精音高提取 ＋ 喊叫過濾門檻**
- **中文歌詞對齊輔助（選填）**：支援一般模式與 **🎯 一字一音模式**，自動濾掉非歌詞區雜音並把歌詞直接寫進 MusicXML 五線譜。

### 功能 2：🎵 去除人聲（純伴奏 ＆ 卡拉 OK 伴奏製作）
- **純樂器伴奏**：完全去除主唱與所有和聲，輸出乾淨純伴奏。
- **卡拉 OK 伴奏**：只去除主唱、**保留副歌和聲**（還可自由調整和聲音量比例！）。
- 支援 **升降 Key（±6 半音）** 與 **WAV / MP3 320kbps / FLAC 無損** 格式下載，同時附上純主唱與純和聲分軌。

### 🚀 使用前必做步驟
1. 點選上方選單：**`Runtime` → `Change runtime type` → 硬體加速器選 `T4 GPU` → `Save`**。
2. 直接按 **`Runtime` → `Run all`**（第一次約 1～2 分鐘裝套件）。
3. 滑到步驟 3，點擊產生的 **`https://xxxx.gradio.live`** 連結即可使用！
4. **省額度提醒**：用完後點 **`Runtime` → `Disconnect and delete runtime`** 釋放免費 GPU 配額。
"""

    cell_install = """# @title 步驟 1：安裝所需套件與檢查 GPU（約 1~2 分鐘）
import subprocess
import sys
import torch

has_gpu = torch.cuda.is_available()
if has_gpu:
    print(f"✅ 已連線 GPU：{torch.cuda.get_device_name(0)}")
    sep_pkg = "audio-separator[gpu]"
else:
    print("⚠️ 目前為 CPU 模式（仍可執行，但速度會慢很多）。建議到「Runtime → Change runtime type」切換為 T4 GPU。")
    sep_pkg = "audio-separator[cpu]"

packages = [
    sep_pkg,
    "torchfcpe",
    "stable-ts",
    "librosa",
    "soundfile",
    "pretty_midi",
    "music21",
    "gradio",
    "matplotlib",
    "scipy",
]

print("📦 正在安裝套件（含 BS-RoFormer、TorchFCPE、中文歌詞對齊引擎），請稍候...")
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *packages])
print("✅ 所有套件安裝完成！請繼續執行步驟 2。")
"""

    cell_core = (
        "# @title 步驟 2：載入人聲採譜與去除人聲核心引擎\n"
        + core_code
        + """

# ==============================================================================
# Colab AI 模型整合層：BS-RoFormer 人聲分離 / Karaoke 去和聲 / De-Reverb + FCPE + 中文歌詞對齊
# ==============================================================================
import gc
import hashlib
import os
import shutil
import tempfile
from pathlib import Path
import torch

MODEL_DIR = "/content/vocal_models"
os.makedirs(MODEL_DIR, exist_ok=True)

VOCAL_SEP_MODEL = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
KARAOKE_MODEL = "mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt"
DEREVERB_MODEL = "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt"

GAME_MODEL_URLS = {
    "large": "https://github.com/openvpi/GAME/releases/download/v1.0.3/GAME-1.0.3-large-onnx.zip",
    "medium": "https://github.com/openvpi/GAME/releases/download/v1.0.3/GAME-1.0.3-medium-onnx.zip",
    "small": "https://github.com/openvpi/GAME/releases/download/v1.0.3/GAME-1.0.3-small-onnx.zip",
}

_FCPE_MODEL = None
_FCPE_DEVICE = None
_GAME_SESSIONS = {}         # game_size -> dict(config, encoder, segmenter, estimator, dur2bd, bd2dur, provider)
_GAME_NOTES_CACHE = {}      # (vocal_path, game_size, lang, steps, seg_thr, est_thr) -> List[(s, e, midi)]
_WHISPER_ALIGN_MODELS = {}  # model_size -> stable_whisper model
_SEPARATION_CACHE = {}      # (sha256, do_sep, do_karaoke, do_dereverb) -> (bpm, clean_vocal_wav)
_LYRICS_CACHE = {}          # (vocal_path, lyrics_hash, whisper_size) -> List[LyricToken]
_REMOVAL_CACHE = {}         # sha256 -> {"inst": path, "all_vocals": path, "lead": path|None, "backing": path|None}


def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _resolve_sep_paths(output_files, output_dir: str):
    resolved = []
    for f in output_files:
        p = f if os.path.isabs(f) else os.path.join(output_dir, f)
        if os.path.exists(p):
            resolved.append(p)
    return resolved


def _pick_stem(paths, keywords):
    for kw in keywords:
        for p in paths:
            if kw.lower() in os.path.basename(p).lower():
                return p
    return paths[0] if paths else None


def separate_clean_vocals(
    input_audio_path: str,
    work_dir: str,
    do_separate: bool = True,
    do_karaoke: bool = True,
    do_dereverb: bool = True,
    progress_cb=None,
) -> str:
    \"\"\"
    3-stage vocal cleaning pipeline:
    1. BS-RoFormer: separate Vocals from full mix
    2. Mel-Band RoFormer Karaoke: keep Lead Vocals, strip backing harmonies & background shouts
    3. Mel-Band RoFormer De-Reverb: strip studio reverb/echo tails
    \"\"\"
    if not do_separate and not do_karaoke and not do_dereverb:
        return input_audio_path

    from audio_separator.separator import Separator

    current_path = input_audio_path

    if do_separate:
        if progress_cb:
            progress_cb(0.10, desc="步驟 1/3：用 BS-RoFormer 分離純人聲（首次會下載模型）...")
        sep_dir = os.path.join(work_dir, "step1_vocals")
        os.makedirs(sep_dir, exist_ok=True)
        sep = Separator(
            model_file_dir=MODEL_DIR,
            output_dir=sep_dir,
            output_format="WAV",
            output_single_stem="Vocals",
        )
        sep.load_model(model_filename=VOCAL_SEP_MODEL)
        out_files = _resolve_sep_paths(sep.separate(current_path), sep_dir)
        vocal_path = _pick_stem(out_files, ["(vocals)", "vocals"])
        if not vocal_path:
            raise RuntimeError("人聲分離未能產生輸出檔，請確認輸入音檔格式正確。")
        current_path = vocal_path
        del sep
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if do_karaoke:
        if progress_cb:
            progress_cb(0.30, desc="步驟 2/3：用 Karaoke 模型去除和聲與背景喊叫（只留主唱）...")
        kar_dir = os.path.join(work_dir, "step2_lead_vocal")
        os.makedirs(kar_dir, exist_ok=True)
        try:
            sep_k = Separator(
                model_file_dir=MODEL_DIR,
                output_dir=kar_dir,
                output_format="WAV",
                output_single_stem="Vocals",
            )
            sep_k.load_model(model_filename=KARAOKE_MODEL)
            out_files = _resolve_sep_paths(sep_k.separate(current_path), kar_dir)
            lead_path = _pick_stem(out_files, ["(vocals)", "lead", "vocals"])
            if lead_path:
                current_path = lead_path
            del sep_k
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as e:
            print(f"⚠️ 去除和聲模型執行略過（改用原始分離人聲）：{e}")

    if do_dereverb:
        if progress_cb:
            progress_cb(0.48, desc="步驟 3/3：去除人聲殘響與回音（De-Reverb）...")
        dr_dir = os.path.join(work_dir, "step3_dereverb")
        os.makedirs(dr_dir, exist_ok=True)
        try:
            sep_dr = Separator(
                model_file_dir=MODEL_DIR,
                output_dir=dr_dir,
                output_format="WAV",
            )
            sep_dr.load_model(model_filename=DEREVERB_MODEL)
            out_files = _resolve_sep_paths(sep_dr.separate(current_path), dr_dir)
            dry_path = _pick_stem(out_files, ["noreverb", "no reverb", "dry"])
            if dry_path:
                current_path = dry_path
            del sep_dr
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as e:
            print(f"⚠️ 去殘響模型執行略過（改用上一步人聲）：{e}")

    return current_path


def align_chinese_lyrics(
    vocal_audio_path: str,
    raw_lyrics: str,
    whisper_size: str = "small",
    progress_cb=None,
):
    \"\"\"
    Align user-provided Chinese lyrics to the clean lead vocal track at character level
    using stable-ts (Whisper forced alignment).
    \"\"\"
    tokens = tokenize_chinese_lyrics(raw_lyrics)
    if not tokens:
        return [], "未提供有效歌詞"

    cache_key = (vocal_audio_path, _text_sha256(" ".join(tokens)), whisper_size)
    if cache_key in _LYRICS_CACHE:
        return _LYRICS_CACHE[cache_key], f"已對齊 {len(_LYRICS_CACHE[cache_key])} 個字（快取）"

    if progress_cb:
        progress_cb(0.58, desc=f"正在用 Whisper ({whisper_size}) 對齊中文歌詞時間軸（共 {len(tokens)} 字）...")

    try:
        import stable_whisper

        device = "cuda" if torch.cuda.is_available() else "cpu"
        if whisper_size not in _WHISPER_ALIGN_MODELS:
            _WHISPER_ALIGN_MODELS[whisper_size] = stable_whisper.load_model(whisper_size, device=device)
        model = _WHISPER_ALIGN_MODELS[whisper_size]

        # Insert spaces between Chinese characters so stable-ts yields per-character timestamps!
        spaced_text = " ".join(tokens)
        result = model.align(
            vocal_audio_path,
            spaced_text,
            language="zh",
            regroup=False,
            original_split=False,
            vad=False,
        )

        aligned: List[LyricToken] = []
        if result is not None:
            for seg in result.segments:
                for w in getattr(seg, "words", []):
                    w_txt = w.word.strip()
                    if not w_txt:
                        continue
                    s_t = float(w.start)
                    e_t = float(w.end)
                    if e_t <= s_t:
                        e_t = s_t + 0.08
                    # If Whisper merged multiple CJK chars into one word, split duration evenly
                    sub_toks = tokenize_chinese_lyrics(w_txt)
                    if not sub_toks:
                        continue
                    if len(sub_toks) == 1:
                        aligned.append(LyricToken(text=sub_toks[0], start=s_t, end=e_t))
                    else:
                        step = (e_t - s_t) / len(sub_toks)
                        for idx_c, ch in enumerate(sub_toks):
                            aligned.append(LyricToken(text=ch, start=s_t + idx_c * step, end=s_t + (idx_c + 1) * step))

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        _LYRICS_CACHE[cache_key] = aligned
        return aligned, f"成功對齊 {len(aligned)} / {len(tokens)} 個字"
    except Exception as e:
        print(f"⚠️ 中文歌詞對齊發生錯誤（將略過歌詞輔助並繼續採譜）：{e}")
        return [], f"歌詞對齊略過（{e}）"


def extract_f0_fcpe(
    vocal_audio_16k: np.ndarray,
    sr: int = 16000,
    hop_size: int = 160,
    f0_min: float = 80.0,
    f0_max: float = 1050.0,
    threshold: float = 0.01,
) -> np.ndarray:
    \"\"\"Extract high-precision singing voice F0 using TorchFCPE (chunked for long audio).\"\"\"
    global _FCPE_MODEL, _FCPE_DEVICE
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if _FCPE_MODEL is None or _FCPE_DEVICE != device:
        from torchfcpe import spawn_bundled_infer_model
        _FCPE_MODEL = spawn_bundled_infer_model(device=device)
        _FCPE_DEVICE = device

    chunk_sec = 120
    chunk_samples = chunk_sec * sr
    total_samples = len(vocal_audio_16k)
    f0_chunks = []

    for start in range(0, total_samples, chunk_samples):
        seg = vocal_audio_16k[start : min(start + chunk_samples, total_samples)]
        if len(seg) < hop_size * 4:
            continue
        target_len = (len(seg) // hop_size) + 1
        tensor = torch.from_numpy(seg).float().unsqueeze(0).unsqueeze(-1).to(device)
        with torch.no_grad():
            f0_t = _FCPE_MODEL.infer(
                tensor,
                sr=sr,
                decoder_mode="local_argmax",
                threshold=float(threshold),
                f0_min=float(f0_min),
                f0_max=float(f0_max),
                interp_uv=False,
                output_interp_target_length=target_len,
            )
        f0_np = f0_t.squeeze().detach().cpu().numpy().astype(np.float64)
        if f0_np.ndim == 0:
            f0_np = np.array([float(f0_np)], dtype=np.float64)
        f0_chunks.append(f0_np)

    if not f0_chunks:
        return np.zeros(1, dtype=np.float64)
    return np.concatenate(f0_chunks, axis=0)


def load_game_onnx_bundle(game_size: str = "large", progress_cb=None):
    \"\"\"
    Download (once) and load OpenVPI GAME v1.0.3 ONNX models on CUDA GPU (with safe CPU fallback).
    \"\"\"
    size_key = game_size if game_size in GAME_MODEL_URLS else "large"
    if size_key in _GAME_SESSIONS:
        return _GAME_SESSIONS[size_key]

    import json as _json
    import urllib.request
    import zipfile
    import onnxruntime as ort

    target_dir = Path(MODEL_DIR) / f"game_v103_{size_key}"
    cfg_candidates = list(target_dir.rglob("config.json")) if target_dir.exists() else []

    if not cfg_candidates:
        if progress_cb:
            progress_cb(0.60, desc=f"首次下載 OpenVPI GAME v1.0.3 ({size_key}) 模型...")
        target_dir.mkdir(parents=True, exist_ok=True)
        zip_path = target_dir / f"GAME-1.0.3-{size_key}-onnx.zip"
        url = GAME_MODEL_URLS[size_key]
        print(f"⬇️ Downloading GAME v1.0.3 ({size_key}) from {url} ...")
        urllib.request.urlretrieve(url, str(zip_path))
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(target_dir)
        zip_path.unlink(missing_ok=True)
        cfg_candidates = list(target_dir.rglob("config.json"))
        if not cfg_candidates:
            raise RuntimeError(f"GAME ({size_key}) 解壓後找不到 config.json，請檢查網路下載是否完整。")

    model_root = cfg_candidates[0].parent
    cfg = _json.loads((model_root / "config.json").read_text(encoding="utf-8"))

    sess_opts = ort.SessionOptions()
    sess_opts.log_severity_level = 3

    avail = ort.get_available_providers()
    use_cuda = torch.cuda.is_available() and ("CUDAExecutionProvider" in avail)
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"] if use_cuda else ["CPUExecutionProvider"]

    def _make_sess(filename: str):
        p = str(model_root / filename)
        try:
            return ort.InferenceSession(p, sess_options=sess_opts, providers=providers)
        except Exception as e:
            print(f"⚠️ ONNX CUDA 載入 {filename} 改用 CPU：{e}")
            return ort.InferenceSession(p, sess_options=sess_opts, providers=["CPUExecutionProvider"])

    bundle = {
        "config": cfg,
        "encoder": _make_sess("encoder.onnx"),
        "segmenter": _make_sess("segmenter.onnx"),
        "estimator": _make_sess("estimator.onnx"),
        "dur2bd": _make_sess("dur2bd.onnx"),
        "bd2dur": _make_sess("bd2dur.onnx"),
    }
    bundle["provider"] = bundle["encoder"].get_providers()[0]
    _GAME_SESSIONS[size_key] = bundle
    print(f"✅ GAME v1.0.3 ({size_key}) loaded on {bundle['provider']} | languages={cfg.get('languages')}")
    return bundle


def extract_notes_game(
    clean_vocal_path: str,
    game_size: str = "large",
    game_lang: str = "zh",
    d3pm_steps: int = 8,
    seg_threshold: float = 0.25,
    est_threshold: float = 0.25,
    progress_cb=None,
):
    \"\"\"
    Run OpenVPI GAME v1.0.3 end-to-end singing-to-MIDI inference on safe breath-sliced
    chunks (<= 28 seconds each) so long songs NEVER run out of memory!
    Returns (raw_notes_list[(start, end, float_midi)], provider_name, n_chunks).
    \"\"\"
    cache_key = (
        clean_vocal_path,
        str(game_size),
        str(game_lang),
        int(d3pm_steps),
        round(float(seg_threshold), 3),
        round(float(est_threshold), 3),
    )
    if cache_key in _GAME_NOTES_CACHE:
        return _GAME_NOTES_CACHE[cache_key]

    bundle = load_game_onnx_bundle(game_size=game_size, progress_cb=progress_cb)
    cfg = bundle["config"]
    sr_game = int(cfg.get("samplerate", 44100))
    use_loop = bool(cfg.get("loop", True))
    lang_map = cfg.get("languages") or {}
    lang_id_val = int(lang_map.get(game_lang, 0)) if game_lang != "auto" else 0

    enc_sess = bundle["encoder"]
    seg_sess = bundle["segmenter"]
    est_sess = bundle["estimator"]
    dur2bd_sess = bundle["dur2bd"]
    bd2dur_sess = bundle["bd2dur"]
    seg_input_names = {inp.name for inp in seg_sess.get_inputs()}

    audio_full, _ = librosa.load(clean_vocal_path, sr=sr_game, mono=True)
    audio_full = audio_full.astype(np.float32)
    chunks = slice_audio_smart(audio_full, sr_game, max_chunk_sec=28.0, min_chunk_sec=10.0)

    raw_notes = []
    steps = max(1, int(d3pm_steps))
    thr_seg = np.array(float(seg_threshold), dtype=np.float32)
    thr_est = np.array(float(est_threshold), dtype=np.float32)
    rad_val = np.array(2, dtype=np.int64)
    lang_arr = np.array([lang_id_val], dtype=np.int64)

    for c_idx, (s_samp, e_samp) in enumerate(chunks):
        if progress_cb:
            frac = 0.65 + 0.16 * (c_idx / max(1, len(chunks)))
            progress_cb(frac, desc=f"正在用 GAME ({game_size}) 端到端辨識歌聲（第 {c_idx + 1}/{len(chunks)} 段）...")

        chunk = audio_full[s_samp:e_samp]
        if len(chunk) < int(0.15 * sr_game):
            continue
        # Skip completely silent chunks
        if float(np.max(np.abs(chunk))) < 1e-4:
            continue

        offset_sec = s_samp / float(sr_game)
        chunk_dur = len(chunk) / float(sr_game)
        waveform = chunk[None, :]
        dur_arr = np.array([chunk_dur], dtype=np.float32)

        x_seg, x_est, maskT = enc_sess.run(
            ["x_seg", "x_est", "maskT"],
            {"waveform": waveform, "duration": dur_arr},
        )
        known_durations = np.array([[chunk_dur]], dtype=np.float32)
        (known_boundaries,) = dur2bd_sess.run(
            ["boundaries"],
            {"durations": known_durations, "maskT": maskT},
        )

        if use_loop and ("t" in seg_input_names) and ("prev_boundaries" in seg_input_names):
            boundaries = known_boundaries
            for step_i in range(steps):
                t_arr = np.array([step_i / float(steps)], dtype=np.float32)
                seg_in = {
                    "x_seg": x_seg,
                    "known_boundaries": known_boundaries,
                    "prev_boundaries": boundaries,
                    "t": t_arr,
                    "maskT": maskT,
                    "threshold": thr_seg,
                    "radius": rad_val,
                }
                if "language" in seg_input_names:
                    seg_in["language"] = lang_arr
                (boundaries,) = seg_sess.run(["boundaries"], seg_in)
        else:
            seg_in = {
                "x_seg": x_seg,
                "known_boundaries": known_boundaries,
                "maskT": maskT,
                "threshold": thr_seg,
                "radius": rad_val,
            }
            if "language" in seg_input_names:
                seg_in["language"] = lang_arr
            (boundaries,) = seg_sess.run(["boundaries"], seg_in)

        durations_n, maskN = bd2dur_sess.run(
            ["durations", "maskN"],
            {"boundaries": boundaries, "maskT": maskT},
        )
        presence, scores = est_sess.run(
            ["presence", "scores"],
            {
                "x_est": x_est,
                "boundaries": boundaries,
                "maskT": maskT,
                "maskN": maskN,
                "threshold": thr_est,
            },
        )

        cursor = 0.0
        n_count = durations_n.shape[1]
        for i in range(n_count):
            if not bool(maskN[0, i]):
                break
            d_sec = float(durations_n[0, i])
            if bool(presence[0, i]) and float(scores[0, i]) > 0.0 and d_sec > 0.01:
                raw_notes.append((offset_sec + cursor, offset_sec + cursor + d_sec, float(scores[0, i])))
            cursor += d_sec

    res = (raw_notes, bundle["provider"], len(chunks))
    _GAME_NOTES_CACHE[cache_key] = res
    return res


def run_vocal_transcription_pipeline(
    audio_path: str,
    engine: str = "GAME（中日文端到端 AI 模型，推薦）",
    game_size: str = "large",
    game_lang: str = "zh",
    game_steps: int = 8,
    game_seg_thresh: float = 0.25,
    game_est_thresh: float = 0.25,
    lyrics_text: str = "",
    whisper_size: str = "small",
    filter_outside_lyrics: bool = True,
    one_note_per_lyric: bool = False,
    do_separate: bool = True,
    do_karaoke: bool = True,
    do_dereverb: bool = True,
    auto_tune: bool = True,
    soft_scale_snap: bool = False,
    fcpe_threshold: float = 0.01,
    vibrato_smoothing: float = 3.5,
    split_repeated_notes: bool = True,
    onset_sensitivity: float = 0.55,
    energy_gate_db: float = -38.0,
    min_note_dur: float = 0.08,
    f0_min: float = 80.0,
    f0_max: float = 1050.0,
    manual_bpm: float = 0.0,
    quantize_grid: str = "1/16",
    time_signature: str = "4/4",
    progress=None,
):
    if not audio_path or not os.path.exists(audio_path):
        raise ValueError("請先上傳一個音檔（MP3 / WAV / FLAC / M4A / OGG）！")

    work_dir = tempfile.mkdtemp(prefix="vocal_transcribe_")
    base_name = Path(audio_path).stem
    cache_key = (_file_sha256(audio_path), bool(do_separate), bool(do_karaoke), bool(do_dereverb))

    # 0 & 1. Reuse cached vocal cleaning + BPM when tweaking post-processing parameters on the same song!
    if cache_key in _SEPARATION_CACHE and os.path.exists(_SEPARATION_CACHE[cache_key][1]):
        auto_bpm, clean_vocal_path = _SEPARATION_CACHE[cache_key]
        if progress:
            progress(0.45, desc="命中主唱分離快取，直接進入對齊與採譜...")
    else:
        if progress:
            progress(0.05, desc="讀取音檔與分析曲速（BPM）...")
        mix_audio, mix_sr = librosa.load(audio_path, sr=22050, mono=True)
        auto_bpm = estimate_bpm(mix_audio, mix_sr)

        clean_vocal_path = separate_clean_vocals(
            audio_path,
            work_dir=work_dir,
            do_separate=do_separate,
            do_karaoke=do_karaoke,
            do_dereverb=do_dereverb,
            progress_cb=progress,
        )
        cache_dir = "/content/vocal_cache"
        os.makedirs(cache_dir, exist_ok=True)
        cached_vocal = os.path.join(
            cache_dir,
            f"{cache_key[0][:12]}_{int(do_separate)}_{int(do_karaoke)}_{int(do_dereverb)}.wav",
        )
        shutil.copy2(clean_vocal_path, cached_vocal)
        clean_vocal_path = cached_vocal
        _SEPARATION_CACHE[cache_key] = (auto_bpm, clean_vocal_path)

    bpm = float(manual_bpm) if (manual_bpm and manual_bpm > 20) else auto_bpm

    # 1.5 Optional Chinese lyrics forced alignment
    lyric_tokens = []
    lyric_status = "未使用歌詞輔助"
    if lyrics_text and lyrics_text.strip():
        lyric_tokens, lyric_status = align_chinese_lyrics(
            clean_vocal_path,
            raw_lyrics=lyrics_text,
            whisper_size=whisper_size,
            progress_cb=progress,
        )

    # 2. Load separated lead vocal at 16kHz (used for RMS energy gating, FCPE, & audio comparison)
    vocal_16k, sr16 = librosa.load(clean_vocal_path, sr=16000, mono=True)

    cfg = TranscriptionConfig(
        hop_sec=0.01,
        f0_min=float(f0_min),
        f0_max=float(f0_max),
        energy_gate_db=float(energy_gate_db),
        auto_tune=bool(auto_tune),
        vibrato_smoothing=float(vibrato_smoothing),
        min_note_dur=float(min_note_dur),
        split_repeated_notes=bool(split_repeated_notes),
        onset_sensitivity=float(onset_sensitivity),
        soft_scale_snap=bool(soft_scale_snap),
        quantize_grid=str(quantize_grid),
        manual_bpm=float(manual_bpm),
        time_signature=str(time_signature),
        filter_outside_lyrics=bool(filter_outside_lyrics),
        one_note_per_lyric=bool(one_note_per_lyric),
    )

    use_game = str(engine).startswith("GAME")
    if use_game:
        raw_game_notes, provider_name, n_chunks = extract_notes_game(
            clean_vocal_path=clean_vocal_path,
            game_size=game_size,
            game_lang=game_lang,
            d3pm_steps=int(game_steps),
            seg_threshold=float(game_seg_thresh),
            est_threshold=float(game_est_thresh),
            progress_cb=progress,
        )
        if progress:
            progress(0.84, desc="正在對 GAME 辨識結果進行調音校正、歌詞對應與量化...")
        notes_raw, meta = postprocess_game_notes(
            raw_game_notes, vocal_16k, sr16, cfg, lyric_tokens=lyric_tokens or None
        )
        engine_desc = f"GAME v1.0.3 (`{game_size}` / 語言 `{game_lang}` / `{n_chunks}` 安全分段 / `{provider_name}`)"
    else:
        if progress:
            progress(0.70, desc="正在用 FCPE 提取高精度主唱音高曲線...")
        f0_hz = extract_f0_fcpe(
            vocal_16k,
            sr=sr16,
            hop_size=160,
            f0_min=f0_min,
            f0_max=f0_max,
            threshold=float(fcpe_threshold),
        )
        if progress:
            progress(0.82, desc="正在進行調音校正、抖音平滑、同音切分與歌詞對應...")
        notes_raw, meta = f0_to_notes(f0_hz, vocal_16k, sr16, cfg, lyric_tokens=lyric_tokens or None)
        engine_desc = f"TorchFCPE（有聲門檻 `{fcpe_threshold}` / 抖音平滑 `{vibrato_smoothing}`）"

    notes_quant = quantize_notes(notes_raw, bpm=bpm, grid=quantize_grid)

    # 4. Export MIDI, MusicXML (with lyrics!), Comparison Audio, Visual Plot & Jianpu preview
    if progress:
        progress(0.92, desc="正在產生 MIDI、帶歌詞 MusicXML 五線譜與對照試聽音檔...")
    out_dir = os.path.join(work_dir, "outputs")
    os.makedirs(out_dir, exist_ok=True)

    mid_quant_path = os.path.join(out_dir, f"{base_name}_melody_quantized.mid")
    mid_raw_path = os.path.join(out_dir, f"{base_name}_melody_expressive.mid")
    xml_path = os.path.join(out_dir, f"{base_name}_melody_sheet.musicxml")
    melody_wav_path = os.path.join(out_dir, f"{base_name}_melody_synth.wav")
    compare_wav_path = os.path.join(out_dir, f"{base_name}_compare_vocal_melody.wav")
    plot_png_path = os.path.join(out_dir, f"{base_name}_pitch_check.png")
    vocal_out_wav = os.path.join(out_dir, f"{base_name}_lead_vocal_clean.wav")
    sf.write(vocal_out_wav, vocal_16k, sr16)

    export_midi(notes_quant, mid_quant_path, bpm=bpm)
    export_midi(notes_raw, mid_raw_path, bpm=bpm)
    export_musicxml(
        notes_quant,
        xml_path,
        bpm=bpm,
        key_tonic=meta["key_tonic"],
        key_mode=meta["key_mode"],
        time_signature=time_signature,
    )
    render_comparison_audio(vocal_16k, sr16, notes_raw, melody_wav_path, compare_wav_path)
    plot_pitch_and_notes(meta["cleaned_midi_curve"], notes_raw, cfg.hop_sec, plot_png_path)

    beats_per_bar = int(time_signature.split("/")[0]) if "/" in time_signature else 4
    jianpu_text = format_jianpu_and_notes(
        notes_quant, bpm=bpm, key_tonic=meta["key_tonic"], key_mode=meta["key_mode"], beats_per_bar=beats_per_bar
    )

    if meta.get("one_note_per_lyric_active"):
        mode_desc = f"一字一音模式（略過 `{meta['skipped_unvoiced_lyrics']}` 個無音高／氣音字）"
    elif one_note_per_lyric and not lyric_tokens:
        mode_desc = "標準模式（⚠️ 已勾選一字一音但未貼上歌詞，請貼上中文歌詞以啟用）"
    elif lyric_tokens:
        mode_desc = f"標準歌詞輔助模式（濾掉 `{meta['notes_filtered_outside_lyrics']}` 個非歌詞區雜音／喊叫）"
    else:
        mode_desc = "標準模式（無歌詞）"

    summary = (
        f"### ✅ 採譜完成摘要\\n"
        f"- **採譜引擎**：{engine_desc}\\n"
        f"- **採譜模式**：{mode_desc}\\n"
        f"- **偵測調性**：`{meta['key_name']}`（信心度 {meta['key_confidence']:.2f}）\\n"
        f"- **偵測曲速**：`{bpm:.1f} BPM`（拍號 `{time_signature}`）\\n"
        f"- **調音偏移校正**：`{meta['tuning_offset_cents']:+.1f} cents`（估算 A4 ≈ `{meta['estimated_a4_hz']} Hz`）\\n"
        f"- **共擷取音符**：`{len(notes_raw)}` 個（量化後 `{len(notes_quant)}` 個）\\n"
        f"- **歌詞對齊狀態**：{lyric_status}\\n\\n"
        f"> 💡 **驗收小技巧**：先聽 **「① 原主唱＋採譜旋律疊加對照」**；可以一鍵切換 **GAME / FCPE** 引擎或開關「一字一音」比較效果（同一首歌已快取主唱分離，重跑只要幾秒）！"
    )

    if progress:
        progress(1.0, desc="完成！")

    return (
        summary,
        compare_wav_path,
        melody_wav_path,
        vocal_out_wav,
        plot_png_path,
        jianpu_text,
        mid_quant_path,
        mid_raw_path,
        xml_path,
    )

def run_vocal_removal_pipeline(
    audio_path: str,
    mode: str = "純伴奏 ＋ 卡拉OK 都輸出（推薦）",
    backing_volume: float = 1.0,
    key_shift: int = 0,
    output_format: str = "WAV",
    progress=None,
):
    \"\"\"
    High-precision vocal removal & Karaoke studio:
    1. BS-RoFormer splits full mix -> Pure Instrumental + All Vocals
    2. Mel-Band RoFormer Karaoke splits All Vocals -> Lead Vocals + Backing Vocals
    3. Mixes Pure Instrumental (+ adjustable Backing Vocals for Karaoke) with optional ±6 semitone key shift
       and exports WAV / MP3 320kbps / FLAC.
    \"\"\"
    if not audio_path or not os.path.exists(audio_path):
        raise ValueError("請先上傳一個音檔（MP3 / WAV / FLAC / M4A / OGG）！")

    need_pure = mode != "只輸出卡拉OK（去主唱、保留和聲）"
    need_karaoke = mode != "只輸出純伴奏（完全去人聲，最快）"

    work_dir = tempfile.mkdtemp(prefix="vocal_remove_")
    base_name = Path(audio_path).stem
    file_hash = _file_sha256(audio_path)
    cache_entry = _REMOVAL_CACHE.get(file_hash)
    cache_dir = os.path.join("/content/removal_cache", file_hash[:12])
    os.makedirs(cache_dir, exist_ok=True)

    from audio_separator.separator import Separator

    # Stage 1: BS-RoFormer -> Pure Instrumental + All Vocals
    if (
        cache_entry
        and cache_entry.get("inst")
        and os.path.exists(cache_entry["inst"])
        and cache_entry.get("all_vocals")
        and os.path.exists(cache_entry["all_vocals"])
    ):
        inst_wav = cache_entry["inst"]
        all_vocals_wav = cache_entry["all_vocals"]
        if progress:
            progress(0.40, desc="命中純伴奏分離快取...")
    else:
        if progress:
            progress(0.10, desc="步驟 1/2：用 BS-RoFormer 分離純樂器伴奏與人聲（首次會下載模型）...")
        s1_dir = os.path.join(work_dir, "s1_bsroformer")
        os.makedirs(s1_dir, exist_ok=True)
        sep1 = Separator(
            model_file_dir=MODEL_DIR,
            output_dir=s1_dir,
            output_format="WAV",
        )
        sep1.load_model(model_filename=VOCAL_SEP_MODEL)
        out1 = _resolve_sep_paths(sep1.separate(audio_path), s1_dir)
        inst_src = _pick_stem(out1, ["(instrumental)", "instrumental", "no_vocals"])
        voc_src = _pick_stem(out1, ["(vocals)", "vocals"])
        if not inst_src or not voc_src:
            raise RuntimeError("BS-RoFormer 分離未產生完整伴奏與人聲檔，請確認輸入音檔正常。")

        inst_wav = os.path.join(cache_dir, "pure_instrumental.wav")
        all_vocals_wav = os.path.join(cache_dir, "all_vocals.wav")
        shutil.copy2(inst_src, inst_wav)
        shutil.copy2(voc_src, all_vocals_wav)
        cache_entry = {"inst": inst_wav, "all_vocals": all_vocals_wav, "lead": None, "backing": None}
        _REMOVAL_CACHE[file_hash] = cache_entry

        del sep1
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Stage 2: Mel-Band RoFormer Karaoke on All Vocals -> Lead Vocals + Backing Vocals
    lead_wav = cache_entry.get("lead")
    backing_wav = cache_entry.get("backing")
    if need_karaoke:
        if lead_wav and os.path.exists(lead_wav) and backing_wav and os.path.exists(backing_wav):
            if progress:
                progress(0.75, desc="命中主唱／和聲分離快取，直接混音匯出...")
        else:
            if progress:
                progress(0.50, desc="步驟 2/2：用 Karaoke 模型拆開主唱與副歌和聲（保留和聲用）...")
            s2_dir = os.path.join(work_dir, "s2_karaoke")
            os.makedirs(s2_dir, exist_ok=True)
            sep2 = Separator(
                model_file_dir=MODEL_DIR,
                output_dir=s2_dir,
                output_format="WAV",
            )
            sep2.load_model(model_filename=KARAOKE_MODEL)
            out2 = _resolve_sep_paths(sep2.separate(all_vocals_wav), s2_dir)
            lead_src = _pick_stem(out2, ["(vocals)", "lead", "vocals"])
            back_src = _pick_stem(out2, ["(instrumental)", "backing", "instrumental"])
            if lead_src:
                lead_wav = os.path.join(cache_dir, "lead_vocals.wav")
                shutil.copy2(lead_src, lead_wav)
                cache_entry["lead"] = lead_wav
            if back_src:
                backing_wav = os.path.join(cache_dir, "backing_vocals.wav")
                shutil.copy2(back_src, backing_wav)
                cache_entry["backing"] = backing_wav

            del sep2
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Stage 3: Mix, optional pitch shift (±6 semitones), and export in WAV / MP3 / FLAC
    if progress:
        progress(0.85, desc=f"正在混音並匯出 {output_format} 音檔...")

    out_dir = os.path.join(work_dir, "outputs")
    os.makedirs(out_dir, exist_ok=True)
    key_tag = f"_key{int(key_shift):+d}" if int(key_shift) != 0 else ""

    pure_out_path = None
    if need_pure:
        pure_audio, pure_sr = mix_instrumental_and_backing(
            inst_wav, backing_path=None, backing_gain=0.0, key_shift=float(key_shift)
        )
        pure_out_path = export_audio_file(
            pure_audio, pure_sr, os.path.join(out_dir, f"{base_name}_純伴奏{key_tag}"), fmt=output_format
        )

    karaoke_out_path = None
    if need_karaoke:
        kar_audio, kar_sr = mix_instrumental_and_backing(
            inst_wav, backing_path=backing_wav, backing_gain=float(backing_volume), key_shift=float(key_shift)
        )
        vol_tag = f"_和聲{int(round(backing_volume * 100))}pct"
        karaoke_out_path = export_audio_file(
            kar_audio, kar_sr, os.path.join(out_dir, f"{base_name}_卡拉OK{vol_tag}{key_tag}"), fmt=output_format
        )

    # Export clean vocal stems (pure lead if karaoke ran, else full vocals) + backing vocals
    vocal_src_for_out = lead_wav if (lead_wav and os.path.exists(lead_wav)) else all_vocals_wav
    voc_audio, voc_sr = mix_instrumental_and_backing(
        vocal_src_for_out, backing_path=None, backing_gain=0.0, key_shift=float(key_shift)
    )
    voc_label = "純主唱" if (lead_wav and os.path.exists(lead_wav)) else "完整人聲"
    vocal_out_path = export_audio_file(
        voc_audio, voc_sr, os.path.join(out_dir, f"{base_name}_{voc_label}{key_tag}"), fmt=output_format
    )

    backing_out_path = None
    if backing_wav and os.path.exists(backing_wav):
        bk_audio, bk_sr = mix_instrumental_and_backing(
            backing_wav, backing_path=None, backing_gain=0.0, key_shift=float(key_shift)
        )
        backing_out_path = export_audio_file(
            bk_audio, bk_sr, os.path.join(out_dir, f"{base_name}_純和聲{key_tag}"), fmt=output_format
        )

    key_desc = "原調（0 半音）" if int(key_shift) == 0 else f"{int(key_shift):+d} 半音"
    summary = (
        f"### ✅ 去除人聲完成！\\n"
        f"- **輸出模式**：`{mode}`\\n"
        f"- **卡拉 OK 和聲音量**：`{int(round(backing_volume * 100))}%`\\n"
        f"- **升降 Key**：`{key_desc}` ｜ **檔案格式**：`{output_format}`\\n\\n"
        f"> 💡 **省時小技巧**：同一首歌已快取分離結果！如果你想微調「和聲音量比例」、試試「降 2 個 Key」、或換成 `MP3 / FLAC` 下載，直接改左側設定再按一次，只要 **2～3 秒** 就會重新混出新版本！"
    )

    if progress:
        progress(1.0, desc="完成！")

    return (
        summary,
        pure_out_path,
        karaoke_out_path,
        vocal_out_path,
        backing_out_path,
        pure_out_path,
        karaoke_out_path,
        vocal_out_path,
    )


print("✅ 人聲採譜 ＋ 去除人聲核心引擎載入完成！請繼續執行步驟 3 啟動網頁介面。")
"""
    )

    cell_ui = """# @title 步驟 3：啟動 Gradio 網頁介面（點擊產生的 gradio.live 連結使用）
import inspect
import gradio as gr


def ui_transcribe(
    audio_file,
    engine,
    game_size,
    game_lang,
    game_steps,
    game_seg_thresh,
    game_est_thresh,
    lyrics_text,
    whisper_size,
    filter_outside_lyrics,
    one_note_per_lyric,
    do_separate,
    do_karaoke,
    do_dereverb,
    auto_tune,
    soft_scale_snap,
    fcpe_threshold,
    vibrato_smoothing,
    split_repeated_notes,
    onset_sensitivity,
    energy_gate_db,
    min_note_dur,
    f0_min,
    f0_max,
    manual_bpm,
    quantize_grid,
    time_signature,
    progress=gr.Progress(),
):
    return run_vocal_transcription_pipeline(
        audio_path=audio_file,
        engine=engine,
        game_size=game_size,
        game_lang=game_lang,
        game_steps=game_steps,
        game_seg_thresh=game_seg_thresh,
        game_est_thresh=game_est_thresh,
        lyrics_text=lyrics_text,
        whisper_size=whisper_size,
        filter_outside_lyrics=filter_outside_lyrics,
        one_note_per_lyric=one_note_per_lyric,
        do_separate=do_separate,
        do_karaoke=do_karaoke,
        do_dereverb=do_dereverb,
        auto_tune=auto_tune,
        soft_scale_snap=soft_scale_snap,
        fcpe_threshold=fcpe_threshold,
        vibrato_smoothing=vibrato_smoothing,
        split_repeated_notes=split_repeated_notes,
        onset_sensitivity=onset_sensitivity,
        energy_gate_db=energy_gate_db,
        min_note_dur=min_note_dur,
        f0_min=f0_min,
        f0_max=f0_max,
        manual_bpm=manual_bpm,
        quantize_grid=quantize_grid,
        time_signature=time_signature,
        progress=progress,
    )


def ui_remove_vocals(
    audio_file,
    mode,
    backing_volume,
    key_shift,
    output_format,
    progress=gr.Progress(),
):
    return run_vocal_removal_pipeline(
        audio_path=audio_file,
        mode=mode,
        backing_volume=backing_volume,
        key_shift=key_shift,
        output_format=output_format,
        progress=progress,
    )


# Gradio 5 & 6 compatible theme placement
_launch_params = inspect.signature(gr.Blocks.launch).parameters
_theme_in_launch = "theme" in _launch_params
_blocks_kwargs = {"title": "高精度中文人聲採譜 ＆ 去除人聲工具"}
if not _theme_in_launch:
    _blocks_kwargs["theme"] = gr.themes.Soft()

with gr.Blocks(**_blocks_kwargs) as demo:
    gr.Markdown(
        \"\"\"
        # 🎤 高精度人聲採譜（GAME ＋ FCPE 雙引擎）＆ 🎵 去除人聲工具
        上方切換分頁即可使用 **「人聲主旋律採譜」** 或 **「去除人聲（純伴奏 ＆ 卡拉 OK 製作）」**！
        \"\"\"
    )

    with gr.Tabs():
        # ==================== 分頁 1：人聲主旋律採譜 ====================
        with gr.Tab("🎤 人聲主旋律採譜"):
            with gr.Row():
                with gr.Column(scale=4):
                    audio_in = gr.Audio(label="1. 上傳歌曲或清唱音檔（MP3 / WAV / FLAC / M4A）", type="filepath")

                    gr.Markdown("### 2. 選擇採譜 AI 引擎")
                    engine_in = gr.Radio(
                        choices=[
                            "GAME（中日文端到端 AI 模型，推薦）",
                            "FCPE（傳統高精度音高曲線＋規則切分）",
                        ],
                        value="GAME（中日文端到端 AI 模型，推薦）",
                        label="採譜引擎（GAME 切音與滑音最像人耳聽感，自動安全分段不爆記憶體）",
                    )
                    with gr.Row():
                        game_size_in = gr.Dropdown(
                            ["large", "medium", "small"],
                            value="large",
                            label="GAME 模型大小（large 最準）",
                        )
                        game_lang_in = gr.Dropdown(
                            ["zh", "ja", "en", "auto"],
                            value="zh",
                            label="GAME 語言（zh=中文 / ja=日文）",
                        )

                    gr.Markdown("### 3. 人聲淨化（解決伴奏、和聲與殘響干擾）")
                    do_separate = gr.Checkbox(value=True, label="分離人聲（BS-RoFormer）— 純清唱檔可取消")
                    do_karaoke = gr.Checkbox(value=True, label="去除和聲與背景喊叫，只留主唱（Karaoke 模型｜強烈建議開啟）")
                    do_dereverb = gr.Checkbox(value=True, label="去除殘響／回音（De-Reverb）— 讓收尾音更俐落")

                    gr.Markdown("### 4. 中文歌詞輔助（選填：一字一音、濾掉喊叫雜音、帶歌詞五線譜）")
                    lyrics_in = gr.Textbox(
                        label="貼上中文歌詞（留空代表不使用；支援一般文字或 LRC 歌詞，會自動去除標點與時間標記）",
                        placeholder="例如：\\n一閃一閃亮晶晶\\n滿天都是小星星\\n...",
                        lines=5,
                    )
                    one_note_per_lyric = gr.Checkbox(
                        value=False,
                        label="🎯 一字一音模式（嚴格 1 個中文字只對 1 顆主音，大幅減少碎音｜需貼歌詞，建議搭 medium 模型）",
                    )
                    with gr.Row():
                        whisper_size = gr.Dropdown(
                            ["small", "medium"],
                            value="small",
                            label="歌詞對齊模型（small 快 / medium 中文更準）",
                        )
                        filter_outside_lyrics = gr.Checkbox(
                            value=True,
                            label="自動濾掉非歌詞區的喊叫／間奏雜音",
                        )

                    gr.Markdown("### 5. 音準校正設定")
                    auto_tune = gr.Checkbox(value=True, label="自動校正調音偏移（修正非 A4=440Hz 的歌曲）")
                    soft_scale_snap = gr.Checkbox(
                        value=False,
                        label="溫和調性輔助校正（只微調半音邊界的游移音，保留刻意變化音）",
                    )

                    with gr.Accordion("⚙️ 進階微調（GAME 門檻、FCPE 參數、BPM 與拍號）", open=False):
                        gr.Markdown("**GAME 引擎專用參數**")
                        with gr.Row():
                            game_seg_thresh = gr.Slider(
                                0.05, 0.70, value=0.25, step=0.05,
                                label="GAME 切音門檻（越低切越細，碎音太多調高到 0.35～0.45）",
                            )
                            game_est_thresh = gr.Slider(
                                0.05, 0.70, value=0.25, step=0.05,
                                label="GAME 喊叫／有聲過濾門檻（喊叫雜音多調高到 0.35～0.50）",
                            )
                        game_steps = gr.Slider(
                            1, 16, value=8, step=1,
                            label="GAME D3PM 採樣步數（預設 8 步，越高邊界越精細）",
                        )

                        gr.Markdown("**FCPE 引擎專用參數**")
                        fcpe_threshold = gr.Slider(
                            0.004, 0.08, value=0.01, step=0.002,
                            label="FCPE 喊叫／唸白過濾門檻（預設 0.01；喊叫多可調高到 0.02～0.05）",
                        )
                        vibrato_smoothing = gr.Slider(
                            1.0, 8.0, value=3.5, step=0.5,
                            label="FCPE 抖音平滑強度（越高越不易因抖音跳音）",
                        )
                        split_repeated_notes = gr.Checkbox(value=True, label="FCPE 啟用同音重複切分")
                        onset_sensitivity = gr.Slider(
                            0.1, 0.95, value=0.55, step=0.05,
                            label="FCPE 同音切分靈敏度",
                        )

                        gr.Markdown("**通用音域、能量門檻與節拍設定**")
                        energy_gate_db = gr.Slider(
                            -55, -20, value=-38, step=1,
                            label="靜音／氣音過濾門檻 (dB)（覺得漏抓小聲尾音就往左調，雜訊多就往右調）",
                        )
                        min_note_dur = gr.Slider(
                            0.04, 0.20, value=0.08, step=0.01,
                            label="最短音符長度（秒，過濾滑音碎音）",
                        )
                        with gr.Row():
                            f0_min = gr.Number(value=80, label="人聲最低頻率 (Hz, ~E2)")
                            f0_max = gr.Number(value=1050, label="人聲最高頻率 (Hz, ~C6)")
                        with gr.Row():
                            manual_bpm = gr.Number(value=0, label="手動 BPM（填 0 代表自動偵測）")
                            quantize_grid = gr.Dropdown(["1/16", "1/8", "none"], value="1/16", label="節拍量化格線")
                            time_signature = gr.Dropdown(["4/4", "3/4", "6/8", "2/4"], value="4/4", label="拍號")

                    run_btn = gr.Button("🚀 開始高精度採譜", variant="primary", size="lg")

                with gr.Column(scale=6):
                    summary_out = gr.Markdown("### 等待上傳音檔...")

                    gr.Markdown("### 🎧 試聽檢查（先聽疊加對照最準！）")
                    compare_audio = gr.Audio(label="① 原主唱 ＋ 採譜旋律疊加對照（立刻聽出音準是否貼合）", type="filepath")
                    with gr.Row():
                        melody_audio = gr.Audio(label="② 純採譜旋律試聽（電鋼琴音色）", type="filepath")
                        vocal_audio = gr.Audio(label="③ 淨化後的純主唱（檢查和聲是否除乾淨）", type="filepath")

                    gr.Markdown("### 📥 下載樂譜與 MIDI 檔案")
                    with gr.Row():
                        mid_quant_file = gr.File(label="MIDI（拍點量化版｜推薦匯入 MuseScore）")
                        mid_raw_file = gr.File(label="MIDI（原始唱腔時值版）")
                        xml_file = gr.File(label="MusicXML 五線譜（有填歌詞會直接帶歌詞！）")

                    with gr.Tabs():
                        with gr.Tab("📊 音高曲線 vs 採譜音符對照圖"):
                            plot_out = gr.Image(label="藍線 = 校正後人聲音高曲線｜橘塊 = 採譜輸出音符", type="filepath")
                        with gr.Tab("📝 首調簡譜 / 音名 / 歌詞預覽"):
                            jianpu_out = gr.Textbox(label="逐小節簡譜、音名與歌詞", lines=16, interactive=False)

            run_btn.click(
                fn=ui_transcribe,
                inputs=[
                    audio_in,
                    engine_in,
                    game_size_in,
                    game_lang_in,
                    game_steps,
                    game_seg_thresh,
                    game_est_thresh,
                    lyrics_in,
                    whisper_size,
                    filter_outside_lyrics,
                    one_note_per_lyric,
                    do_separate,
                    do_karaoke,
                    do_dereverb,
                    auto_tune,
                    soft_scale_snap,
                    fcpe_threshold,
                    vibrato_smoothing,
                    split_repeated_notes,
                    onset_sensitivity,
                    energy_gate_db,
                    min_note_dur,
                    f0_min,
                    f0_max,
                    manual_bpm,
                    quantize_grid,
                    time_signature,
                ],
                outputs=[
                    summary_out,
                    compare_audio,
                    melody_audio,
                    vocal_audio,
                    plot_out,
                    jianpu_out,
                    mid_quant_file,
                    mid_raw_file,
                    xml_file,
                ],
            )

        # ==================== 分頁 2：去除人聲（純伴奏 ＆ 卡拉 OK 製作） ====================
        with gr.Tab("🎵 去除人聲（純伴奏 ＆ 卡拉 OK）"):
            with gr.Row():
                with gr.Column(scale=4):
                    rem_audio_in = gr.Audio(label="1. 上傳原始歌曲（MP3 / WAV / FLAC / M4A）", type="filepath")

                    rem_mode = gr.Radio(
                        choices=[
                            "純伴奏 ＋ 卡拉OK 都輸出（推薦）",
                            "只輸出純伴奏（完全去人聲，最快）",
                            "只輸出卡拉OK（去主唱、保留和聲）",
                        ],
                        value="純伴奏 ＋ 卡拉OK 都輸出（推薦）",
                        label="2. 選擇輸出模式",
                    )

                    rem_backing_vol = gr.Slider(
                        0.0, 1.5, value=1.0, step=0.05,
                        label="卡拉 OK 和聲音量比例（1.0 = 原和聲大小；調成 0.6～0.8 自己唱會更突出）",
                    )

                    with gr.Row():
                        rem_key_shift = gr.Slider(
                            -6, 6, value=0, step=1,
                            label="升降 Key（半音，0 = 原調無損）",
                        )
                        rem_format = gr.Dropdown(
                            ["WAV", "MP3", "FLAC"],
                            value="WAV",
                            label="下載音檔格式（MP3 為 320kbps）",
                        )

                    rem_run_btn = gr.Button("🚀 開始去除人聲", variant="primary", size="lg")

                with gr.Column(scale=6):
                    rem_summary_out = gr.Markdown("### 上傳歌曲後按「開始去除人聲」即可製作純伴奏與卡拉 OK 伴奏！")

                    gr.Markdown("### 🎧 線上試聽")
                    rem_pure_audio = gr.Audio(label="🎹 純樂器伴奏（完全去除主唱與和聲）", type="filepath")
                    rem_karaoke_audio = gr.Audio(label="🎤 卡拉 OK 伴奏（去除主唱、保留副歌和聲）", type="filepath")
                    with gr.Row():
                        rem_vocal_audio = gr.Audio(label="🗣️ 分離人聲（純主唱／完整人聲）", type="filepath")
                        rem_backing_audio = gr.Audio(label="🎶 純和聲軌（Backing Vocals）", type="filepath")

                    gr.Markdown("### 📥 一鍵下載音檔")
                    with gr.Row():
                        rem_pure_file = gr.File(label="下載：純伴奏")
                        rem_karaoke_file = gr.File(label="下載：卡拉 OK 伴奏")
                        rem_vocal_file = gr.File(label="下載：分離人聲")

            rem_run_btn.click(
                fn=ui_remove_vocals,
                inputs=[
                    rem_audio_in,
                    rem_mode,
                    rem_backing_vol,
                    rem_key_shift,
                    rem_format,
                ],
                outputs=[
                    rem_summary_out,
                    rem_pure_audio,
                    rem_karaoke_audio,
                    rem_vocal_audio,
                    rem_backing_audio,
                    rem_pure_file,
                    rem_karaoke_file,
                    rem_vocal_file,
                ],
            )

_launch_kwargs = {
    "share": True,
    "debug": False,
    "allowed_paths": ["/tmp", "/content"],
}
if _theme_in_launch:
    _launch_kwargs["theme"] = gr.themes.Soft()

demo.queue().launch(**_launch_kwargs)
"""

    notebook = {
        "nbformat": 4,
        "nbformat_minor": 0,
        "metadata": {
            "colab": {
                "provenance": [],
                "gpuType": "T4",
            },
            "kernelspec": {
                "name": "python3",
                "display_name": "Python 3",
            },
            "language_info": {
                "name": "python",
            },
            "accelerator": "GPU",
        },
        "cells": [
            make_markdown_cell(md_intro),
            make_code_cell(cell_install),
            make_code_cell(cell_core),
            make_code_cell(cell_ui),
        ],
    }

    out_path = base_dir / "Vocal_Melody_Transcriber_Colab.ipynb"
    out_path.write_text(json.dumps(notebook, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Generated notebook: {out_path} ({out_path.stat().st_size:,} bytes)")


if __name__ == "__main__":
    build_notebook()
