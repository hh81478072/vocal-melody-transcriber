"""Generates the self-contained Google Colab notebook Vocal_Melody_Transcriber_Colab.ipynb."""

import json
from pathlib import Path


def to_source_lines(text: str):
    lines = text.splitlines(keepends=True)
    return lines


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

    md_intro = """# 🎤 高精度人聲主旋律採譜工具（Google Colab 免費 GPU 版）

這個工具專為**人聲主旋律採譜**設計，透過四階段管線大幅改善一般免費採譜網站「音不準、抖音亂跳、殘響拖音、同音黏在一起」的問題：

1. **BS-RoFormer 人聲分離**：目前開源最強級別的人聲分離模型，乾淨剝離伴奏干擾。
2. **Mel-Band RoFormer 去殘響（選用）**：消除錄音室 Echo / Reverb 尾巴，讓起音與收尾更銳利。
3. **FCPE 專精歌聲高精音高提取**：專為歌聲設計的深度學習 F0 模型，不會像多音模型一樣誤判泛音。
4. **樂理後處理引擎**：自動調音基準校正（非 A4=440Hz 也能校準）、Viterbi 抖音平滑、同音重複字起音切分、調性偵測、節拍量化。

### 🚀 使用前必做步驟
1. 點選上方選單：**執行階段 → 變更執行階段類型 → 硬體加速器選 `T4 GPU` → 儲存**。
2. 依序執行下方 **3 個程式碼區塊**（第一次安裝與下載模型約需 2～3 分鐘）。
3. 執行第 3 格後，點擊產生的 **`https://xxxx.gradio.live`** 連結即可使用網頁介面！
4. **省額度提醒**：採譜完成、下載完檔案後，記得點右上角 **「中斷連線並刪除執行階段」** 釋放免費 GPU 配額。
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
    print("⚠️ 目前為 CPU 模式（仍可執行，但速度會慢很多）。建議到「執行階段 → 變更執行階段類型」切換為 T4 GPU。")
    sep_pkg = "audio-separator[cpu]"

packages = [
    sep_pkg,
    "torchfcpe",
    "librosa",
    "soundfile",
    "pretty_midi",
    "music21",
    "gradio",
    "matplotlib",
    "scipy",
]

print("📦 正在安裝套件，請稍候...")
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *packages])
print("✅ 所有套件安裝完成！請繼續執行步驟 2。")
"""

    cell_core = (
        "# @title 步驟 2：載入高精度人聲採譜核心引擎\n"
        + core_code
        + """

# ==============================================================================
# Colab AI 模型整合層：BS-RoFormer 人聲分離 / 去殘響 + TorchFCPE 歌聲音高提取
# ==============================================================================
import gc
import os
import shutil
import tempfile
import traceback
from pathlib import Path
import torch

MODEL_DIR = "/content/vocal_models"
os.makedirs(MODEL_DIR, exist_ok=True)

VOCAL_SEP_MODEL = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
DEREVERB_MODEL = "dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt"

_FCPE_MODEL = None
_FCPE_DEVICE = None
_SEPARATION_CACHE = {}  # (sha256, do_separate, do_dereverb) -> (bpm, clean_vocal_wav_path)


def _file_sha256(path: str) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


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
    do_dereverb: bool = True,
    progress_cb=None,
) -> str:
    \"\"\"Run BS-RoFormer vocal separation and optional Mel-Band RoFormer dereverb.\"\"\"
    if not do_separate and not do_dereverb:
        return input_audio_path

    from audio_separator.separator import Separator

    current_path = input_audio_path

    if do_separate:
        if progress_cb:
            progress_cb(0.15, desc="正在用 BS-RoFormer 分離純人聲（首次會自動下載模型）...")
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
        vocal_path = _pick_stem(out_files, ["(Vocals)", "vocals"])
        if not vocal_path:
            raise RuntimeError("人聲分離未能產生輸出檔，請確認輸入音檔格式正確。")
        current_path = vocal_path
        del sep
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if do_dereverb:
        if progress_cb:
            progress_cb(0.45, desc="正在去除人聲殘響與回音（De-Reverb）...")
        dr_dir = os.path.join(work_dir, "step2_dereverb")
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
            print(f"⚠️ 去殘響模型執行略過（改用原始分離人聲）：{e}")

    return current_path


def extract_f0_fcpe(
    vocal_audio_16k: np.ndarray,
    sr: int = 16000,
    hop_size: int = 160,
    f0_min: float = 80.0,
    f0_max: float = 1050.0,
    threshold: float = 0.006,
) -> np.ndarray:
    \"\"\"Extract high-precision singing voice F0 using TorchFCPE (chunked for long audio).\"\"\"
    global _FCPE_MODEL, _FCPE_DEVICE
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if _FCPE_MODEL is None or _FCPE_DEVICE != device:
        from torchfcpe import spawn_bundled_infer_model
        _FCPE_MODEL = spawn_bundled_infer_model(device=device)
        _FCPE_DEVICE = device

    # Process in 120-second chunks to prevent GPU OOM on long songs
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
                threshold=threshold,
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


def run_vocal_transcription_pipeline(
    audio_path: str,
    do_separate: bool = True,
    do_dereverb: bool = True,
    auto_tune: bool = True,
    soft_scale_snap: bool = False,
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
    cache_key = (_file_sha256(audio_path), bool(do_separate), bool(do_dereverb))

    # 0 & 1. Reuse cached separation + BPM when tweaking post-processing parameters on the same song!
    if cache_key in _SEPARATION_CACHE and os.path.exists(_SEPARATION_CACHE[cache_key][1]):
        auto_bpm, clean_vocal_path = _SEPARATION_CACHE[cache_key]
        if progress:
            progress(0.55, desc="命中人聲分離快取，直接進入音高提取（秒速重跑）...")
    else:
        if progress:
            progress(0.05, desc="讀取音檔與分析曲速（BPM）...")
        mix_audio, mix_sr = librosa.load(audio_path, sr=22050, mono=True)
        auto_bpm = estimate_bpm(mix_audio, mix_sr)

        clean_vocal_path = separate_clean_vocals(
            audio_path,
            work_dir=work_dir,
            do_separate=do_separate,
            do_dereverb=do_dereverb,
            progress_cb=progress,
        )
        # Persist cached vocal copy outside transient output folder
        cache_dir = "/content/vocal_cache"
        os.makedirs(cache_dir, exist_ok=True)
        cached_vocal = os.path.join(cache_dir, f"{cache_key[0][:12]}_{int(do_separate)}_{int(do_dereverb)}.wav")
        shutil.copy2(clean_vocal_path, cached_vocal)
        clean_vocal_path = cached_vocal
        _SEPARATION_CACHE[cache_key] = (auto_bpm, clean_vocal_path)

    bpm = float(manual_bpm) if (manual_bpm and manual_bpm > 20) else auto_bpm

    # 2. Load separated vocal at 16kHz for TorchFCPE
    if progress:
        progress(0.68, desc="正在用 FCPE 提取高精度人聲音高曲線...")
    vocal_16k, sr16 = librosa.load(clean_vocal_path, sr=16000, mono=True)
    f0_hz = extract_f0_fcpe(vocal_16k, sr=sr16, hop_size=160, f0_min=f0_min, f0_max=f0_max)

    # 3. Musical post-processing: tuning calibration, Viterbi vibrato smoothing, onset splitting
    if progress:
        progress(0.80, desc="正在進行調音校正、抖音平滑與同音切分...")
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
    )

    notes_raw, meta = f0_to_notes(f0_hz, vocal_16k, sr16, cfg)
    notes_quant = quantize_notes(notes_raw, bpm=bpm, grid=quantize_grid)

    # 4. Export MIDI, MusicXML, Comparison Audio, Visual Plot & Jianpu preview
    if progress:
        progress(0.90, desc="正在產生 MIDI、MusicXML 五線譜與對照試聽音檔...")
    out_dir = os.path.join(work_dir, "outputs")
    os.makedirs(out_dir, exist_ok=True)

    mid_quant_path = os.path.join(out_dir, f"{base_name}_melody_quantized.mid")
    mid_raw_path = os.path.join(out_dir, f"{base_name}_melody_expressive.mid")
    xml_path = os.path.join(out_dir, f"{base_name}_melody_sheet.musicxml")
    melody_wav_path = os.path.join(out_dir, f"{base_name}_melody_synth.wav")
    compare_wav_path = os.path.join(out_dir, f"{base_name}_compare_vocal_melody.wav")
    plot_png_path = os.path.join(out_dir, f"{base_name}_pitch_check.png")
    vocal_out_wav = os.path.join(out_dir, f"{base_name}_vocals_clean.wav")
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
    # Render comparison audio using expressive timing so ear-checking aligns perfectly with singing!
    render_comparison_audio(vocal_16k, sr16, notes_raw, melody_wav_path, compare_wav_path)
    plot_pitch_and_notes(meta["cleaned_midi_curve"], notes_raw, cfg.hop_sec, plot_png_path)

    beats_per_bar = int(time_signature.split("/")[0]) if "/" in time_signature else 4
    jianpu_text = format_jianpu_and_notes(
        notes_quant, bpm=bpm, key_tonic=meta["key_tonic"], key_mode=meta["key_mode"], beats_per_bar=beats_per_bar
    )

    summary = (
        f"### ✅ 採譜完成摘要\\n"
        f"- **偵測調性**：`{meta['key_name']}`（信心度 {meta['key_confidence']:.2f}）\\n"
        f"- **偵測曲速**：`{bpm:.1f} BPM`（拍號 `{time_signature}`）\\n"
        f"- **調音偏移校正**：`{meta['tuning_offset_cents']:+.1f} cents`（估算 A4 ≈ `{meta['estimated_a4_hz']} Hz`）\\n"
        f"- **共擷取音符**：`{len(notes_raw)}` 個（量化後 `{len(notes_quant)}` 個）\\n\\n"
        f"> 💡 **驗收小技巧**：先聽下方 **「原人聲＋採譜旋律疊加對照」**，如果覺得某處微飄或切太碎，微調左側參數再按一次（同一首歌已快取分離結果，重跑只需 2～3 秒）！"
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

print("✅ 採譜核心引擎載入完成！請繼續執行步驟 3 啟動網頁介面。")
"""
    )

    cell_ui = """# @title 步驟 3：啟動 Gradio 網頁採譜介面（點擊產生的 gradio.live 連結使用）
import inspect
import gradio as gr


def ui_transcribe(
    audio_file,
    do_separate,
    do_dereverb,
    auto_tune,
    soft_scale_snap,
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
        do_separate=do_separate,
        do_dereverb=do_dereverb,
        auto_tune=auto_tune,
        soft_scale_snap=soft_scale_snap,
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


# Gradio 5 & 6 compatible theme placement
_launch_params = inspect.signature(gr.Blocks.launch).parameters
_theme_in_launch = "theme" in _launch_params
_blocks_kwargs = {"title": "高精度人聲主旋律採譜工具"}
if not _theme_in_launch:
    _blocks_kwargs["theme"] = gr.themes.Soft()

with gr.Blocks(**_blocks_kwargs) as demo:
    gr.Markdown(
        \"\"\"
        # 🎤 高精度人聲主旋律採譜工具
        **BS-RoFormer 人聲分離 ＋ De-Reverb 去殘響 ＋ FCPE 歌聲音高提取 ＋ Viterbi 抖音平滑**
        上傳任何歌曲（MP3 / WAV / FLAC / M4A），自動輸出 **MIDI、MusicXML 五線譜、簡譜預覽**，並提供 **原人聲＋採譜疊加試聽** 方便立刻檢查音準！
        \"\"\"
    )

    with gr.Row():
        with gr.Column(scale=4):
            audio_in = gr.Audio(label="1. 上傳歌曲或清唱音檔", type="filepath")

            gr.Markdown("### 2. 常用設定")
            do_separate = gr.Checkbox(value=True, label="先分離人聲（BS-RoFormer）— 若上傳純清唱可取消勾選")
            do_dereverb = gr.Checkbox(value=True, label="去除人聲殘響/回音（De-Reverb）— 讓收尾音更乾淨")
            auto_tune = gr.Checkbox(value=True, label="自動校正調音偏移（修正非 A4=440Hz 的歌曲）")
            soft_scale_snap = gr.Checkbox(
                value=False,
                label="溫和調性輔助校正（只微調半音邊界的游移音，保留刻意變化音）",
            )

            with gr.Accordion("⚙️ 進階音準與切分微調（預設已針對流行歌優化）", open=False):
                vibrato_smoothing = gr.Slider(
                    1.0, 8.0, value=3.5, step=0.5,
                    label="抖音平滑強度（越高越不易因抖音跳音；快速轉音多的歌可調低至 2.0~2.5）",
                )
                split_repeated_notes = gr.Checkbox(value=True, label="啟用同音重複切分（切開同一個音連唱多字）")
                onset_sensitivity = gr.Slider(
                    0.1, 0.95, value=0.55, step=0.05,
                    label="同音切分靈敏度（越高切得越細；覺得碎音太多就調低）",
                )
                energy_gate_db = gr.Slider(
                    -55, -20, value=-38, step=1,
                    label="靜音/氣音過濾門檻 (dB)（覺得漏抓小聲尾音就往左調，雜訊多就往右調）",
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
            compare_audio = gr.Audio(label="① 原人聲 ＋ 採譜旋律疊加對照（立刻聽出音準是否貼合）", type="filepath")
            with gr.Row():
                melody_audio = gr.Audio(label="② 純採譜旋律試聽（電鋼琴音色）", type="filepath")
                vocal_audio = gr.Audio(label="③ 分離後的乾淨人聲", type="filepath")

            gr.Markdown("### 📥 下載樂譜與 MIDI 檔案")
            with gr.Row():
                mid_quant_file = gr.File(label="MIDI（拍點量化版｜推薦匯入 MuseScore）")
                mid_raw_file = gr.File(label="MIDI（原始唱腔時值版）")
                xml_file = gr.File(label="MusicXML 五線譜（可用免費 MuseScore 開啟/印 PDF）")

            with gr.Tabs():
                with gr.Tab("📊 音高曲線 vs 採譜音符對照圖"):
                    plot_out = gr.Image(label="藍線 = 校正後人聲音高曲線｜橘塊 = 採譜輸出音符", type="filepath")
                with gr.Tab("📝 首調簡譜 / 音名文字預覽"):
                    jianpu_out = gr.Textbox(label="逐小節簡譜與音名", lines=16, interactive=False)

    run_btn.click(
        fn=ui_transcribe,
        inputs=[
            audio_in,
            do_separate,
            do_dereverb,
            auto_tune,
            soft_scale_snap,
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
