# 🎤 Vocal Melody Transcriber（高精度人聲主旋律採譜工具）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hh81478072/vocal-melody-transcriber/blob/main/Vocal_Melody_Transcriber_Colab.ipynb)

專為**人聲主旋律採譜**打造的開源工具，可在 **Google Colab 免費 T4 GPU** 上直接執行，提供 Gradio 網頁操作介面。

## 為什麼比一般免費採譜網站更準？

1. **BS-RoFormer 人聲分離**（`model_bs_roformer_ep_317_sdr_12.9755.ckpt`）：高分離度剝離伴奏干擾。
2. **Mel-Band RoFormer 去殘響**（`dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt`）：移除錄音室 Echo / Reverb 尾巴，讓收尾音更俐落。
3. **TorchFCPE 歌聲音高提取**：專為歌聲設計的深度學習 F0 模型，避開多音模型常見的泛音誤判。
4. **針對人聲唱腔的樂理後處理**（[`transcriber_core.py`](transcriber_core.py)）：
   - **自動調音基準校正**：先消除抖音再估算偏移，修正非 A4 = 440 Hz 的錄音。
   - **Viterbi 動態規劃抖音平滑**：避免歌手抖音（Vibrato）造成半音來回亂跳。
   - **同音重複起音切分**：結合頻譜變化與音量谷底偵測，切開同一個音連唱的字。
   - **自動調性偵測 & 節拍量化**：匯出乾淨的 MIDI、MusicXML 五線譜與首調簡譜預覽。
   - **雙軌對照試聽音檔**：將原人聲與採譜旋律疊加播放，立刻聽出音準是否貼合。

## 🚀 快速開始（Google Colab 免費 GPU）

1. 點擊上方 **[Open In Colab](https://colab.research.google.com/github/hh81478072/vocal-melody-transcriber/blob/main/Vocal_Melody_Transcriber_Colab.ipynb)** 按鈕。
2. 切換 GPU：**執行階段 → 變更執行階段類型 → 選 `T4 GPU` → 儲存**。
3. 依序執行 **步驟 1、步驟 2、步驟 3**。
4. 點擊步驟 3 輸出的 `https://xxxx.gradio.live` 連結，上傳音檔即可開始採譜！
5. 用完後點右上角 **「中斷連線並刪除執行階段」** 釋放免費 GPU 配額。

## 專案檔案說明

- `Vocal_Melody_Transcriber_Colab.ipynb`：自包含 Google Colab Notebook（含完整 Gradio 網頁介面）。
- `transcriber_core.py`：核心樂理後處理、MIDI / MusicXML 匯出、試聽音檔合成與繪圖模組。
- `test_core.py`：模擬歌聲（含抖音、+18 cents 偏音、滑音、八度雜訊與同音重複）的驗證測試。
- `build_notebook.py`：從 `transcriber_core.py` 重新產生 Notebook 的腳本。
