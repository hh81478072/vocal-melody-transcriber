# 🎤 Vocal Melody Transcriber（高精度中文人聲主旋律採譜工具）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hh81478072/vocal-melody-transcriber/blob/main/Vocal_Melody_Transcriber_Colab.ipynb)

專為**中文歌人聲主旋律採譜**打造的開源工具，可在 **Google Colab 免費 T4 GPU** 上直接執行，提供 Gradio 網頁操作介面。

## 為什麼比一般免費採譜網站更準？

1. **BS-RoFormer 人聲分離**（`model_bs_roformer_ep_317_sdr_12.9755.ckpt`）：高分離度剝離伴奏干擾。
2. **Mel-Band RoFormer 主唱／和聲分離**（`mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt`）：把副歌和聲與背景喊叫剝離，只保留**純主唱**。
3. **Mel-Band RoFormer 去殘響**（`dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt`）：移除錄音室 Echo / Reverb 尾巴，讓起收音更俐落。
4. **TorchFCPE 歌聲音高提取 ＋ 喊叫過濾門檻**：專為歌聲設計的深度學習 F0 模型，可透過有聲信心度門檻自動忽略無固定音高的喊叫／唸白。
5. **中文歌詞對齊輔助（選填，`stable-ts` + Whisper）**：
   - 貼上繁／簡體中文歌詞（或 LRC 歌詞），自動對齊每字時間軸。
   - 強化**同音重複字切分**、**自動濾掉非歌詞區的喊叫／間奏雜音**，並把歌詞**直接寫入 MusicXML 五線譜與簡譜預覽**！
6. **針對人聲唱腔的樂理後處理**（[`transcriber_core.py`](transcriber_core.py)）：
   - 自動調音基準校正（修正非 A4 = 440 Hz）、Viterbi 抖音平滑、調性偵測、節拍量化與**原主唱＋採譜雙軌疊加試聽**。

## 🚀 快速開始（Google Colab 免費 GPU）

1. 點擊上方 **[Open In Colab](https://colab.research.google.com/github/hh81478072/vocal-melody-transcriber/blob/main/Vocal_Melody_Transcriber_Colab.ipynb)** 按鈕。
2. 切換 GPU：**執行階段 → 變更執行階段類型 → 選 `T4 GPU` → 儲存**。
3. 依序執行 **步驟 1、步驟 2、步驟 3**。
4. 點擊步驟 3 輸出的 `https://xxxx.gradio.live` 連結，上傳音檔（可選填中文歌詞）即可開始採譜！
5. 用完後點右上角 **「中斷連線並刪除執行階段」** 釋放免費 GPU 配額。

## 專案檔案說明

- `Vocal_Melody_Transcriber_Colab.ipynb`：自包含 Google Colab Notebook（含完整 Gradio 網頁介面）。
- `transcriber_core.py`：核心樂理後處理、中文歌詞切分與對應、MIDI / 帶歌詞 MusicXML 匯出、試聽音檔合成與繪圖模組。
- `test_core.py`：模擬歌聲（含抖音、+18 cents 偏音、滑音、八度雜訊、未列於歌詞的喊叫與中文歌詞對應）的驗證測試。
- `build_notebook.py`：從 `transcriber_core.py` 重新產生 Notebook 的腳本。
