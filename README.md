# 🎤 Vocal Melody Transcriber & Vocal Remover（高精度中文人聲採譜 ＆ 去除人聲工具）

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/hh81478072/vocal-melody-transcriber/blob/main/Vocal_Melody_Transcriber_Colab.ipynb)

整合兩大音樂實用功能，可在 **Google Colab 免費 T4 GPU** 上直接執行，提供雙分頁 Gradio 網頁操作介面：

## 功能 1：🎤 人聲主旋律採譜（專為中文歌、和聲與喊叫優化）
1. **BS-RoFormer 人聲分離**（`model_bs_roformer_ep_317_sdr_12.9755.ckpt`）：高分離度剝離伴奏干擾。
2. **Mel-Band RoFormer 主唱／和聲分離**（`mel_band_roformer_karaoke_aufr33_viperx_sdr_10.1956.ckpt`）：剝離副歌和聲與背景喊叫，只留**純主唱**。
3. **Mel-Band RoFormer 去殘響**（`dereverb_mel_band_roformer_anvuew_sdr_19.1729.ckpt`）：移除錄音室 Echo / Reverb 尾巴。
4. **TorchFCPE 歌聲音高提取 ＋ 喊叫過濾門檻**：專為歌聲設計，可自動忽略無固定音高的喊叫／唸白。
5. **中文歌詞對齊輔助（選填，`stable-ts` + Whisper）**：
   - 支援一般歌詞輔助模式與 **🎯 一字一音模式**。
   - 強化同音重複字切分、濾掉非歌詞區雜音，並直接將歌詞寫進 **MusicXML 五線譜** 與 **簡譜預覽**。
6. **樂理後處理**（[`transcriber_core.py`](transcriber_core.py)）：自動調音基準校正、Viterbi 抖音平滑、調性偵測、節拍量化與**原主唱＋採譜雙軌疊加試聽**。

## 功能 2：🎵 去除人聲（純伴奏 ＆ 卡拉 OK 製作）
1. **純樂器伴奏（Pure Instrumental）**：使用 BS-RoFormer 完全去除主唱與所有和聲。
2. **卡拉 OK 伴奏（Karaoke）**：以 BS-RoFormer + Mel-Band RoFormer Karaoke 串聯，只去除主唱、**保留副歌和聲**，還可自由調整**和聲音量比例（0%–150%）**。
3. 支援 **升降 Key（±6 半音）** 與 **WAV / MP3 320kbps / FLAC 無損** 格式下載，同時附上純主唱與純和聲分軌。
4. 內建單曲分離快取，調整和聲音量、升降 Key 或切換格式重跑只要 2～3 秒。

## 🚀 快速開始（Google Colab 免費 GPU）

1. 點擊上方 **[Open In Colab](https://colab.research.google.com/github/hh81478072/vocal-melody-transcriber/blob/main/Vocal_Melody_Transcriber_Colab.ipynb)** 按鈕。
2. 切換 GPU：**`Runtime` → `Change runtime type` → 選 `T4 GPU` → `Save`**。
3. 直接按 **`Runtime` → `Run all`**。
4. 點擊步驟 3 輸出的 `https://xxxx.gradio.live` 連結，切換上方分頁即可使用！
5. 用完記得點 **`Runtime` → `Disconnect and delete runtime`** 釋放免費 GPU 配額。
