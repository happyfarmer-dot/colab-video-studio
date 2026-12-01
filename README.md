# Colab Video Studio v2（行動優先 PWA）

專為手機單手操作設計的個人 AI 影片生成工作室，完整發揮 **Google Colab GPU（T4 / L4 / A100）** 實力，免付費 API、免註冊第三方隧道。

## v2 核心升級亮點
- **一鍵免複製連線**：Colab 精簡為單一表單儲存格，按一次播放鍵即出現紫色大按鈕 **「📱 點此一鍵開啟手機 App」**，點擊自動完成連線。
- **行動優先 PWA 體驗**：底部四分頁單手導覽（創作 / 佇列 / 作品 / 狀態），可加入手機主畫面全螢幕使用。
- **中文直出＋快捷運鏡標籤**：直接打中文即可由後端免費自動翻譯＋強化為電影級英文 Prompt，搭配空拍、慢動作、電影光影、日系動漫等一鍵標籤。
- **雙檔位模型＋GPU 自動偵測**：
  - **⚡ 快速出片**：`Lightricks/LTX-Video`（T2V / I2V，幾十秒出片，原生支援 `9:16`、`16:9`、`1:1`）
  - **🎬 極致畫質**：`THUDM/CogVideoX-5b` & `CogVideoX-5b-I2V`（電影級細節，自動依 T4 / L4 / A100 選擇 4-bit 或 BF16 滿血）
- **多任務排隊與斷線重連**：可連續送出多支影片排隊運算；切回 LINE 或鎖屏後回來自動同步進度。
- **作品頁＋原生分享＋可選 Drive 備份**：完成影片直接預覽、下載 H.264 手機相容 MP4 或一鍵分享至 LINE / IG；Colab 可勾選同步備份至 Google Drive。
- **手機遠端一鍵省額度關機**：「狀態」頁即時顯示 GPU / VRAM / 運行時間，用完一鍵呼叫 Colab 釋放執行階段，不浪費 Colab Pro 運算單元。

## 快速連結
- **手機 App 網頁（GitHub Pages）**：https://happyfarmer-dot.github.io/colab-video-studio/
- **一鍵開啟 Google Colab 後端**：https://colab.research.google.com/github/happyfarmer-dot/colab-video-studio/blob/main/colab_backend.ipynb
- **GitHub 儲存庫**：https://github.com/happyfarmer-dot/colab-video-studio
