# Colab Video Studio

一個極簡風格的個人 AI 影片生成平台，完全利用 **Google Colab 免費版 T4 GPU (15GB VRAM)** 與 **Cloudflare Tunnel** 免費額度運行，不需付費 API、不佔用 Google Drive 空間。

## 功能特色
- **雙模式生成**：支援 **文字生影片 (T2V)** 與 **圖片生影片 (I2V)**。
- **T4 15GB VRAM 極致畫質最佳化**：自動以 4-bit NF4 量化 + Sequential CPU Offload + VAE Tiling 載入 `CogVideoX-5b` / `CogVideoX-5b-I2V`，切換模式自動釋放 VRAM。
- **極簡前端介面**：只需選擇模式、輸入提示詞（I2V 上傳圖片）即可一鍵生成，所有推論參數於後端自動最佳化。
- **即時進度與自動下載**：顯示真實推論步數進度條，完成後即時預覽並**自動下載 MP4** 至本地電腦。

---

## 快速開始

### 步驟 1：啟動 Google Colab 後端
1. 前往 [Google Colab](https://colab.research.google.com/)，點選「檔案 -> 上傳筆記本」，上傳 `colab_backend.ipynb`。
2. 點選上方選單「執行階段 -> 變更執行階段類型」，選擇 **T4 GPU**。
3. 依序執行 4 個儲存格（步驟 2 可選填存取密碼）。
4. 複製第 4 個儲存格印出的 `https://xxxx.trycloudflare.com` 網址。

### 步驟 2：開啟前端網頁
- **方式 A（部署到免費 GitHub Pages）**：將本資料夾的 `index.html`、`styles.css`、`app.js` 推送至 GitHub Repository，並在 Repository Settings -> Pages 啟用 `main` 分支即可獲得專屬永久網址。
- **方式 B（本機直接開啟）**：直接用瀏覽器雙擊開啟 `index.html` 即可使用。

### 步驟 3：連線並生成
1. 在網頁右上角點擊「未連線 Colab」，貼上步驟 1 複製的 Cloudflare Tunnel 網址（若有設密碼一併輸入），按下「測試並連線」。
2. 連線成功後，輸入英文提示詞（I2V 模式請拖曳上傳圖片），點擊「開始生成影片」即可！
