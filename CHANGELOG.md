# 變更紀錄

格式依循 [Keep a Changelog](https://keepachangelog.com/zh-TW/1.1.0/)。

## [Unreleased]

### Changed

- CosyVoice 的協定改為只在新模組 `cosyvoice_protocol.py` 定義：回覆前綴 `DUBBING_RESPONSE `、取樣率 24000、`tts-request.json`、`speech-<id>.wav`、`cosyvoice.log`、`cosyvoice-timing.jsonl`，以及 `reply`、`parse_reply`、`timed_phase` 等函式。`dubbing.py` 與 `cosyvoice_worker.py` 都從它取用，不再各存一份。模組只用標準函式庫，不 import torch。執行行為與輸出檔案都沒有改變（#2 第一部分，尚未完成 #2）。
- 自動縮句（`shorten`）的計時改寫到 `render-*/dubbing-timing.jsonl`，`cosyvoice-timing.jsonl` 只由 CosyVoice worker 寫入（#2 決定 3，尚未完成 #2）。新增常數 `dubbing.TIMING_NAME`。
- 即時字幕的瀏覽器與 Python 端共用一份訊息定義 `live/protocol.json`，內容為取樣率、片段長度上限、語言代碼、停止訊息，以及 loading、ready、error、result 的範例訊息（#3）。`live_bar.py` 與 `live/audio.mjs` 由它讀取數值，`live/app.js` 的停止訊息也取自這裡。訊息順序、欄位與數值都沒有改變。瀏覽器以 JSON module 載入，需要 Chrome 123 以上。
- 新增常數 `live_bar.PROTOCOL` 與 `live_bar.MIN_PCM_BYTES`，前端另匯出 `PROTOCOL`。
- 影片配音與即時字幕改由 `dubbing.load_whisper()` 載入 faster-whisper，裝置選擇、模型目錄 `models/whisper` 與 `local_files_only` 只在這一處設定（#4）。運算精度由呼叫端指定：影片配音在 GPU 用 `float16`，即時字幕在 GPU 用 `int8_float16`，CPU 一律 `int8`。行為與先前相同。
- 新增常數 `dubbing.WHISPER_DIR`，取代程式中重複的 `ROOT / "models/whisper"`。

### Tests

- 新增 `tests/test_cosyvoice_protocol.py`：以假的 torch 與假模型執行真正的 `cosyvoice_worker.py --serve`，檢查輸出檔名、取樣率、計時筆數、失敗回報，以及前綴只有一處定義。既有測試只改了對協定常數與 `reply` 的參照。
- 兩邊的測試都改用 `protocol.json` 的範例訊息產生假資料，並檢查伺服器實際送出的訊息欄位、`/static/protocol.json` 的 `application/json` 回應，以及 `decode_audio` 的最小長度邊界。
- 新增 `load_whisper` 的裝置與精度測試、影片配音在 GPU 上的測試，以及即時字幕在無 GPU 時使用 CPU `int8` 的測試。
