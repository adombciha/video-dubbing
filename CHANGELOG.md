# 變更紀錄

格式依循 [Keep a Changelog](https://keepachangelog.com/zh-TW/1.1.0/)。

## [Unreleased]

### Changed

- 影片配音與即時字幕改由 `dubbing.load_whisper()` 載入 faster-whisper，裝置選擇、模型目錄 `models/whisper` 與 `local_files_only` 只在這一處設定（#4）。運算精度由呼叫端指定：影片配音在 GPU 用 `float16`，即時字幕在 GPU 用 `int8_float16`，CPU 一律 `int8`。行為與先前相同。
- 新增常數 `dubbing.WHISPER_DIR`，取代程式中重複的 `ROOT / "models/whisper"`。

### Tests

- 新增 `load_whisper` 的裝置與精度測試、影片配音在 GPU 上的測試，以及即時字幕在無 GPU 時使用 CPU `int8` 的測試。
