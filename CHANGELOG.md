# 變更紀錄

格式依循 [Keep a Changelog](https://keepachangelog.com/zh-TW/1.1.0/)。

## [Unreleased]

### Changed

- Ollama 錯誤的判斷只在 `dubbing.classify_ollama_error()` 一處：回傳 `"think_unsupported"`（HTTP 400 且訊息含 `think`）、`"repeat_limit"`（HTTP 500 且訊息含 `token repeat limit reached`）或 `None`。影片配音與即時字幕都改用它，不再各寫一份判斷（#1 第一部分，尚未完成 #1）。
- 原文與譯文的 4000 字上限改為常數 `dubbing.MAX_TEXT_CHARS`，翻譯的 JSON schema、譯文長度檢查、`apply_edits` 與即時字幕都從這裡取值，錯誤訊息文字不變。新增常數 `dubbing.REPEAT_RETRY_OPTIONS`（`temperature` 0.2、`repeat_penalty` 1.1），即時字幕原本就用這組數值。
- 影片配音的翻譯遇到 `token repeat limit reached` 時，會用每批僅有的一次額外呼叫，以 `REPEAT_RETRY_OPTIONS` 重試。這是本次唯一的行為變更。若該批已用額外呼叫退回非 thinking 模式，重複錯誤就直接停止。

- CosyVoice 的協定改為只在新模組 `cosyvoice_protocol.py` 定義：回覆前綴 `DUBBING_RESPONSE `、取樣率 24000、`tts-request.json`、`speech-<id>.wav`、`cosyvoice.log`、`cosyvoice-timing.jsonl`，以及 `reply`、`parse_reply`、`timed_phase` 等函式。`dubbing.py` 與 `cosyvoice_worker.py` 都從它取用，不再各存一份。模組只用標準函式庫，不 import torch。執行行為與輸出檔案都沒有改變（#2 第一部分，尚未完成 #2）。
- 自動縮句（`shorten`）的計時改寫到 `render-*/dubbing-timing.jsonl`，`cosyvoice-timing.jsonl` 只由 CosyVoice worker 寫入（#2 決定 3，尚未完成 #2）。新增常數 `dubbing.TIMING_NAME`。
- 即時字幕的瀏覽器與 Python 端共用一份訊息定義 `live/protocol.json`，內容為取樣率、片段長度上限、語言代碼、停止訊息，以及 loading、ready、error、result 的範例訊息（#3）。`live_bar.py` 與 `live/audio.mjs` 由它讀取數值，`live/app.js` 的停止訊息也取自這裡。訊息順序、欄位與數值都沒有改變。瀏覽器以 JSON module 載入，需要 Chrome 123 以上。
- 新增常數 `live_bar.PROTOCOL` 與 `live_bar.MIN_PCM_BYTES`，前端另匯出 `PROTOCOL`。
- 影片配音與即時字幕改由 `dubbing.load_whisper()` 載入 faster-whisper，裝置選擇、模型目錄 `models/whisper` 與 `local_files_only` 只在這一處設定（#4）。運算精度由呼叫端指定：影片配音在 GPU 用 `float16`，即時字幕在 GPU 用 `int8_float16`，CPU 一律 `int8`。行為與先前相同。
- 新增常數 `dubbing.WHISPER_DIR`，取代程式中重複的 `ROOT / "models/whisper"`。
- 回答是否被截斷（`done_reason` 為 `length`）只在 `dubbing.answer_truncated()` 一處判斷，即時字幕改用它，行為不變。影片配音現在把截斷的回答視為無效：即使 JSON 能解析也不套用，改用該批唯一的一次額外呼叫重試，重試仍被截斷就丟出 `DubbingError`（訊息含 `answer truncated`），不套用任何譯文（#1 決定 4，尚未完成 #1）。
- 新增詞彙表 `GLOSSARY.md`，定義 Segment、Chunk、File mode、Live mode。即時字幕的翻譯失敗例外 `live_bar.SegmentTranslationError` 改名為 `live_bar.ChunkTranslationError`，行為不變（#1 決定 6，尚未完成 #1）。
- 影片配音與即時字幕的翻譯請求改由 `dubbing.translation_payload()` 一處組出，兩種模式只在 `keep_alive`、`num_ctx`、`num_predict` 三個參數上不同。`Settings` 新增欄位 `ollama_opener`，預設為 `None`，此時 `ollama_request` 照舊使用 `urllib.request.urlopen`；這個欄位不參與 `Settings` 的比較與 `repr`。請求內容與重試行為都沒有改變（#1 決定 1 與 5，尚未完成 #1）。
- 影片配音與即時字幕的翻譯請求、重試與截斷判斷改由 `dubbing.request_translation()` 處理，每次呼叫的內容用 `dubbing.TranslationAttempt` 描述。影片配音的回答檢查移到 `dubbing.parse_segment_translations()`。請求內容、呼叫次數、timeout 與錯誤訊息都沒有改變（#1 決定 1，尚未完成 #1）。
- `ROOT`、`Settings`、`DubbingError` 從 `dubbing.py` 搬到新檔 `dubbing_common.py`；`ollama_request`、`classify_ollama_error`、`answer_truncated`、`translation_payload` 搬到新檔 `translation.py`。行為沒有改變。`request_translation` 與其餘翻譯程式仍在 `dubbing.py`（#1 決定 1，尚未完成 #1）。
- `TranslationAttempt`、`request_translation`、`parse_segment_translations`、`translate_segments` 與常數 `MAX_TEXT_CHARS`、`REPEAT_RETRY_OPTIONS`、`TARGET_LANGUAGES` 從 `dubbing.py` 搬到 `translation.py`，`Segment` 搬到 `dubbing_common.py`。行為沒有改變（#1 決定 1，#1 到此完成）。
- 共用模組 `cosyvoice_protocol.py`、`dubbing_common.py`、`translation.py` 補齊型別標註，行為沒有改變（#6 第 2 步的標註部分，尚未完成 #6：mypy 檢查與 strict 名單還沒加入）。
- `cosyvoice_worker.py` 補齊型別標註，行為沒有改變（#6 第 3 步的第一個檔案，尚未完成 #6：`dubbing.py`、`live_bar.py` 的標註、mypy 檢查與 strict 名單還沒加入）。
- `live_bar.py` 補齊型別標註，行為沒有改變（#6 第 3 步的第二個檔案，尚未完成 #6：`dubbing.py` 的標註、mypy 檢查與 strict 名單還沒加入）。
- `dubbing.py` 補齊型別標註，行為沒有改變（#6 第 3 步的最後一個檔案，第 3 步到此完成；尚未完成 #6：mypy 檢查與 strict 名單還沒加入）。

### Removed

- 移除 `cosyvoice_worker.py` 的一次性模式，也就是位置參數 `request`。現在傳入它會得到參數錯誤。`--serve` 與 `--check` 沒有改變（#2 決定 2，#2 到此完成）。

### Fixed

- 影片的聲音比畫面晚開始時，擷取音訊會保留開頭的時間差，辨識時間、字幕與配音不再整段提早。音軌中間的空檔也會補上靜音。
- 辨識成功但翻譯失敗時，頁面不再清空，辨識出的原文與已完成批次的譯文會留在表格中。排除問題後按「依修正原文重新翻譯」即可，不必重新上傳與辨識（#27）。
- 磁碟已滿或檔案無法讀寫時，頁面會顯示原因（不含檔案路徑），「辨識與翻譯」的狀態不再停在「請稍候」。磁碟已滿時會提示手動刪除舊工作（#28）。
- `DUBBING_OUTPUT_DIR` 指到專案與系統暫存目錄以外時，配音完成後可以正常預覽與下載；先前頁面只顯示沒有原因的錯誤。只開放該次的三個成品檔，資料夾內的其他檔案仍不能從網頁讀取。
- Ollama 回答傳到一半斷線、`OLLAMA_URL` 指到不是 HTTP 的服務，或 `OLLAMA_URL` 格式錯誤時，影片配音頁面、環境檢查與即時字幕現在會顯示原因，已辨識出的原文留在表格中。Ollama 回 HTTP 錯誤但錯誤內容讀不完時，訊息仍帶有狀態碼。
- 配音完成後按「依修正原文重新翻譯」，頁面會清除上一次的配音預覽與下載檔，避免下載到與表格譯文不符的影片與字幕。重新翻譯失敗時不清除，舊成品仍保留在工作資料夾。
- 影片配音以 `--ssl-certfile`、`--ssl-keyfile` 啟用 HTTPS 時，自簽憑證不再讓程式在啟動時因憑證驗證失敗而結束。只略過 Gradio 啟動時對本機位址的自我檢查，瀏覽器仍會照常驗證憑證。
- 影片配音用 Ctrl+C 停止後，網頁暫存的上傳影片、配音成品與字幕副本會刪除；先前這些副本一直留在 `/tmp/gradio`。現在每次執行使用自己的 `video-dubbing-*` 資料夾（位於系統暫存目錄或 `GRADIO_TEMP_DIR` 之下）。舊版本留下的副本不會自動刪除。
- CosyVoice 工作程序在啟動時失敗，或在兩輪配音之間中止時，不再被 `BrokenPipeError` 覆蓋成「無法傳送 CosyVoice 工作」。`CosyVoiceSession.synthesize()` 現在先等 `ready` 再送出第一份請求；寫入 `stdin` 失敗且工作程序已結束時，會等讀取執行緒補齊回應並回報真實錯誤或 `cosyvoice.log` 結尾。

### Tests

- 新增網頁暫存資料夾的測試：程式停止或啟動失敗時資料夾會刪除、`GRADIO_TEMP_DIR` 還原，自訂目錄裡的其他檔案保留，兩個同時執行的程式不會刪到對方的檔案。
- 新增工作資料夾位於專案外的測試：成品可以交給 Gradio 下載，同資料夾的其他檔案仍被擋下，原有的 `allowed_paths` 保留，配音失敗時清單不變。
- 新增翻譯失敗的測試：原文與已完成批次的譯文保留在工作與 `job.json`；重新翻譯不會再跑辨識；譯文未填完時不能配音；探測、ffmpeg 與辨識失敗不會被當成翻譯失敗（#27）。
- 新增 `answer_truncated` 的判斷測試、影片配音遇到截斷回答時重試一次的測試（含 JSON 可解析的情況）、連續兩次截斷時丟出 `DubbingError` 且不套用譯文的測試，以及即時字幕拒絕截斷結構化回答的測試。
- 新增 `classify_ollama_error` 的判斷測試，以及影片配音翻譯遇到重複輸出錯誤時的測試：重試一次並帶入 `repeat_penalty`、第一次的 options 不被改動、連續兩次失敗時丟出 `DubbingError` 且不套用任何譯文。即時字幕沿用原有測試。
- 新增 `tests/test_cosyvoice_protocol.py`：以假的 torch 與假模型執行真正的 `cosyvoice_worker.py --serve`，檢查輸出檔名、取樣率、計時筆數、失敗回報，以及前綴只有一處定義。既有測試只改了對協定常數與 `reply` 的參照。
- 兩邊的測試都改用 `protocol.json` 的範例訊息產生假資料，並檢查伺服器實際送出的訊息欄位、`/static/protocol.json` 的 `application/json` 回應，以及 `decode_audio` 的最小長度邊界。
- 新增 `load_whisper` 的裝置與精度測試、影片配音在 GPU 上的測試，以及即時字幕在無 GPU 時使用 CPU `int8` 的測試。
- 新增 `tests/fake_ollama.py` 的 `FakeOllama`，以 `Settings(ollama_opener=...)` 注入，不必再 patch 模組全域變數。影片配音與即時字幕各用它測三種情況：400 的 think 錯誤會關掉 `think` 重試、500 的重複輸出錯誤會重試、`done_reason` 為 `length` 的回答視為截斷。另有 `translation_payload` 兩種模式差異的測試，以及預設使用 `urllib.request.urlopen` 的測試。既有測試沒有修改。
- 即時字幕的測試改用 `FakeOllama`，不再 patch `live_bar.ollama_request`。`FakeOllama` 新增可選參數 `ps_models`，用來設定 `/api/ps` 的回應。測試名稱與斷言都沒有改變（#1 決定 5，尚未完成 #1：`tests/test_dubbing.py` 留待下一次）。
- 影片配音的翻譯測試（`tests/test_dubbing.py`）也改用 `FakeOllama`，不再 patch `dubbing.ollama_request`，並加上防止誤連真正 Ollama 的 autouse fixture。測試名稱與斷言都沒有改變（#1 決定 5 完成，尚未完成 #1：剩決定 1）。
- 新增 `tests/test_translation.py`，用 `FakeOllama` 測 `request_translation` 的重試次數、think 退回、截斷與無效回答、`parse_segment_translations` 的檢查，以及即時字幕的錯誤類型與 `no_thinking` 是否記住。既有測試沒有修改。
- 新增兩個子程序測試：`import translation` 不會載入 `dubbing`，以及 `dubbing.py` 仍可當腳本執行。另新增 `tests/test_dubbing_common.py`，測 `Settings.from_env` 的預設路徑、共用設定檔與環境變數，並確認 `dubbing_common` 不 import `dubbing`、`translation`、`live_bar`。既有測試只改了 import、引用與 patch 目標。
- 新增測試確認搬移的翻譯程式不再留在 `dubbing`，另測介面的重新翻譯（成功與 Ollama 失敗）、不支援的語系，以及日文分批翻譯在後面批次失敗時保留前面的譯文。既有測試只改了 import 與引用。
- 位置參數模式的測試換成「傳入位置參數會被拒絕」的測試，分段合併與沒有音訊這兩項檢查改走 `--serve`，`tests/test_dubbing.py` 的假 session 不再依賴 worker 的命令列格式。另新增測試：不指定模式會報錯，`--check` 不載入模型權重、失敗時不輸出協定訊息，與 `--serve` 並用時只做檢查。
- 新增 `tests/test_annotations.py`，檢查這三個共用模組的函式都有完整標註、名稱可解析，且沒有缺型別參數的 `dict`、`list`、`tuple`、`Callable`。
- `tests/test_annotations.py` 也檢查 `cosyvoice_worker.py`：標註完整、沒有缺型別參數的泛型、import 時不求值；另確認解析標註不需要 torch、torchaudio、cosyvoice，且原始碼能以 Python 3.10 語法解析。
- `tests/test_annotations.py` 也檢查 `live_bar.py`，並新增測試檢查類別方法與巢狀函式的標註，以及 `LiveEngine`、`decode_audio`、`parse_config` 的型別。另外檢查 `create_app`、`run_engine` 等其餘函式的型別，並確認 `/` 路由沒有因此產生 response model。
- `tests/test_live_bar.py` 新增兩項測試：第一則訊息是二進位資料時回報語言錯誤；沒有開啟過的 `LiveEngine` 關閉時不會連 Ollama。
- `tests/test_annotations.py` 也檢查 `dubbing.py`，並新增測試檢查介面與即時字幕會用到的函式、`CosyVoiceSession` 及其他函式的型別，另用幾個實際回傳值核對標註。
- 新增音訊擷取的時間對齊測試：一項不需 ffmpeg，檢查擷取指令帶有 `aresample=async=1:first_pts=0`；其餘用真的 ffmpeg，檢查音軌晚開始、提早結束、中間有空檔，以及整個檔案起始時間有偏移時，擷取出的長度與聲音位置。
- 新增磁碟已滿與檔案讀寫失敗的測試：三個處理函式顯示的訊息不含路徑，重新翻譯與配音失敗後工作仍在，空出空間後可再重新翻譯（#28）。
- 新增 Ollama 回覆中斷、非 HTTP 回覆與 `OLLAMA_URL` 格式錯誤的測試，涵蓋 `ollama_request`、影片配音、環境檢查與即時字幕。
- 新增重新翻譯的介面測試：成功後清除配音預覽與三個下載欄位、磁碟上的舊成品不變、再次配音後重新顯示結果；翻譯失敗時保留舊結果；`job.json` 因磁碟已滿存不進去時回報錯誤。
- 新增 HTTPS 啟動測試：`launch()` 收到憑證、私鑰與 `ssl_verify=False`，且 `share=False`；憑證與私鑰只給一個時，在啟動前就被拒絕；另用真正的 Gradio `launch()`（伺服器與自我檢查請求是假的），確認未受信任的憑證不會讓啟動失敗。
- `tests/test_cosyvoice_protocol.py` 新增真實 `cosyvoice_worker.py` 斷管與錯誤回報測試：啟動錯誤發生在工作程序退出後仍能回報、無協定錯誤直接退出時顯示 `cosyvoice.log` 結尾、兩輪配音之間被中止時顯示退出與 log，以及工作程序仍存活但 `stdin` 寫入失敗時仍回報「無法傳送 CosyVoice 工作」。
- `tests/test_cosyvoice_session.py` 新增 `CosyVoiceSession` 單元邊界測試：啟動錯誤與兩輪配音之間的協定錯誤優先於送出失敗回報、寫入失敗後延遲退出、孫程序佔住 stdout 不長時間卡住、佇列已有 `done` 時不誤判成功，以及關閉 `stdin` 引發 `ValueError` 轉為 `DubbingError`。
