# Dịch Truyện convert

## 1. Introduction / Giới thiệu

### English

**Dịch Truyện convert** is a local web application (FastAPI + SQLite + Gemini / local Ollama / OpenAI-compatible AI) that translates Hán Việt *convert*, raw Chinese (`zh`), and English (`en`) novels and text snippets into natural, literary Vietnamese while keeping character names, pronouns, and terminology consistent across chapters.

**Key features:**
- **Two translation modes:**
  - **Dịch File Truyện:** Full book/file translation supporting `.pdf`, `.epub`, `.prc`, `.mobi`, `.doc`, `.docx`, and `.txt` with SQLite progress persistence, partial trial runs (`N` chapters), pause/resume, and export to **PDF** (with clickable TOC bookmarks), **EPUB**, **HTML**, **DOCX**, **PRC**, or **TXT**.
  - **Dịch Văn Bản:** Side-by-side quick text translator (default limit `5,000` words/CJK chars) with live token streaming for local Ollama models, instant cancellation (`Hủy`), `sessionStorage` tab-scoped draft persistence, copy (including footnotes), and `.txt` download.
  - **Thêm bìa sách:** Attach a cover/thumbnail image (`.png`, `.jpg`, `.jpeg`, `.webp`) to `.pdf`, `.epub`, and `.docx` files — stacks the new cover as Page 1 while keeping any existing cover right behind it on Page 2, shifts PDF bookmarks by `+1`, updates EPUB cover metadata, shows side-by-side previews, and downloads `<name>_bia.<ext>`.
- **Model dropdown selector (Backend-configured):** Switch in the UI between **Gemini** (default frontier model), **Gemma 4 E2B**, **Gemma 4 E4B**, and **Hunyuan MT 1.5 1.8B** running locally via Ollama—no API keys or internal URLs exposed in the frontend. **Gemma 4 E2B**, **Gemma 4 E4B**, and **Gemini** can also run as an optional **Pass 2** editor after `HY-MT1.5`.
- **Tab-local UI locking while translating:** While a translation is active in either tab, all configuration fields, file/text inputs, history actions, reset, and export buttons in that tab lock automatically (leaving only **Tạm dừng** / **Hủy** active), while still allowing you to switch to the other tab.
- **Upload & API security hardening:** Enforces streaming upload size limits (`MAX_UPLOAD_MB=100`), magic-byte file signature verification, Zip-slip/Zip-bomb & PalmDOC bomb protection, DTD/entity-free XML parsing (`lxml` with `DOCTYPE`/`ENTITY` blocked), forced Word COM macro disabling (`AutomationSecurity=3`), backend-only model preset enforcement (closing SSRF & hiding internal `base_url`), automatic error redaction for secrets/paths, loopback-only default guard with optional `APP_ACCESS_TOKEN`, control-char & prompt XML delimiter sanitization, and HTTP security headers (`CSP`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: SAMEORIGIN`).
- **Multi-language auto-detection + manual override:** Automatically detects Hán Việt *convert* (`vi_convert`), raw Chinese (`zh`), or English (`en`), with compatibility checks (for example, guarding `vi_convert` when a Chinese/English-only model like Hunyuan MT 1.5 is selected).
- **Character Names & Mandatory Notes + Book Title Translation:** Collapsible **Tên nhân vật & Ghi chú bắt buộc** box on both tabs locks names/pronouns and feeds Hunyuan MT 1.5's native Terminology Intervention (`Source = Target`). Novel titles, authors, and chapter headings are also translated automatically.
- **Live & final elapsed timer (`Thời gian dịch`):** Tracks translation duration live during execution and records final elapsed time in both tabs.
- **Smart 3-tier chapter splitting & resilient checkpointing:** Splits by original TOC (`toc`), chapter regex (`regex`), or newline/sentence-aware length chunks (`chunk`), saving sub-chunk progress plus both raw file SHA-256 and parsed-content fingerprints in `data/jobs.db` so reloading the same book (even if re-packed) always resumes exact translated progress.

---

### Tiếng Việt

**Dịch Truyện convert** là ứng dụng web chạy cục bộ (FastAPI + SQLite + Gemini / Ollama local / OpenAI-compatible AI) hỗ trợ dịch mượt truyện **Convert Hán Việt**, **Tiếng Trung gốc (`zh`)** và **Tiếng Anh (`en`)** sang tiếng Việt tự nhiên, đồng thời khóa nhất quán tên nhân vật, xưng hô và thuật ngữ xuyên suốt bộ truyện.

**Tính năng chính:**
- **Hai chế độ dịch:**
  - **Dịch File Truyện:** Hỗ trợ `.pdf`, `.epub`, `.prc`, `.mobi`, `.doc`, `.docx`, `.txt`; lưu tiến độ từng chương/đoạn vào SQLite, dịch thử `N` mục đầu, tạm dừng/tiếp tục tức thì, và xuất **PDF** (kèm mục lục bấm chuyển trang), **EPUB**, **HTML**, **DOCX**, **PRC**, **TXT**.
  - **Dịch Văn Bản:** Giao diện 2 cột dịch nhanh đoạn văn (giới hạn mặc định `5.000` từ/chữ Hán), hỗ trợ **streaming chữ trực tiếp** với Ollama local, bấm **Hủy** dừng CPU/GPU ngay lập tức, tự lưu nháp trên trình duyệt, sao chép kèm chú giải và tải `.txt`.
  - **Thêm bìa sách:** Chồng ảnh bìa/thumbnail mới (`.png`, `.jpg`, `.jpeg`, `.webp`) lên Trang 1 của file `.pdf`, `.epub`, `.docx` — giữ nguyên bìa cũ ở Trang 2, tự dịch chuyển mục lục PDF `+1`, cập nhật metadata bìa EPUB, xem trước song song và tải về `<tên_gốc>_bia.<ext>`.
- **Chọn mô hình trực tiếp trên giao diện:** Chuyển đổi nhanh giữa **Gemini** (mặc định), **Gemma 4 E2B**, **Gemma 4 E4B** và **Hunyuan MT 1.5 1.8B** (Ollama local); toàn bộ API key và URL nội bộ chỉ nằm ở backend `.env`. **Gemma 4 E2B**, **Gemma 4 E4B** và **Gemini** cũng có thể dùng làm **Pass 2** nhuận sắc & chỉnh xưng hô cho `HY-MT1.5`.
- **Khóa thao tác trong tab khi đang dịch:** Khi đang dịch ở tab nào, toàn bộ ô cấu hình, nhập liệu, danh sách lịch sử, đặt lại và tải file của tab đó tự động khóa (chỉ giữ lại nút **Tạm dừng** hoặc **Hủy**), nhưng vẫn cho phép chuyển sang tab còn lại để xem hoặc tải bản dịch khác.
- **Bảo mật file tải lên & API:** Kiểm tra dung lượng theo luồng (`MAX_UPLOAD_MB=100`), xác thực chữ ký magic-byte theo đúng định dạng file, chặn Zip-slip / Zip-bomb / PalmDOC bomb / XML DTD-ENTITY, ép tắt Macro khi đọc `.doc` qua Word COM, chặn SSRF (chỉ nhận `model_preset` ở backend và ẩn `base_url`), tự che API key/token/đường dẫn hệ thống trong thông báo lỗi, mặc định chỉ cho phép truy cập nội bộ `127.0.0.1` (hoặc yêu cầu `APP_ACCESS_TOKEN` khi mở mạng LAN), làm sạch ký tự điều khiển / thẻ XML giả trong prompt, và gắn HTTP Security Headers.
- **Nhận diện ngôn ngữ tự động + chọn thủ công:** Phân biệt Convert Hán Việt, Tiếng Trung gốc và Tiếng Anh, đồng thời cảnh báo nếu chọn mô hình không hỗ trợ Convert (như Hunyuan MT 1.5).
- **Khóa tên nhân vật & dịch tiêu đề truyện:** Ô **Tên nhân vật & Ghi chú bắt buộc** giúp cố định tên riêng/xưng hô (đặc biệt hỗ trợ cú pháp `Tên gốc = Tên Việt` cho Hunyuan MT 1.5) và tự động dịch tên truyện, tên tác giả, tiêu đề chương.
- **Hiển thị thời gian dịch & phục hồi phiên bền vững:** Đếm thời gian dịch trực tiếp khi đang chạy ở cả 2 tab; nhận diện file trùng mã SHA-256 trong `data/jobs.db` để dịch tiếp đúng chỗ còn thiếu.

---

## 2. How to Run & How to Reset / Hướng dẫn Chạy & Đặt lại

### A. Configure Environment / Cấu hình `.env`

Copy `.env.example` to `.env` and fill in the settings you need (all API keys and AI URLs are read dynamically by the backend from `.env`):

| Variable | Default (`.env.example`) | Description |
| :--- | :--- | :--- |
| `DEFAULT_PROVIDER` | `gemini` | `gemini` or `openai_compatible` for the `default` dropdown option |
| `DEFAULT_MODEL` | `gemini-3.5-flash-lite` | Model name for `default` (`gemini-2.5-flash` fallback if unset) |
| `DEFAULT_BASE_URL` | *(empty)* | Leave empty for Google Gemini; set for custom endpoints (e.g. `http://localhost:11434/v1` or OpenRouter) |
| `GEMINI_API_KEY` | *(empty)* | Google Gemini API key |
| `OPENAI_API_KEY` | *(empty)* | OpenAI / OpenRouter / compatible API key (not needed for local Ollama) |
| `GEMINI_THINKING_LEVEL` | `minimal` | Gemini thinking budget/level: `minimal`, `low`, `medium`, `high`, `xhigh` |
| `OLLAMA_BASE_URL` | `http://localhost:11434/v1` | Ollama endpoint (supports `/v1` or base URL; native `/api/chat` is derived automatically) |
| `LLAMA_SERVER_BASE_URL` | `http://127.0.0.1:8080/v1` | `llama-server` (`llama.cpp`) OpenAI-compatible endpoint for `gemma4_e4b_llamacpp` |
| `GEMMA4_E2B_MODEL` | `gemma4:e2b` | Model tag used by the Gemma 4 E2B Ollama preset |
| `GEMMA4_E4B_MODEL` | `gemma4:e4b` | Model tag used by the Gemma 4 E4B Ollama preset |
| `LLAMA_CPP_GEMMA4_E4B_MODEL` | `gemma-4-E4B-it` | Model identifier sent to `llama-server` for the `gemma4_e4b_llamacpp` preset |
| `HUNYUAN_MODEL` | `demonbyron/HY-MT1.5-1.8B` | Model tag used by the Hunyuan MT 1.5 1.8B preset |
| `OLLAMA_TIMEOUT_SECONDS` | `180` | Hard wall-clock timeout (seconds) per chunk; fails fast without timeout retry storms |
| `OLLAMA_STALL_TIMEOUT_SECONDS` | `60` | Max idle wait (seconds) between streamed tokens |
| `OLLAMA_NUM_CTX` | `2048` | Baseline context window for Ollama (auto-expands as needed and stabilizes up to `4096` per model to reuse KV cache) |
| `OLLAMA_KEEP_ALIVE` | `10m` | Keeps the Ollama model loaded in RAM/VRAM between chunks |
| `OLLAMA_NUM_THREADS` | *(unset)* | Optional CPU thread override (`num_thread`). Leave commented out for auto CPU/GPU behavior |
| `OLLAMA_CHUNK_SCALE` | `1.0` | Chunk-size multiplier (`0.25`–`4.0`) for all local Ollama presets (e.g. `1.5`–`2.0` on GPU) |
| `OLLAMA_TEMPERATURE` | `0.15` | Default sampling temperature for Ollama (`0.0` = maximally deterministic, up to `2.0`) |
| `OLLAMA_TOP_P` | `0.6` | Nucleus sampling `top_p` (`0.05`–`1.0`) |
| `OLLAMA_TOP_K` | `20` | Top-K candidate pool (`1`–`200`) |
| `OLLAMA_REPEAT_PENALTY` | `1.08` | Repetition penalty (`1.0`–`2.0`) |
| `OLLAMA_SEED` | `42` | Fixed RNG seed for reproducible output (set `-1` to disable fixed seed) |
| `TEXT_TRANSLATION_MAX_WORDS` | `5000` | Word/CJK-character limit in the **Dịch Văn Bản** tab |
| `MAX_UPLOAD_MB` | `100` | Maximum allowed file upload size in MB (`1`–`500`) on `/api/inspect` |
| `APP_ACCESS_TOKEN` | *(empty)* | Optional secret token required (`Authorization: Bearer <token>` or `X-API-Token`) for non-loopback remote requests |
| `ALLOW_REMOTE_HOSTS` | `false` | Set `true` only on a trusted private LAN if exposing `--host 0.0.0.0` without `APP_ACCESS_TOKEN` |
| `PORT` | `8000` | Web server port |

---

### B. How to Run / Cách cài đặt & chạy ứng dụng

#### Windows (PowerShell)

```powershell
# 1. Create and activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Create .env from template (if not created yet)
Copy-Item .env.example .env

# 4. Start the web server
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

#### Windows (Command Prompt / CMD)

```cmd
:: 1. Create and activate virtual environment
python -m venv .venv
.venv\Scripts\activate.bat

:: 2. Install dependencies
pip install -r requirements.txt

:: 3. Create .env from template (if not created yet)
copy .env.example .env

:: 4. Start the web server
.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

#### macOS & Linux (bash / zsh)

```bash
# 1. Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Create .env from template (if not created yet)
cp .env.example .env

# 4. Start the web server
uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Once running, open your browser at: **http://127.0.0.1:8000** (or **http://localhost:8000**).

> **Tip:** If you edit Python files such as `app/config.py` or `app/prompt_profiles/`, restart `uvicorn` (or pass `--reload` during development) so the server reloads your changes. Edits to `.env` take effect automatically on new translation requests.

#### Run Automated Tests / Chạy kiểm thử

- **Windows:** `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`
- **macOS / Linux:** `python -m unittest discover -s tests -v`
- Run a single domain module (e.g., security or Ollama tests): `.\.venv\Scripts\python.exe -m unittest tests.test_security -v`

---

### B2. Command-Line Interface (CLI) / Chạy qua dòng lệnh (`dichtruyen`)

You can use both **interactive text translation chat** and **file translation** straight from the terminal, sharing the exact same engine, `.env` presets, and `data/jobs.db` progress database as the Web UI.

#### Setup / Cài đặt lệnh `dichtruyen`

1. **Install dependencies and register the CLI entry point (inside the repo):**

   - **Windows (PowerShell / CMD):**
     ```powershell
     .\.venv\Scripts\pip.exe install -r requirements.txt
     .\.venv\Scripts\pip.exe install --no-deps -e .
     ```
   - **macOS / Linux (bash / zsh):**
     ```bash
     ./.venv/bin/pip install -r requirements.txt
     ./.venv/bin/pip install --no-deps -e .
     ```

   *(Replace `<REPO_PATH>` below with the full path where you cloned this repo, e.g. `C:\path\to\dich-truyen-convert` or `/home/you/dich-truyen-convert`. The CLI resolves `.env` and `data/jobs.db` relative to the repo, so it works from any folder.)*

2. **Make `dichtruyen` callable from anywhere (without activating `.venv` or shadowing global `python`):**

   - **Windows — PowerShell (`$PROFILE`):**
     ```powershell
     if (!(Test-Path $PROFILE)) { New-Item -ItemType File -Path $PROFILE -Force | Out-Null }
     Add-Content $PROFILE "`nfunction dichtruyen { & '<REPO_PATH>\.venv\Scripts\dichtruyen.exe' @args }"
     . $PROFILE
     ```
   - **Windows — CMD & PowerShell (`.cmd` shim in a folder on your User `PATH`, e.g. `%USERPROFILE%\.local\bin`):**
     Create `dichtruyen.cmd` in that folder (and add the folder to your User `PATH` if not already there):
     ```cmd
     @echo off
     "<REPO_PATH>\.venv\Scripts\dichtruyen.exe" %*
     ```
   - **macOS & Linux — bash / zsh (symlink into `~/.local/bin`):**
     ```bash
     mkdir -p ~/.local/bin
     ln -sf "<REPO_PATH>/.venv/bin/dichtruyen" ~/.local/bin/dichtruyen
     ```
     Ensure `~/.local/bin` is on your `PATH` (if `command -v dichtruyen` returns nothing, add `export PATH="$HOME/.local/bin:$PATH"` to `~/.bashrc` or `~/.zshrc`, then run `source ~/.bashrc` / `source ~/.zshrc`).
     *(Alternative: add `alias dichtruyen='<REPO_PATH>/.venv/bin/dichtruyen'` to `~/.bashrc` or `~/.zshrc`.)*

3. **Verify from another directory:**
   ```bash
   cd ~
   dichtruyen presets
   ```
   *(If you ever see `ModuleNotFoundError: No module named 'app'` outside the repo, close any running `dichtruyen` window and rerun `pip install --no-deps -e . --force-reinstall` inside the repo's `.venv`. You can also always run the CLI directly with `.\.venv\Scripts\python.exe -m app.cli ...` on Windows or `./.venv/bin/python -m app.cli ...` on macOS/Linux.)*

#### 1. Interactive Text Translation Chat (`dichtruyen` / `dichtruyen chat`)

Running `dichtruyen` with no subcommand opens a **Startup Settings Menu** (Model, Source Language, Genre, Pass 2 Polish, Footnotes, Configurable Text Limit, Custom Notes; saved automatically to `data/cli_prefs.json`), then drops into a streaming chat prompt with **true multiline paste** (`Enter` submits; `Alt+Enter` / `Ctrl+J` inserts a newline; `/command` autocomplete):

```powershell
dichtruyen                              # Mở menu cấu hình → vào chat dịch
dichtruyen --quick                      # Bỏ qua menu, vào thẳng chat với cấu hình đã lưu
dichtruyen --preset gemma4:e4b --quick  # Chọn nhanh mô hình theo preset ID hoặc tên model
dichtruyen --max-words 0 --quick        # Không giới hạn số từ mỗi lượt
```

In-chat slash commands (call without arguments to open an interactive arrow-key menu):

- `/setmodel [id|model]` — switch model (e.g. `/setmodel gemma4:e4b` or `/setmodel hy_mt_1_5`)
- `/setlang [auto|vi_convert|zh|en]` — switch source language
- `/setgenre [genre]` — switch novel genre
- `/setpolish [none|gemma4_e2b|gemma4_e4b|default]` — configure Pass 2 editor (for `HY-MT1.5`)
- `/setfootnotes [on|off]` — toggle footnotes
- `/setnotes [text | clear | @file]` — set, clear, or load character notes from a UTF-8 file
- `/setlimit [N | unlimited | 0]` — configure max words/CJK chars per turn
- `/settings [edit]` or `/menu` — view or reopen the interactive settings menu
- `/copy` / `/save <path>` — copy or save the last translation
- `/clear`, `/help`, `/exit` (`/quit`)
- Press **`Ctrl+C`** while streaming to cancel the current turn without leaving the chat.

#### 2. File Translation Subcommands (shares `data/jobs.db` with Web UI)

```powershell
# List configured model presets
dichtruyen presets

# Inspect a novel and show existing translated progress (if any)
dichtruyen inspect "path\to\book.epub"

# Translate full book & auto-export to <stem>_vi.<ext> next to the input file
dichtruyen translate "path\to\book.epub" --preset gemma4_e4b --lang zh --genre tien_hiep

# Translate a specific chapter range (for testing or partial runs)
dichtruyen translate "path\to\book.epub" --from-chapter 1 --to-chapter 5 --notes-file notes.txt

# Export to a custom path/format, or skip auto-export
dichtruyen translate "path\to\book.epub" -o out\book_vi.docx --format docx
dichtruyen translate "path\to\book.epub" --no-export

# Manage saved jobs (add --all to include jobs hidden from Web UI history)
dichtruyen jobs --all
dichtruyen export "path\to\book.epub" -f pdf -o out\book.pdf
dichtruyen reset <job_id_or_file> -y
```

- Press **`Ctrl+C`** once during `translate` to pause gracefully and save completed/partial progress to `data/jobs.db` (exit code `130`); press twice to force-exit.
- Add **`--json`** to `presets`, `inspect`, `translate`, `export`, `jobs`, or `reset` for machine-readable JSON output (and **`-q/--quiet`** on `translate` to hide progress lines).

---

### C. How to Reset / Cách đặt lại tiến độ

#### Option 1: Reset a single novel (Web UI — All OSs)

1. Load the novel file again or click **Mở** next to it under **Phiên dịch gần đây**.
2. Click **Đặt lại tiến độ** (in the Progress card) and confirm.
3. All translated chapters, cached glossary entries, and previous errors for that novel are cleared so it starts cleanly from chapter 1 (your custom character notes are preserved).

#### Option 2: Full Factory Reset (Delete all saved jobs, history & temporary uploads)

First stop the running server (`Ctrl + C` in the terminal), then delete the local `data/` directory (the app recreates an empty `data/jobs.db` automatically on the next startup):

- **Windows (PowerShell):**
  ```powershell
  Remove-Item -Recurse -Force data
  ```
- **Windows (CMD):**
  ```cmd
  rmdir /s /q data
  ```
- **macOS & Linux:**
  ```bash
  rm -rf data
  ```

> **Note:** If you only want to reset the SQLite database while keeping the `data/` folder, delete `data/jobs.db`, `data/jobs.db-shm`, and `data/jobs.db-wal`.

---

## 3. Local Ollama Guide: Models, Parameters & Tuning / Hướng dẫn Ollama Local

### A. Pulling Built-in Ollama Models

Before choosing a local Ollama model from the dropdown, pull the model tag in Ollama (make sure Ollama is running at `OLLAMA_BASE_URL`, e.g. `http://localhost:11434`):

```bash
# General purpose (Convert Hán Việt + Chinese + English, or Pass 2 editor for HY-MT1.5)
ollama pull gemma4:e2b
ollama pull gemma4:e4b

# Fast Chinese/English -> Vietnamese NMT model
ollama pull demonbyron/HY-MT1.5-1.8B
```

> **Note on Hunyuan MT 1.5 (`HY-MT1.5`):** This model uses Tencent's strict prompt template and only supports raw Chinese (`zh`) and English (`en`), not Hán Việt *convert*. To lock character names in **Tên nhân vật & Ghi chú bắt buộc**, use `Source = Target` lines (for example `隗辛 = Ngỗi Tân` or `林风 = Lâm Phong`).

---

### B. How to Add or Remove Models in the Dropdown

#### Method 1: Swap or Override a Model in `.env` (No Code Edits)

- **Swap one of the built-in Ollama dropdown slots** by changing its tag in `.env` (and pulling that tag with `ollama pull ...`):
  ```dotenv
  GEMMA4_E2B_MODEL=qwen3:8b
  ```
- **Or point the first (`default`) dropdown item to any Ollama model** by setting:
  ```dotenv
  DEFAULT_PROVIDER=openai_compatible
  DEFAULT_BASE_URL=http://localhost:11434/v1
  DEFAULT_MODEL=qwen3:8b
  ```
  When `DEFAULT_BASE_URL` points to a local Ollama URL, the `default` option automatically inherits your `OLLAMA_*` sampling and runtime settings too.

#### Method 2: Add a New Dedicated Preset to the Dropdown ([`app/config.py`](app/config.py))

To add a brand-new item to the **Mô hình dịch** dropdown alongside the existing ones:

1. Pull the model in Ollama (for example: `ollama pull qwen3:8b`).
2. Open `app/config.py`, find `get_model_presets()`, and append a new dictionary to the returned list:

```python
{
    "id": "qwen3_8b",  # Unique lowercase ID saved in DB / sent by UI
    "label": "Qwen 3 8B — Ollama Local (qwen3:8b)",  # Text shown in dropdown
    "provider": "openai_compatible",
    "model": "qwen3:8b",
    "base_url": ollama_url,
    "prompt_profile": "compact_local_llm",  # See available profiles below
    "is_local_ollama": True,
    "supported_source_langs": ["auto", "vi_convert", "zh", "en"],
    "supports_genre": True,
    "supports_footnotes": False,
    "supports_glossary_extraction": False,
    "max_chunk_chars": _scaled_chars(1500),
    "max_chunk_chars_zh": _scaled_chars(1000),
    "sampling_options": dict(ollama_sampling),
    "hint": "Chạy local qua Ollama — hỗ trợ Convert Hán Việt, Tiếng Trung gốc và Tiếng Anh.",
},
```

3. Restart `uvicorn` and refresh the browser (the frontend reads `/api/defaults` automatically, so no HTML/JS edits are needed).

**Choosing the right `prompt_profile` (defined in [`app/prompt_profiles/`](app/prompt_profiles/__init__.py)):**
- `"compact_local_llm"`: Recommended for most local instruction-tuned LLMs (`gemma3`, `qwen3`, `llama3`, `mistral`). Uses a short, low-token system prompt, outputs plain text without XML/JSON overhead, supports `vi_convert` / `zh` / `en` + genre, and filters `Key = Value` notes per chunk.
- `"hunyuan_mt"`: Specific to Tencent `HY-MT1.5` models (no system prompt, native Terminology Intervention `参考下面的翻译：\n{src} 翻译成 {dst}`).
- `"literary_llm"`: Rich literary profile with optional `<TITLE>`, `<FOOTNOTES>`, and `<GLOSSARY_JSON>` extraction (best for frontier APIs like Gemini or large 14B+ LLMs on GPU).
- Need a custom prompt format for a new model family? Subclass `PromptProfile` in `app/prompt_profiles/` and register it with `register_prompt_profile(MyCustomProfile())`.

#### Method 3: How to Remove Unused Models from the App

1. **Remove from the main `Mô hình dịch` dropdown ([`app/config.py`](app/config.py)):**
   - Open `app/config.py`, find `get_model_presets()`, and delete the dictionary entry for the unused preset (for example `gemma4_e4b`).
   - **Keep `"default"`** (used as the fallback preset in `resolve_model_preset()`), and keep `"hy_mt_1_5"` if you still override custom `hy-mt` / `hunyuan` model names.
2. **If the model is also listed in the Pass 2 (`Nhuận sắc & chỉnh xưng hô`) dropdown:**
   - Remove its ID from `VALID_POLISH_MODES` in [`app/config.py`](app/config.py) (e.g. remove `"gemma3_4b"` or `"gemma4_12b"`).
   - Remove the matching `<option value="...">` lines from `#filePolishSelect` and `#textPolishSelect` in [`static/index.html`](static/index.html).
3. **Restart `uvicorn` and refresh the browser (`Ctrl+F5`)** so both `/api/defaults` and the HTML `<select>` elements reload.
4. *(Optional)* **Reclaim disk space in Ollama** by deleting the pulled weights you no longer use:
   ```bash
   ollama rm gemma3:4b
   ```
   *(If you run the automated test suite after removing a built-in preset, also update the expected preset ID list in [`tests/test_ollama_and_presets.py`](tests/test_ollama_and_presets.py).)*

---

### C. How to Adjust Model Parameters (`.env`)

All local Ollama models share a balanced, deterministic baseline out of the box (`temperature=0.15`, `top_p=0.6`, `top_k=20`, `repeat_penalty=1.08`, `seed=42`) and can be tuned globally in `.env` **without restarting the server**:

#### 1. Determinism vs. Variety
- **Maximum determinism** (nearly identical output when translating the same text twice):
  ```dotenv
  OLLAMA_TEMPERATURE=0.0
  OLLAMA_SEED=42
  OLLAMA_REPEAT_PENALTY=1.08
  ```
- **Balanced default (recommended for multiple models):**
  ```dotenv
  OLLAMA_TEMPERATURE=0.15
  OLLAMA_TOP_P=0.6
  OLLAMA_TOP_K=20
  OLLAMA_REPEAT_PENALTY=1.08
  OLLAMA_SEED=42
  ```
- **More varied / literary phrasing:**
  ```dotenv
  OLLAMA_TEMPERATURE=0.4
  OLLAMA_TOP_P=0.85
  OLLAMA_TOP_K=40
  OLLAMA_SEED=-1
  ```
  *(Note: If a retry is triggered after an invalid/truncated chunk, the backend automatically increments `seed + attempt` so the retry does not repeat the same broken output.)*

#### 2. GPU vs. CPU / WSL Speed Tuning & Zero-Loss Optimizations
- **Built-in speed optimizations (active automatically):**
  - **Sticky `num_ctx` (up to `4096`):** The backend keeps `num_ctx` stable per model once expanded for normal chunks instead of shrinking back to `2048` on chapter titles or short paragraphs, preventing Ollama from discarding and reallocating KV cache between requests.
  - **Thinking disabled by default for thinking models:** `gemma4:e2b`, `gemma4:e4b` (and `qwen3` / `deepseek-r1`) automatically receive `"think": false` (with safe fallback on older endpoints) so output streams directly into `message.content`.
  - **Rule-based chapter number fast-path:** Bare Chinese structural headers with no subtitle (such as `第一章` → `Chương 1`, `第十二回` → `Hồi 12`, `序章` → `Lời mở đầu`, `尾声` → `Vĩ thanh`) are converted instantly in Python without spending an extra Ollama call.
- **If you have a dedicated GPU:** Increase chunk sizes and context for faster throughput and fewer chunk boundaries:
  ```dotenv
  OLLAMA_CHUNK_SCALE=1.5
  OLLAMA_NUM_CTX=4096
  OLLAMA_TIMEOUT_SECONDS=120
  ```
- **If you run Ollama on CPU / inside Ubuntu WSL:**
  - Keep `OLLAMA_CHUNK_SCALE=1.0` (uses smaller CPU-safe chunks: `800` zh chars for `HY-MT1.5-1.8B`, `1000` zh for `gemma4:e2b` / `gemma4:e4b`) and `OLLAMA_NUM_CTX=2048`.
  - On modern hybrid Intel CPUs (P-cores + E-cores), set `OLLAMA_NUM_THREADS` in `.env` to your **physical P-core count** so slow E-cores do not bottleneck generation.
  - If a larger model exceeds `180s` on CPU, either switch to `HY-MT1.5-1.8B` / `gemma4:e2b`, or increase `OLLAMA_TIMEOUT_SECONDS=300`.
- **Recommended Ollama daemon settings (applies to Ollama server itself, NOT `.env`):**
  - Enable Flash Attention, `q8_0` KV cache quantization (avoid `q4_0` so translation accuracy stays intact), and keep 2 models loaded simultaneously when running **2-pass** (`HY-MT1.5` + `Gemma`) to eliminate model reload swaps.
  - On laptops with an **Intel Arc integrated GPU (iGPU)** (e.g., Core Ultra / Arrow Lake / Lunar Lake), also enable **Vulkan + iGPU offload** (`OLLAMA_VULKAN=1` and `OLLAMA_IGPU_ENABLE=1`) so Ollama doesn't silently fall back to `100% CPU`.
  - **Windows (PowerShell — set once, then quit & reopen the Ollama tray app):**
    ```powershell
    [Environment]::SetEnvironmentVariable("OLLAMA_FLASH_ATTENTION", "1", "User")
    [Environment]::SetEnvironmentVariable("OLLAMA_KV_CACHE_TYPE", "q8_0", "User")
    [Environment]::SetEnvironmentVariable("OLLAMA_MAX_LOADED_MODELS", "2", "User")

    # For Intel Arc iGPUs (or other Vulkan-capable GPUs without CUDA/ROCm):
    [Environment]::SetEnvironmentVariable("OLLAMA_VULKAN", "1", "User")
    [Environment]::SetEnvironmentVariable("OLLAMA_IGPU_ENABLE", "1", "User")
    ```
  - **Linux / WSL (`~/.bashrc` or systemd unit, then restart Ollama):**
    ```bash
    export OLLAMA_FLASH_ATTENTION=1
    export OLLAMA_KV_CACHE_TYPE=q8_0
    export OLLAMA_MAX_LOADED_MODELS=2

    # For Intel Arc iGPUs / Vulkan backends:
    export OLLAMA_VULKAN=1
    export OLLAMA_IGPU_ENABLE=1
    ```
  - **Verify GPU offload:** While translating (or right after running a model), run `ollama ps` and check the `PROCESSOR` column — it should show `100% GPU` (or split `GPU/CPU`) instead of `100% CPU`.
  - On Windows machines, running Ollama **natively on Windows** instead of inside WSL2 avoids VM memory/scheduling overhead.
  - Want to run GGUF models directly with **`llama-server` (`llama.cpp` Vulkan/CPU)** instead? See [Section 4](#4-local-llamacpp-llama-server-guide--hướng-dẫn-llamacpp-local).

#### 3. Per-Preset Custom Sampling (Optional, in `app/config.py`)
If one specific preset in `get_model_presets()` needs different sampling options from your global `.env` settings, pass explicit keys in `"sampling_options"` for that preset (for example `{"temperature": 0.0, "repeat_penalty": 1.12}`) instead of `dict(ollama_sampling)`.

---

### D. Security Configuration & Common Errors / Cấu hình bảo mật & xử lý lỗi thường gặp

By default the app binds safely to local loopback (`http://127.0.0.1:8000`) and protects `.env` keys, internal URLs, uploaded files, and local SQLite state. Below are all configuration scenarios and the exact HTTP errors you will see if something is missing or misconfigured:

| Scenario / Situation | What Happens (HTTP Status & Message) | How to Fix / Configure |
| :--- | :--- | :--- |
| **Normal local use (`--host 127.0.0.1`)** | Requests from `127.0.0.1` / `localhost` / `::1` succeed with **HTTP `200`** (no token required). | Leave `APP_ACCESS_TOKEN=` empty and `ALLOW_REMOTE_HOSTS=false` (default). |
| **Started with `--host 0.0.0.0` and opened from another device without `.env` config** | Remote IPs are blocked with **HTTP `403`**: *"Từ chối truy cập từ xa. Ứng dụng mặc định chỉ cho phép kết nối nội bộ (127.0.0.1)..."* | Either bind to `127.0.0.1`, set `APP_ACCESS_TOKEN` (recommended), or set `ALLOW_REMOTE_HOSTS=true` only on a trusted private LAN. |
| **`APP_ACCESS_TOKEN` is set in `.env`, and a remote client calls the server without the header** | Non-loopback requests return **HTTP `401`**: *"Truy cập từ xa yêu cầu mã xác thực hợp lệ..."* | Pass `Authorization: Bearer <APP_ACCESS_TOKEN>` or `X-API-Token: <APP_ACCESS_TOKEN>` from your API client or reverse proxy (Nginx/Caddy). *(Note: A plain browser connecting directly over LAN cannot inject custom headers on `<script>`/`fetch` calls, so either place Nginx/Caddy in front to inject `X-API-Token` after Basic Auth, or use `ALLOW_REMOTE_HOSTS=true` on a trusted private LAN.)* |
| **Selecting Gemini (or Pass 2 Gemini polish) without `GEMINI_API_KEY` in `.env`** | Returns **HTTP `400`**: *"Chưa cấu hình API Key ở máy chủ (.env)..."* | Add `GEMINI_API_KEY=...` (or `OPENAI_API_KEY=...` for non-Ollama compatible endpoints) to `.env`, or switch to a local Ollama preset (`Gemma 4 E2B`/`E4B`, `HY-MT1.5`). |
| **Ollama server is stopped or model not pulled** | Returns **HTTP `502`** (Text tab) or failed job status: *"Không kết nối được tới Ollama..."* / *"Chưa tìm thấy mô hình ... Hãy chạy lệnh: ollama pull ..."* | Run `ollama serve` (or open the Ollama tray app) and pull the missing model. *(Any API keys, tokens, URL credentials, or OS usernames in upstream exceptions are redacted automatically.)* |
| **Unsupported / disguised / oversized / malicious upload** | Returns **HTTP `413`** (over `MAX_UPLOAD_MB`) or **HTTP `400`** (magic-byte mismatch, executable header, Zip-slip, Zip-bomb, PalmDOC decompression bomb, or XML `DOCTYPE`/`ENTITY` rejection). | Upload a valid non-corrupted `.pdf`, `.epub`, `.prc`, `.mobi`, `.doc`, `.docx`, or `.txt` file under `MAX_UPLOAD_MB` (default `100` MB). |

> **Privacy reminder on shared machines:** Text tab drafts are kept only in `sessionStorage` (cleared automatically when closing the browser tab). Uploaded book text and translation progress are stored in local SQLite (`data/jobs.db`): **Phiên dịch gần đây** (`×` or **Xóa tất cả**) is for viewing/navigation only and just hides list entries without affecting translated chapters (`hidden_in_history = 1`). When you reload the same file, exact translated chapters are shown; click **Xóa tiến độ** on the file summary card (or **Đặt lại tiến độ**) to permanently wipe the translated chapters from SQLite and reclaim space (`VACUUM`).

---

## 4. Local `llama.cpp` (`llama-server`) Guide / Hướng dẫn `llama.cpp` Local

`llama-server` serves GGUF models over an OpenAI-compatible API (`/v1/chat/completions`) and supports **Vulkan** acceleration on Intel Arc iGPUs, AMD GPUs, and NVIDIA GPUs with zero SDK installs. This app routes non-Ollama local URLs (such as `http://127.0.0.1:8080/v1`) directly to `/v1/chat/completions` with live streaming, `tok/s` tracking, and instant cancellation.

### A. Install `llama.cpp` (`llama-server`)

- **Windows (PowerShell — Vulkan build via `winget`):**
  ```powershell
  winget install --id ggml.llamacpp --exact
  # Update later:
  winget upgrade ggml.llamacpp
  ```
- **macOS (Homebrew — Metal GPU acceleration):**
  ```bash
  brew install llama.cpp
  ```
- **Linux:**
  Download a prebuilt archive from [ggml-org/llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases) (Vulkan/CUDA/CPU) or build from source with CMake (`-DGGML_VULKAN=ON` for Vulkan).

Open a **new** terminal and verify your installation and GPU device detection:
```powershell
llama-server --version
llama-server --list-devices
```

### B. Download & Run a Model (e.g., Gemma 4 E4B)

`llama-server` can auto-download GGUF files from Hugging Face via `-hf` (or load a local `.gguf` file via `-m`):

- **Option 1 — Auto-download from Hugging Face (`Q4_K_M`, ~5.3–5.5 GB):**
  ```powershell
  llama-server `
    -hf unsloth/gemma-4-E4B-it-GGUF:Q4_K_M `
    --host 127.0.0.1 --port 8080 `
    -ngl 99 `
    -c 4096 `
    -t 8 `
    --flash-attn on `
    --cache-type-k q8_0 --cache-type-v q8_0
  ```
- **Option 2 — Smaller/faster quant (`IQ4_XS`):**
  ```powershell
  llama-server `
    -hf bartowski/google_gemma-4-E4B-it-GGUF:IQ4_XS `
    --host 127.0.0.1 --port 8080 `
    -ngl 99 -c 4096 -t 8 --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0
  ```
- **Option 3 — Load a `.gguf` stored on a custom drive/folder (e.g., `D:\models\`):**
  ```powershell
  llama-server `
    -m D:\models\gemma-4-E4B-it-Q4_K_M.gguf `
    --host 127.0.0.1 --port 8080 `
    -ngl 99 -c 4096 -t 8 --flash-attn on --cache-type-k q8_0 --cache-type-v q8_0
  ```
- **Option 4 — Enable MTP speculative decoding (faster generation, same quality):**
  Recent `llama.cpp` builds support Gemma 4's native Multi-Token Prediction (`--spec-type draft-mtp`) with a matching MTP assistant/draft GGUF (matching what Ollama runs internally, without loading `--mmproj` for text-only translation to save RAM):
  ```powershell
  llama-server `
    -m D:\models\gemma-4-E4B-it-Q4_K_M.gguf `
    -md D:\models\gemma-4-E4B-it-assistant-MTP-Q8_0.gguf `
    --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-backend-sampling `
    --host 127.0.0.1 --port 8080 `
    -ngl 99 -ngld 99 -c 2560 -t 8 --flash-attn auto
  ```
  *(You can also pull the draft model straight from Hugging Face using `-hfd <user>/<assistant-mtp-repo>:<quant>` instead of `-md`. If you already pulled `gemma4:e4b` in Ollama, you can point `-m` and `-md` directly at the main and draft blob files printed in Ollama's `llama-server.exe` command line to avoid downloading twice.)*

*(Flag notes: `-ngl 99` offloads all layers to GPU/iGPU — use `-ngl 0` for CPU-only; `-t 8` avoids dragging throughput down on slow LP-E cores of hybrid Intel CPUs; on bash/zsh replace backticks `` ` `` with `\`. The API runs at `http://127.0.0.1:8080/v1`.)*

### C. Connect & Select in This App

1. **Configure `.env` (optional — these are the built-in defaults):**
   ```dotenv
   LLAMA_SERVER_BASE_URL=http://127.0.0.1:8080/v1
   LLAMA_CPP_GEMMA4_E4B_MODEL=gemma-4-E4B-it
   ```
   *(You can also switch the built-in `gemma4_e4b_llamacpp` slot to any other model you launch on `llama-server` by changing `LLAMA_CPP_GEMMA4_E4B_MODEL` in `.env`.)*
2. **Use in Web UI:** Pick **Gemma 4 E4B — llama.cpp Local (`gemma-4-E4B-it`)** from the **Mô hình dịch** dropdown (Tab 1 & Tab 2) or as **Pass 2** after `HY-MT1.5`.
3. **Use in `dichtruyen` CLI:**
   ```powershell
   dichtruyen --preset gemma4_e4b_llamacpp --quick
   # or inside chat:
   /setmodel gemma4_e4b_llamacpp
   # or file translation:
   dichtruyen translate "path\to\book.epub" --preset gemma4_e4b_llamacpp
   ```

### D. Add a New `llama.cpp` Model Preset (`app/config.py`)

To add another dedicated `llama-server` preset alongside `gemma4_e4b_llamacpp` (for example `qwen3_30b_a3b_llamacpp`):

1. Add the preset dictionary inside `get_model_presets()` in [`app/config.py`](app/config.py):
   ```python
   {
       "id": "qwen3_30b_a3b_llamacpp",  # Unique ID across ALL presets (Ollama + llama.cpp)
       "label": "Qwen 3 30B-A3B — llama.cpp Local (Qwen3-30B-A3B)",
       "backend": "llama_cpp",
       "provider": "openai_compatible",
       "model": "Qwen3-30B-A3B",
       "base_url": llama_server_url,
       "prompt_profile": "compact_local_llm",
       "is_local_ollama": False,
       "supported_source_langs": ["auto", "vi_convert", "zh", "en"],
       "supports_genre": True,
       "supports_footnotes": False,
       "supports_glossary_extraction": False,
       "max_chunk_chars": _scaled_chars(1500),
       "max_chunk_chars_zh": _scaled_chars(1000),
       "sampling_options": llama_cpp_sampling,
       "hint": "Chạy local qua llama-server (MoE 30B / ~3B active, tắt thinking).",
   },
   ```
2. *(Optional)* If you also want this preset available as a **Pass 2** polish model for `HY-MT1.5`:
   - Add its `id` to `VALID_POLISH_MODES` in [`app/config.py`](app/config.py).
   - Add a matching `<option value="...">` to `#filePolishSelect` and `#textPolishSelect` in [`static/index.html`](static/index.html).
   - Add its label to `POLISH_LABELS` in [`app/cli/chat.py`](app/cli/chat.py).
3. Restart `uvicorn` and refresh the browser (`Ctrl+F5`).

> **Duplicate model names:** If two presets (e.g., Ollama and `llama.cpp`) share the exact same model string in `.env`, the Web UI keeps them distinct via their unique `id` and backend label (`Ollama Local` vs `llama.cpp Local`). In the CLI, running `/setmodel <shared-name>` opens a filtered menu to choose the backend, and non-interactive commands like `translate --preset <shared-name>` exit with code `2` listing the exact preset IDs.

> **Troubleshooting `llama-server`:** If you see *"Không kết nối được tới máy chủ AI cục bộ (llama-server / OpenAI-compatible)..."*, verify `llama-server` is running at `LLAMA_SERVER_BASE_URL` (open `http://127.0.0.1:8080` in a browser). If you see a `404`, check that `LLAMA_SERVER_BASE_URL` ends in `/v1` and matches the running server's port.
