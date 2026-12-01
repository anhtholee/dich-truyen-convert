# Dịch Truyện convert

## 1. Introduction / Giới thiệu

### English

**Dịch Truyện convert** is a local web application (FastAPI + SQLite + Gemini / OpenAI-compatible AI) that translates rough Chinese/Hán Việt *convert* novels into natural, literary Vietnamese while keeping character names, pronouns, and terminology consistent across chapters.

**Key features:**
- **Multiple input formats:** Supports `.pdf`, `.epub`, `.prc`, `.mobi`, `.doc`, `.docx`, and `.txt`.
- **Smart 3-tier chapter splitting:** Splits by original Table of Contents (`toc`) first, falls back to chapter-heading regex (`regex`), or splits into manageable text chunks (`chunk`).
- **Flexible AI providers:** Works with **Google Gemini** (`google-genai`) and any **OpenAI-compatible** endpoint (custom `Base URL`, e.g., OpenAI, OpenRouter, Ollama, LM Studio).
- **Consistent glossary & context continuity:** Automatically extracts and persists character/term glossaries and feeds the trailing context of the previous chunk to maintain tone and pronouns. Optional end-of-chapter footnotes explain idioms and cultivation/historical terms.
- **Persistent SQLite storage & checksum resume:** Every completed chapter is saved immediately to `data/jobs.db`. Re-uploading the same file matches its SHA-256 checksum and resumes from the next untranslated chapter (`n + 1`). Includes pause/resume, live elapsed timer, activity log, and per-book progress reset.
- **Multi-format export & PDF preview:** Export translated chapters anytime (including partial runs) to **PDF** (with clickable TOC bookmarks), **EPUB**, **HTML**, **DOCX**, **PRC**, or **TXT**.

---

### Tiếng Việt

**Dịch Truyện convert** là ứng dụng web chạy cục bộ (FastAPI + SQLite + Gemini / OpenAI-compatible AI) giúp chuyển bản truyện convert thô sang tiếng Việt mượt mà, tự nhiên, đồng thời giữ nhất quán tên nhân vật, xưng hô và thuật ngữ xuyên suốt toàn bộ truyện.

**Tính năng chính:**
- **Hỗ trợ nhiều định dạng đầu vào:** `.pdf`, `.epub`, `.prc`, `.mobi`, `.doc`, `.docx`, `.txt`.
- **Tách chương thông minh 3 tầng:** Ưu tiên tách theo mục lục gốc (`toc`), tiếp đến nhận diện tiêu đề chương bằng biểu thức chính quy (`regex`), hoặc chia theo độ dài đoạn (`chunk`).
- **Hỗ trợ nhiều nhà cung cấp AI:** Dùng trực tiếp **Google Gemini** (`google-genai`) hoặc bất kỳ API chuẩn **OpenAI-compatible** nào (có thể tùy chỉnh `Base URL` cho OpenAI, OpenRouter, Ollama, LM Studio...).
- **Nhất quán xưng hô & chú giải:** Tự động cập nhật bảng từ điển nhân vật/thuật ngữ (`glossary`) và truyền ngữ cảnh đoạn liền trước để giữ mạch văn; tùy chọn thêm chú giải thuật ngữ/điển cố cuối mỗi chương.
- **Lưu tiến độ bền vững & dịch tiếp theo checksum:** Từng chương dịch xong được lưu ngay vào SQLite (`data/jobs.db`). Khi chọn lại đúng file cũ (khớp mã SHA-256), ứng dụng tự động khôi phục phiên dịch và chạy tiếp từ chương chưa dịch (`n + 1`), kèm bộ đếm thời gian, nhật ký hoạt động, nút tạm dừng/tiếp tục và đặt lại tiến độ.
- **Xuất nhiều định dạng & xem trước:** Tải bản dịch bất cứ lúc nào (kể cả khi mới dịch thử vài chương đầu) dưới dạng **PDF** (có mục lục gắn link bấm chuyển trang), **EPUB**, **HTML**, **DOCX**, **PRC**, hoặc **TXT**.

---

## 2. How to Run & How to Reset (All OSs) / Hướng dẫn Chạy & Đặt lại

### A. Configure Environment / Cấu hình `.env`

Copy `.env.example` to `.env` and fill in your AI provider, model, and API key (all AI settings are configured on the backend in `.env`):

- `DEFAULT_PROVIDER`: `gemini` (default) or `openai_compatible`
- `DEFAULT_MODEL`: e.g. `gemini-3.5-flash-lite` (or your OpenAI-compatible model name)
- `DEFAULT_BASE_URL`: Leave empty for Google Gemini; set only when using a custom OpenAI-compatible endpoint (e.g. `http://localhost:11434/v1` or `https://openrouter.ai/api/v1`)
- `GEMINI_API_KEY` / `OPENAI_API_KEY`: Your API key
- `PORT`: Server port (default `8000`)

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

#### Run Automated Tests / Chạy kiểm thử

- **Windows:** `.\.venv\Scripts\python.exe -m unittest discover -s tests -v`
- **macOS / Linux:** `python -m unittest discover -s tests -v`

---

### C. How to Reset / Cách đặt lại tiến độ

#### Option 1: Reset a single novel (Web UI — All OSs)

1. Load the novel file again or click **Mở** next to it under **Phiên dịch gần đây**.
2. Click **Đặt lại tiến độ** (in the Progress card) and confirm.
3. All translated chapters, cached glossary entries, and previous errors for that novel are cleared so it starts cleanly from chapter 1.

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
