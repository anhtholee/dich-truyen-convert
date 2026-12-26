(() => {
  const els = {
    appContainer: document.getElementById("appContainer"),
    tabBtnFile: document.getElementById("tabBtnFile"),
    tabBtnText: document.getElementById("tabBtnText"),
    tabBtnCover: document.getElementById("tabBtnCover"),
    fileTabPanel: document.getElementById("fileTabPanel"),
    textTabPanel: document.getElementById("textTabPanel"),
    coverTabPanel: document.getElementById("coverTabPanel"),
    fileInput: document.getElementById("fileInput"),
    inspectStatus: document.getElementById("inspectStatus"),
    fileSummary: document.getElementById("fileSummary"),
    bookTitle: document.getElementById("bookTitle"),
    fileNameMeta: document.getElementById("fileNameMeta"),
    fileStats: document.getElementById("fileStats"),
    splitInfo: document.getElementById("splitInfo"),
    clearProgressBtn: document.getElementById("clearProgressBtn"),
    modelPresetSelect: document.getElementById("modelPresetSelect"),
    fileModelHint: document.getElementById("fileModelHint"),
    fileCompatWarning: document.getElementById("fileCompatWarning"),
    sourceLangSelect: document.getElementById("sourceLangSelect"),
    fileGenreField: document.getElementById("fileGenreField"),
    genreSelect: document.getElementById("genreSelect"),
    filePolishField: document.getElementById("filePolishField"),
    filePolishSelect: document.getElementById("filePolishSelect"),
    rangeModeSelect: document.getElementById("rangeModeSelect"),
    unitCountField: document.getElementById("unitCountField"),
    unitCountLabel: document.getElementById("unitCountLabel"),
    unitCountInput: document.getElementById("unitCountInput"),
    customRangeField: document.getElementById("customRangeField"),
    customRangeLabel: document.getElementById("customRangeLabel"),
    customRangeInput: document.getElementById("customRangeInput"),
    skipChaptersInput: document.getElementById("skipChaptersInput"),
    customRangeSummary: document.getElementById("customRangeSummary"),
    fileFootnotesLabel: document.getElementById("fileFootnotesLabel"),
    footnotesCheckbox: document.getElementById("footnotesCheckbox"),
    fileNotesDetails: document.getElementById("fileNotesDetails"),
    fileCustomNotesInput: document.getElementById("fileCustomNotesInput"),
    fileNotesFormatWarning: document.getElementById("fileNotesFormatWarning"),
    startBtn: document.getElementById("startBtn"),
    progressCard: document.getElementById("progressCard"),
    statusBadge: document.getElementById("statusBadge"),
    progressFill: document.getElementById("progressFill"),
    progressPercent: document.getElementById("progressPercent"),
    statusMessage: document.getElementById("statusMessage"),
    unitCounter: document.getElementById("unitCounter"),
    elapsedTime: document.getElementById("elapsedTime"),
    lastUpdated: document.getElementById("lastUpdated"),
    gapNotice: document.getElementById("gapNotice"),
    errorBox: document.getElementById("errorBox"),
    activityLog: document.getElementById("activityLog"),
    pauseBtn: document.getElementById("pauseBtn"),
    resumeBtn: document.getElementById("resumeBtn"),
    translateAllBtn: document.getElementById("translateAllBtn"),
    resetBtn: document.getElementById("resetBtn"),
    outputCard: document.getElementById("outputCard"),
    previewHint: document.getElementById("previewHint"),
    refreshPreviewBtn: document.getElementById("refreshPreviewBtn"),
    pdfPreviewWrap: document.getElementById("pdfPreviewWrap"),
    pdfPreviewFrame: document.getElementById("pdfPreviewFrame"),
    historyCard: document.getElementById("historyCard"),
    historyList: document.getElementById("historyList"),
    clearHistoryBtn: document.getElementById("clearHistoryBtn"),
    textModelPresetSelect: document.getElementById("textModelPresetSelect"),
    textModelHint: document.getElementById("textModelHint"),
    textCompatWarning: document.getElementById("textCompatWarning"),
    textSourceLangSelect: document.getElementById("textSourceLangSelect"),
    textGenreField: document.getElementById("textGenreField"),
    textGenreSelect: document.getElementById("textGenreSelect"),
    textPolishField: document.getElementById("textPolishField"),
    textPolishSelect: document.getElementById("textPolishSelect"),
    textFootnotesLabel: document.getElementById("textFootnotesLabel"),
    textFootnotesCheckbox: document.getElementById("textFootnotesCheckbox"),
    textNotesDetails: document.getElementById("textNotesDetails"),
    textCustomNotesInput: document.getElementById("textCustomNotesInput"),
    textNotesFormatWarning: document.getElementById("textNotesFormatWarning"),
    textClearBtn: document.getElementById("textClearBtn"),
    textSourceInput: document.getElementById("textSourceInput"),
    textErrorBox: document.getElementById("textErrorBox"),
    textLiveCounter: document.getElementById("textLiveCounter"),
    textCancelBtn: document.getElementById("textCancelBtn"),
    textTranslateBtn: document.getElementById("textTranslateBtn"),
    textCopyBtn: document.getElementById("textCopyBtn"),
    textDownloadBtn: document.getElementById("textDownloadBtn"),
    textOutputMeta: document.getElementById("textOutputMeta"),
    textElapsedTime: document.getElementById("textElapsedTime"),
    textOutputContent: document.getElementById("textOutputContent"),
    textFootnotesWrap: document.getElementById("textFootnotesWrap"),
    textFootnotesContent: document.getElementById("textFootnotesContent"),
    coverBookInput: document.getElementById("coverBookInput"),
    coverImageInput: document.getElementById("coverImageInput"),
    coverPdfFitField: document.getElementById("coverPdfFitField"),
    coverPdfFitSelect: document.getElementById("coverPdfFitSelect"),
    coverErrorBox: document.getElementById("coverErrorBox"),
    coverStatusBox: document.getElementById("coverStatusBox"),
    coverNewMeta: document.getElementById("coverNewMeta"),
    coverNewFrame: document.getElementById("coverNewFrame"),
    coverExistingTitle: document.getElementById("coverExistingTitle"),
    coverExistingMeta: document.getElementById("coverExistingMeta"),
    coverExistingFrame: document.getElementById("coverExistingFrame"),
    coverStackBadge: document.getElementById("coverStackBadge"),
    applyCoverBtn: document.getElementById("applyCoverBtn"),
    coverClearBtn: document.getElementById("coverClearBtn"),
  };

  let defaults = {
    models: [],
    source_languages: [],
    genres: [],
    text_max_words: 5000,
  };
  const AUTO_PREVIEW_MAX_CHAPTERS = 20;
  const TAB_STORAGE_KEY = "dich_truyen_active_tab";
  const TEXT_STATE_STORAGE_KEY = "dich_truyen_text_state";
  const CJK_CHAR_RE = /[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]/g;
  const CJK_TEST_RE = /[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]/;
  const VI_DIACRITIC_RE = /[ăâđêôơưĂÂĐÊÔƠƯàáạảãầấậẩẫằắặẳẵèéẹẻẽềếệểễìíịỉĩòóọỏõồốộổỗờớợởỡùúụủũừứựửữỳýỵỷỹÀÁẠẢÃẦẤẬẨẪẰẮẶẲẴÈÉẸẺẼỀẾỆỂỄÌÍỊỈĨÒÓỌỎÕỒỐỘỔỖỜỚỢỞỠÙÚỤỦŨỪỨỰỬỮỲÝỴỶỸ]/g;
  const LATIN_ASCII_RE = /[A-Za-z]/g;
  const HUNYUAN_PAIR_LINE_RE = /^\s*[-*•]?\s*[^=＝:：]{1,40}\s*(?:=|＝|->|→|=>|:|：)\s*.+$/;
  const DEFAULT_NOTES_PLACEHOLDER =
    "Ví dụ:\n林风 = Lâm Phong (nam chính, xưng Ta - Ngươi)\nArthur = Arthur\nHoặc ghi quy tắc riêng (VD: Giữ nguyên tên riêng phương Tây, gọi sư phụ là Sư tôn)...";
  const HUNYUAN_NOTES_PLACEHOLDER =
    'Hunyuan MT 1.5 BẮT BUỘC định dạng "Từ gốc = Tên Việt" (mỗi dòng 1 cặp):\n隗辛 = Ngỗi Tân\n林风 = Lâm Phong\n(Không hỗ trợ câu hướng dẫn tự do như "nhân vật chính là...")';
  let textTranslateAbortController = null;
  let textElapsedTimer = null;
  let textTranslationState = {
    translatedText: "",
    footnotesText: "",
    detectedSourceLang: "",
    chunksUsed: 0,
    elapsedSeconds: null,
    tokensPerSec: null,
  };
  let activeJobId = null;
  let activeTotalUnits = 0;
  let activeHasChapters = true;
  let activeCompletedUnits = new Set();
  let activeJobRunning = false;
  let activeJobTokensPerSec = null;
  let pollTimer = null;
  let lastPreviewCompleted = 0;
  let manualPreviewLoaded = false;
  let elapsedTimer = null;
  let logJobId = null;
  let lastLoggedKey = "";
  let activityEntries = [];
  let consecutivePollFailures = 0;

  const SOURCE_LANG_LABELS = {
    auto: "Tự động nhận diện",
    vi_convert: "Truyện convert Hán Việt",
    zh: "Tiếng Trung gốc (Raw)",
    en: "Tiếng Anh (English)",
  };

  const SPLIT_MODE_LABELS = {
    toc: "Tách theo Mục lục gốc",
    regex: "Tách theo tiêu đề chương (Regex)",
    chunk: "Chia theo độ dài đoạn",
  };

  const STATUS_LABELS = {
    queued: "Sẵn sàng",
    running: "Đang dịch",
    paused: "Tạm dừng",
    completed: "Hoàn thành",
    failed: "Lỗi",
  };

  function formatCount(value) {
    return Number(value || 0).toLocaleString("vi-VN");
  }

  function renderFileSummary({
    title,
    author = "",
    filename = "",
    sourceLang = "vi_convert",
    splitMode,
    totalUnits,
    completedUnits = 0,
    hasChapters = true,
    wordCount = 0,
    approxTokenCount = 0,
    isInspect = false,
  }) {
    els.bookTitle.textContent = title + (author ? ` — ${author}` : "");
    els.fileNameMeta.textContent = filename ? `(${filename})` : "";
    const langLabel = SOURCE_LANG_LABELS[sourceLang] || sourceLang || "Truyện convert Hán Việt";
    els.fileStats.textContent = `Ngôn ngữ: ${langLabel} • Số từ: ${formatCount(wordCount)} từ • Ước tính: ~${formatCount(approxTokenCount)} token`;
    const unitLabel = hasChapters ? "chương" : "đoạn (chunk)";
    const doneCount = Math.max(0, Number(completedUnits || 0));
    const doneSuffix = doneCount > 0 ? ` • Đã dịch ${formatCount(doneCount)}/${formatCount(totalUnits)} ${unitLabel}` : "";
    els.splitInfo.textContent = isInspect
      ? `${SPLIT_MODE_LABELS[splitMode] || splitMode} • Phát hiện ${formatCount(totalUnits)} ${unitLabel}${doneSuffix}`
      : `${SPLIT_MODE_LABELS[splitMode] || splitMode} • ${formatCount(totalUnits)} ${unitLabel}${doneSuffix}`;
    if (els.clearProgressBtn) {
      els.clearProgressBtn.classList.toggle("hidden", doneCount <= 0);
    }
    els.fileSummary.classList.remove("hidden");
  }

  function formatUnitRangesClient(units) {
    const ordered = Array.from(new Set((units || []).map((n) => Number(n)).filter((n) => Number.isInteger(n) && n >= 1))).sort((a, b) => a - b);
    if (!ordered.length) return "";
    const ranges = [];
    let start = ordered[0];
    let prev = ordered[0];
    for (let i = 1; i < ordered.length; i += 1) {
      const num = ordered[i];
      if (num === prev + 1) {
        prev = num;
      } else {
        ranges.push(start === prev ? String(start) : `${start}-${prev}`);
        start = prev = num;
      }
    }
    ranges.push(start === prev ? String(start) : `${start}-${prev}`);
    return ranges.join(", ");
  }

  function parseChapterSelectionClient(spec, totalUnits) {
    const clean = (spec || "").trim();
    if (!clean) {
      return { ok: false, error: "Nhập số chương/mục cần dịch (VD: 1-3, 5, 6, 7 hoặc 4).", units: [] };
    }
    const tokens = clean.split(/[,;，；]+/).map((t) => t.trim()).filter(Boolean);
    if (!tokens.length) {
      return { ok: false, error: "Nhập số chương/mục cần dịch (VD: 1-3, 5, 6, 7 hoặc 4).", units: [] };
    }
    const selected = new Set();
    const tokenRe = /^(\d+)(?:\s*[-–—]\s*(\d+))?$/;
    for (const tok of tokens) {
      const m = tok.match(tokenRe);
      if (!m) {
        return {
          ok: false,
          error: `Định dạng không hợp lệ: "${tok}". Chỉ hỗ trợ số đơn hoặc khoảng (VD: 1-3, 5, 6, 7).`,
          units: [],
        };
      }
      const start = parseInt(m[1], 10);
      const end = m[2] !== undefined ? parseInt(m[2], 10) : start;
      if (start < 1 || end < 1) {
        return { ok: false, error: `Số chương/mục phải từ 1 trở lên (không hợp lệ: "${tok}").`, units: [] };
      }
      if (start > end) {
        return { ok: false, error: `Khoảng không hợp lệ "${tok}": số bắt đầu phải nhỏ hơn hoặc bằng số kết thúc.`, units: [] };
      }
      if (totalUnits > 0 && end > totalUnits) {
        return { ok: false, error: `Mục ${end} vượt quá tổng số mục của truyện (${totalUnits}).`, units: [] };
      }
      for (let i = start; i <= end; i += 1) {
        selected.add(i);
      }
    }
    return { ok: true, error: "", units: Array.from(selected).sort((a, b) => a - b) };
  }

  function getSkippedUnitsParsed() {
    const raw = els.skipChaptersInput ? els.skipChaptersInput.value.trim() : "";
    if (!raw) return { ok: true, error: "", units: [] };
    return parseChapterSelectionClient(raw, activeTotalUnits);
  }

  function isRangeSelectionValid() {
    if (!getSkippedUnitsParsed().ok) return false;
    if (!els.rangeModeSelect || els.rangeModeSelect.value !== "custom") return true;
    const raw = els.customRangeInput ? els.customRangeInput.value : "";
    return parseChapterSelectionClient(raw, activeTotalUnits).ok;
  }

  function updateRangeSelectionPreview() {
    if (!els.customRangeSummary) return true;
    const mode = els.rangeModeSelect ? els.rangeModeSelect.value : "all";
    const unitLabel = activeHasChapters ? "chương" : "mục";

    if (!activeJobId) {
      els.customRangeSummary.textContent = "";
      els.customRangeSummary.className = "range-summary hidden";
      return true;
    }

    const skipParsed = getSkippedUnitsParsed();
    if (!skipParsed.ok) {
      els.customRangeSummary.textContent = `Mục bỏ qua không hợp lệ: ${skipParsed.error}`;
      els.customRangeSummary.className = "range-summary is-error";
      return false;
    }
    const skipSet = new Set(skipParsed.units);

    if (mode === "custom") {
      const raw = els.customRangeInput ? els.customRangeInput.value : "";
      const parsed = parseChapterSelectionClient(raw, activeTotalUnits);
      if (!parsed.ok) {
        els.customRangeSummary.textContent = parsed.error;
        els.customRangeSummary.className = "range-summary is-error";
        return false;
      }
      const skippedInSel = parsed.units.filter((u) => skipSet.has(u));
      const activeUnits = parsed.units.filter((u) => !skipSet.has(u));
      const doneUnits = activeUnits.filter((u) => activeCompletedUnits.has(u));
      const todoUnits = activeUnits.filter((u) => !activeCompletedUnits.has(u));
      const selLabel = formatUnitRangesClient(parsed.units);
      const skipNote = skippedInSel.length > 0 ? ` • Bỏ qua ${skippedInSel.length} (${formatUnitRangesClient(skippedInSel)})` : "";
      if (activeUnits.length === 0) {
        els.customRangeSummary.textContent = `Tất cả ${parsed.units.length} ${unitLabel} đã chọn (${selLabel}) đều nằm trong danh sách bỏ qua.`;
        els.customRangeSummary.className = "range-summary is-done";
      } else if (todoUnits.length === 0) {
        els.customRangeSummary.textContent = `Tất cả ${activeUnits.length} ${unitLabel} cần dịch (${formatUnitRangesClient(activeUnits)}) đều đã được dịch trước đó — sẽ không dịch lại.${skipNote}`;
        els.customRangeSummary.className = "range-summary is-done";
      } else if (doneUnits.length > 0) {
        els.customRangeSummary.textContent =
          `Đã chọn ${parsed.units.length} ${unitLabel} (${selLabel})${skipNote} • Đã dịch sẵn ${doneUnits.length} (${formatUnitRangesClient(doneUnits)} — sẽ bỏ qua) • Cần dịch mới: ${todoUnits.length} (${formatUnitRangesClient(todoUnits)}).`;
        els.customRangeSummary.className = "range-summary";
      } else {
        els.customRangeSummary.textContent = `Đã chọn ${parsed.units.length} ${unitLabel} (${selLabel})${skipNote} • Sẽ dịch mới ${todoUnits.length} ${unitLabel} (${formatUnitRangesClient(todoUnits)}).`;
        els.customRangeSummary.className = "range-summary";
      }
      return true;
    }

    if (mode === "partial" && (activeCompletedUnits.size > 0 || skipSet.size > 0)) {
      const n = Math.max(1, Math.min(activeTotalUnits || 1, parseInt(els.unitCountInput.value || "1", 10) || 1));
      const units = [];
      for (let i = 1; i <= n; i += 1) units.push(i);
      const skippedInSel = units.filter((u) => skipSet.has(u));
      const activeUnits = units.filter((u) => !skipSet.has(u));
      const doneUnits = activeUnits.filter((u) => activeCompletedUnits.has(u));
      const todoUnits = activeUnits.filter((u) => !activeCompletedUnits.has(u));
      if (skippedInSel.length > 0 || doneUnits.length > 0) {
        const skipNote = skippedInSel.length > 0 ? `Bỏ qua ${skippedInSel.length} (${formatUnitRangesClient(skippedInSel)}) • ` : "";
        if (activeUnits.length === 0) {
          els.customRangeSummary.textContent = `Tất cả ${n} ${unitLabel} đầu (1-${n}) đều nằm trong danh sách bỏ qua.`;
          els.customRangeSummary.className = "range-summary is-done";
        } else if (todoUnits.length === 0) {
          els.customRangeSummary.textContent = `${skipNote}Tất cả ${activeUnits.length} ${unitLabel} còn lại đều đã được dịch trước đó — sẽ không dịch lại.`;
          els.customRangeSummary.className = "range-summary is-done";
        } else {
          const donePart = doneUnits.length > 0 ? `Đã dịch sẵn ${doneUnits.length} (${formatUnitRangesClient(doneUnits)} — giữ nguyên) • ` : "";
          els.customRangeSummary.textContent =
            `Trong ${n} ${unitLabel} đầu: ${skipNote}${donePart}Cần dịch: ${todoUnits.length} (${formatUnitRangesClient(todoUnits)}).`;
          els.customRangeSummary.className = "range-summary";
        }
        return true;
      }
    }

    if (mode === "all" && skipSet.size > 0) {
      const n = activeTotalUnits || 0;
      let doneInActive = 0;
      let todoCount = 0;
      for (let i = 1; i <= n; i += 1) {
        if (skipSet.has(i)) continue;
        if (activeCompletedUnits.has(i)) doneInActive += 1;
        else todoCount += 1;
      }
      const skipNote = `Bỏ qua ${skipParsed.units.length} ${unitLabel} (${formatUnitRangesClient(skipParsed.units)})`;
      if (todoCount === 0) {
        els.customRangeSummary.textContent = `Toàn bộ truyện (${skipNote}) — đã dịch xong tất cả ${doneInActive} ${unitLabel} cần dịch.`;
        els.customRangeSummary.className = "range-summary is-done";
      } else {
        const donePart = doneInActive > 0 ? ` • Đã dịch sẵn ${doneInActive}` : "";
        els.customRangeSummary.textContent = `Toàn bộ truyện: ${skipNote}${donePart} • Còn lại cần dịch: ${todoCount} ${unitLabel}.`;
        els.customRangeSummary.className = "range-summary";
      }
      return true;
    }

    els.customRangeSummary.textContent = "";
    els.customRangeSummary.className = "range-summary hidden";
    return true;
  }

  function updateRangeUI() {
    const mode = els.rangeModeSelect.value;
    const isPartial = mode === "partial";
    const isCustom = mode === "custom";
    els.unitCountField.classList.toggle("hidden", !isPartial);
    if (els.customRangeField) els.customRangeField.classList.toggle("hidden", !isCustom);
    els.unitCountLabel.textContent = activeHasChapters ? "Số chương đầu muốn dịch" : "Số đoạn (chunk) đầu muốn dịch";
    if (els.customRangeLabel) {
      els.customRangeLabel.textContent = activeHasChapters
        ? `Chọn chương cần dịch (1-${activeTotalUnits || "N"})`
        : `Chọn đoạn cần dịch (1-${activeTotalUnits || "N"})`;
    }
    updateRangeSelectionPreview();
  }

  function formatDuration(seconds, showDecimal = false) {
    const clamped = Math.max(0, Number(seconds) || 0);
    if (clamped < 60) {
      return showDecimal && clamped < 10 ? `${clamped.toFixed(1)}s` : `${Math.round(clamped)}s`;
    }
    const m = Math.floor(clamped / 60), s = Math.round(clamped % 60);
    if (m < 60) return `${m}m ${s}s`;
    const h = Math.floor(m / 60);
    return `${h}h ${m % 60}m ${s}s`;
  }

  function formatSpeed(tokensPerSec) {
    if (tokensPerSec === null || tokensPerSec === undefined) return "";
    const num = Number(tokensPerSec);
    if (!Number.isFinite(num) || num <= 0) return "";
    return `${num.toFixed(1)} tok/s`;
  }

  function formatElapsedAndSpeed(seconds, tokensPerSec = null, showDecimal = false) {
    const timeText = `Thời gian dịch: ${formatDuration(seconds, showDecimal)}`;
    const speedLabel = formatSpeed(tokensPerSec);
    return speedLabel ? `${timeText} • ${speedLabel}` : timeText;
  }

  function startElapsedTimer(startedAtIso) {
    if (elapsedTimer) clearInterval(elapsedTimer);
    const start = startedAtIso ? new Date(startedAtIso) : new Date();
    const el = document.getElementById("elapsedTime");
    function tick() {
      const secs = (Date.now() - start.getTime()) / 1000;
      if (el) el.textContent = formatElapsedAndSpeed(secs, activeJobTokensPerSec);
    }
    tick();
    elapsedTimer = setInterval(tick, 1000);
  }

  function stopElapsedTimer(startedAtIso, finishedAtIso, updatedAtIso) {
    if (elapsedTimer) { clearInterval(elapsedTimer); elapsedTimer = null; }
    const el = document.getElementById("elapsedTime");
    if (!el) return;
    const endIso = finishedAtIso || updatedAtIso;
    if (startedAtIso && endIso) {
      const secs = (new Date(endIso) - new Date(startedAtIso)) / 1000;
      el.textContent = formatElapsedAndSpeed(secs, activeJobTokensPerSec);
    } else if (startedAtIso) {
      const secs = (Date.now() - new Date(startedAtIso).getTime()) / 1000;
      el.textContent = formatElapsedAndSpeed(secs, activeJobTokensPerSec);
    } else {
      el.textContent = "";
    }
  }

  function startTextElapsedTimer() {
    if (textElapsedTimer) clearInterval(textElapsedTimer);
    const startMs = Date.now();
    function tick() {
      if (els.textElapsedTime) {
        const secs = (Date.now() - startMs) / 1000;
        els.textElapsedTime.textContent = formatElapsedAndSpeed(secs, textTranslationState.tokensPerSec);
      }
    }
    tick();
    textElapsedTimer = setInterval(tick, 1000);
    return startMs;
  }

  function stopTextElapsedTimer(finalSeconds = null, tokensPerSec = textTranslationState.tokensPerSec) {
    if (textElapsedTimer) {
      clearInterval(textElapsedTimer);
      textElapsedTimer = null;
    }
    if (!els.textElapsedTime) return;
    if (finalSeconds !== null && !Number.isNaN(Number(finalSeconds))) {
      const secs = Math.max(0, Number(finalSeconds));
      els.textElapsedTime.textContent = formatElapsedAndSpeed(secs, tokensPerSec, secs < 10);
    } else {
      els.textElapsedTime.textContent = "";
    }
  }

  function formatClockTime(isoTime) {
    const dt = isoTime ? new Date(isoTime) : new Date();
    if (Number.isNaN(dt.getTime())) return "";
    return dt.toLocaleTimeString("vi-VN", { hour12: false });
  }

  function clearErrorBox() {
    els.errorBox.textContent = "";
    els.errorBox.classList.add("hidden");
  }

  function clearGapNotice() {
    if (!els.gapNotice) return;
    els.gapNotice.textContent = "";
    els.gapNotice.classList.add("hidden");
  }

  function formatGapSummary(gaps) {
    if (!Array.isArray(gaps) || !gaps.length) return "";
    const indices = gaps.slice(0, 12).map((g) => g.unit_index);
    const extra = gaps.length > 12 ? `... (+${gaps.length - 12} mục khác)` : "";
    return `${indices.join(", ")}${extra}`;
  }

  function resetActivityLog(jobId = null) {
    logJobId = jobId;
    lastLoggedKey = "";
    activityEntries = [];
    els.activityLog.innerHTML = "";
    els.activityLog.classList.add("hidden");
  }

  function appendActivity(message, isoTime = null) {
    if (!message) return;
    const t = formatClockTime(isoTime) || formatClockTime();
    activityEntries.push({ time: t, message });
    if (activityEntries.length > 10) {
      activityEntries = activityEntries.slice(-10);
    }
    els.activityLog.innerHTML = "";
    activityEntries.forEach((entry) => {
      const li = document.createElement("li");
      const timeSpan = document.createElement("span");
      timeSpan.className = "log-time";
      timeSpan.textContent = `[${entry.time}]`;
      li.appendChild(timeSpan);
      li.appendChild(document.createTextNode(entry.message));
      els.activityLog.appendChild(li);
    });
    els.activityLog.classList.remove("hidden");
    els.activityLog.scrollTop = els.activityLog.scrollHeight;
  }

  function updateDownloadLinks(jobId) {
    document.querySelectorAll(".btn-download").forEach((a) => {
      const fmt = a.getAttribute("data-fmt");
      a.href = `/api/jobs/${jobId}/export/${fmt}`;
    });
  }

  function setFileTabLocked(locked) {
    const isLocked = Boolean(locked);
    const controls = [
      els.fileInput,
      els.modelPresetSelect,
      els.sourceLangSelect,
      els.genreSelect,
      els.filePolishSelect,
      els.rangeModeSelect,
      els.unitCountInput,
      els.customRangeInput,
      els.skipChaptersInput,
      els.footnotesCheckbox,
      els.fileCustomNotesInput,
      els.clearHistoryBtn,
      els.clearProgressBtn,
    ];
    controls.forEach((el) => {
      if (el) el.disabled = isLocked;
    });
    if (els.historyList) {
      els.historyList.querySelectorAll("button").forEach((btn) => {
        btn.disabled = isLocked;
      });
    }
    document.querySelectorAll(".btn-download").forEach((a) => {
      a.classList.toggle("is-locked", isLocked);
      if (isLocked) {
        a.setAttribute("aria-disabled", "true");
        a.setAttribute("tabindex", "-1");
      } else {
        a.removeAttribute("aria-disabled");
        a.removeAttribute("tabindex");
      }
    });
    if (isLocked) {
      [els.startBtn, els.resumeBtn, els.translateAllBtn, els.resetBtn, els.refreshPreviewBtn].forEach((btn) => {
        if (btn) btn.disabled = true;
      });
    } else {
      [els.resumeBtn, els.translateAllBtn, els.resetBtn].forEach((btn) => {
        if (btn) btn.disabled = false;
      });
    }
  }

  function setTextTabLocked(locked) {
    const isLocked = Boolean(locked);
    const controls = [
      els.textModelPresetSelect,
      els.textSourceLangSelect,
      els.textGenreSelect,
      els.textPolishSelect,
      els.textFootnotesCheckbox,
      els.textCustomNotesInput,
      els.textSourceInput,
      els.textClearBtn,
      els.textTranslateBtn,
      els.textCopyBtn,
      els.textDownloadBtn,
    ];
    controls.forEach((el) => {
      if (el) el.disabled = isLocked;
    });
    if (els.textCancelBtn) {
      els.textCancelBtn.disabled = false;
    }
  }

  document.querySelectorAll(".btn-download").forEach((a) => {
    a.addEventListener("click", (e) => {
      if (activeJobRunning || a.classList.contains("is-locked")) {
        e.preventDefault();
      }
    });
  });

  function refreshPdfPreview(jobId) {
    els.pdfPreviewWrap.classList.remove("hidden");
    els.previewHint.textContent = "Đang tạo bản xem PDF...";
    els.pdfPreviewFrame.src = `/api/jobs/${jobId}/export/pdf?inline=1&t=${Date.now()}`;
  }

  els.pdfPreviewFrame.addEventListener("load", () => {
    if (els.pdfPreviewFrame.getAttribute("src")) {
      els.previewHint.textContent = "";
    }
  });

  function renderJobState(data) {
    const { job, is_running } = data;
    if (job.id !== logJobId) {
      resetActivityLog(job.id);
      manualPreviewLoaded = false;
    }
    activeJobId = job.id;
    activeTotalUnits = job.total_units;
    activeHasChapters = job.has_chapters;
    const completedIndices =
      data.audit && Array.isArray(data.audit.completed_unit_indices)
        ? data.audit.completed_unit_indices
        : Array.isArray(data.chapters) && data.chapters.length > 0
          ? data.chapters.filter((c) => c.status === "completed").map((c) => c.unit_index)
          : null;
    if (completedIndices !== null) {
      activeCompletedUnits = new Set(completedIndices.map((n) => Number(n)));
    }

    if (els.bookTitle && job.title) {
      els.bookTitle.textContent = job.title + (job.author ? ` — ${job.author}` : "");
    }

    els.progressCard.classList.remove("hidden");
    const selectedUnits = Array.isArray(job.selected_units) ? job.selected_units : [];
    const skippedUnits = Array.isArray(job.skipped_units) ? job.skipped_units : [];
    const skippedSet = new Set(skippedUnits.map((n) => Number(n)));
    const hasCustomSelection = selectedUnits.length > 0;
    const done = job.completed_units || 0;

    const baseTargets = hasCustomSelection
      ? selectedUnits.map((n) => Number(n))
      : Array.from({ length: Math.max(1, job.target_units) }, (_, i) => i + 1);
    const activeTargets = baseTargets.filter((u) => !skippedSet.has(u));
    const selTotal = activeTargets.length;
    const selDone = activeTargets.filter((u) => activeCompletedUnits.has(u)).length;
    const pct = selTotal > 0 ? Math.min(100, Math.round((selDone / selTotal) * 100)) : 100;
    const skipBadge = skippedUnits.length > 0 ? ` • Bỏ qua: ${formatUnitRangesClient(skippedUnits)}` : "";

    els.progressFill.style.width = `${pct}%`;
    els.progressPercent.textContent = `${pct}%`;
    if (hasCustomSelection) {
      const rangeLabel = formatUnitRangesClient(selectedUnits);
      els.unitCounter.textContent = `Đã chọn (${rangeLabel}): ${selDone} / ${selTotal}${skipBadge} • Tổng đã dịch: ${done} / ${job.total_units}`;
    } else if (skippedUnits.length > 0) {
      els.unitCounter.textContent = `${selDone} / ${selTotal} mục cần dịch (Tổng: ${job.total_units}${skipBadge})`;
    } else {
      els.unitCounter.textContent = `${done} / ${Math.max(1, job.target_units)} (Tổng: ${job.total_units})`;
    }
    const clock = formatClockTime(job.updated_at);
    els.lastUpdated.textContent = clock ? `Cập nhật: ${clock}` : "";

    // Trust live thread state (is_running) so an orphaned DB 'running' row does not spin forever
    const running = Boolean(is_running);
    activeJobRunning = running;
    const orphanedRunning = !running && job.status === "running";
    const displayStatus = orphanedRunning ? "paused" : job.status;
    const statusText = orphanedRunning
      ? "Luồng dịch không còn chạy (máy chủ có thể đã dừng). Bấm 'Tiếp tục dịch' để chạy tiếp."
      : (job.status_message || "");

    els.statusMessage.textContent = statusText;
    const rawTps = data.tokens_per_sec ?? job.last_tokens_per_sec;
    activeJobTokensPerSec =
      typeof rawTps === "number" && Number.isFinite(rawTps) && rawTps > 0 ? rawTps : null;
    if (running) {
      startElapsedTimer(job.started_at || null);
    } else {
      stopElapsedTimer(job.started_at || null, job.finished_at || null, job.updated_at || null);
    }

    els.statusBadge.textContent = orphanedRunning
      ? "Gián đoạn"
      : running && (job.status_message || "").startsWith("Đang tạm dừng")
        ? "Đang tạm dừng..."
        : (STATUS_LABELS[displayStatus] || displayStatus);
    els.statusBadge.className = `badge ${
      running && (job.status_message || "").startsWith("Đang tạm dừng") ? "paused" : displayStatus
    }`;

    const logKey = `${displayStatus}|${done}|${statusText}`;
    if (logKey !== lastLoggedKey && statusText) {
      lastLoggedKey = logKey;
      appendActivity(statusText, job.updated_at);
    }

    if (job.error_message) {
      if (!running && job.status === "failed") {
        els.errorBox.textContent =
          "Lỗi ở lần chạy gần nhất (tiến độ đã dịch vẫn được lưu; bấm 'Tiếp tục dịch' hoặc 'Bắt đầu dịch' để thử lại):\n" +
          job.error_message;
      } else {
        els.errorBox.textContent = job.error_message;
      }
      els.errorBox.classList.remove("hidden");
    } else {
      clearErrorBox();
    }

    if (data.audit) {
      const gaps = data.audit.missing_in_between || [];
      if (gaps.length > 0 && els.gapNotice) {
        els.gapNotice.textContent = `Phát hiện ${gaps.length} mục bị thiếu hoặc dịch chưa đạt ở giữa (mục ${formatGapSummary(gaps)}). Khi chạy tiếp, hệ thống sẽ tự động dịch bù các mục này trước.`;
        els.gapNotice.classList.remove("hidden");
      } else {
        clearGapNotice();
      }
    }

    const isPausing = running && (job.status_message || "").startsWith("Đang tạm dừng");
    els.startBtn.disabled = running || !activeJobId || !isRangeSelectionValid();
    els.pauseBtn.classList.toggle("hidden", !running);
    els.pauseBtn.disabled = isPausing;
    els.pauseBtn.textContent = isPausing ? "Đang tạm dừng..." : "Tạm dừng";
    const canResume = !running && (job.status === "paused" || job.status === "failed" || selDone < selTotal);
    els.resumeBtn.classList.toggle("hidden", !canResume);
    let remainingUntranslatedOutsideSkip = 0;
    for (let u = 1; u <= job.total_units; u += 1) {
      if (!skippedSet.has(u) && !activeCompletedUnits.has(u)) {
        remainingUntranslatedOutsideSkip += 1;
      }
    }
    const hasRemaining = !running && remainingUntranslatedOutsideSkip > 0 && (hasCustomSelection || baseTargets.length < job.total_units);
    els.translateAllBtn.classList.toggle("hidden", !hasRemaining);
    const canReset = !running && (done > 0 || job.status === "paused" || job.status === "failed" || job.status === "completed");
    els.resetBtn.classList.toggle("hidden", !canReset);
    if (els.clearProgressBtn) {
      els.clearProgressBtn.classList.toggle("hidden", done <= 0);
      els.clearProgressBtn.disabled = running;
    }
    updateRangeSelectionPreview();
    if (job.split_mode && job.total_units) {
      const unitLabel = job.has_chapters ? "chương" : "đoạn (chunk)";
      const doneSuffix = done > 0 ? ` • Đã dịch ${formatCount(done)}/${formatCount(job.total_units)} ${unitLabel}` : "";
      els.splitInfo.textContent = `${SPLIT_MODE_LABELS[job.split_mode] || job.split_mode} • Phát hiện ${formatCount(job.total_units)} ${unitLabel}${doneSuffix}`;
    }

    els.refreshPreviewBtn.disabled = running;
    if (running) {
      setFileTabLocked(true);
    } else {
      setFileTabLocked(false);
      syncFileModelCapabilities();
    }
    if (done > 0) {
      els.outputCard.classList.remove("hidden");
      updateDownloadLinks(job.id);
      if (running) {
        els.pdfPreviewWrap.classList.add("hidden");
        els.pdfPreviewFrame.removeAttribute("src");
        els.previewHint.textContent =
          "Xem trước PDF và tải file tạm khóa trong khi đang dịch (bạn vẫn có thể xem trước hoặc tải sau khi tạm dừng/hoàn thành).";
      } else if (done <= AUTO_PREVIEW_MAX_CHAPTERS) {
        if (done !== lastPreviewCompleted) {
          lastPreviewCompleted = done;
          refreshPdfPreview(job.id);
        }
      } else if (!manualPreviewLoaded) {
        els.pdfPreviewWrap.classList.add("hidden");
        els.previewHint.textContent = `Đã dịch ${done} mục — tải file ở trên hoặc bấm "Cập nhật bản xem PDF" để xem trước.`;
      }
    }

    if (!running) {
      if (pollTimer) {
        clearTimeout(pollTimer);
        pollTimer = null;
      }
      loadHistory();
    }
  }

  let pollInFlight = false;
  let pollGeneration = 0;

  function scheduleNextPoll(gen) {
    if (gen !== pollGeneration || !activeJobId || !activeJobRunning) return;
    if (pollTimer) clearTimeout(pollTimer);
    const delayMs = document.hidden ? 5000 : 1500;
    pollTimer = setTimeout(() => pollJob(gen), delayMs);
  }

  async function pollJob(expectedGen = pollGeneration) {
    if (!activeJobId || pollInFlight) return;
    pollInFlight = true;
    try {
      const fetchOpts =
        typeof AbortSignal !== "undefined" && typeof AbortSignal.timeout === "function"
          ? { signal: AbortSignal.timeout(8000) }
          : {};
      const compactSuffix = activeJobRunning ? "?compact=1" : "";
      const res = await fetch(`/api/jobs/${activeJobId}${compactSuffix}`, fetchOpts);
      if (!res.ok) {
        throw new Error(`HTTP ${res.status}`);
      }
      const data = await res.json();
      consecutivePollFailures = 0;
      renderJobState(data);
    } catch (_) {
      consecutivePollFailures += 1;
      if (consecutivePollFailures === 3) {
        const msg = "Mất kết nối tạm thời tới máy chủ (server có thể đã dừng hoặc đang bận).";
        els.statusMessage.textContent = msg;
        appendActivity(msg);
      }
    } finally {
      pollInFlight = false;
      if (expectedGen === pollGeneration && activeJobRunning) {
        scheduleNextPoll(expectedGen);
      }
    }
  }

  function startPolling() {
    consecutivePollFailures = 0;
    pollGeneration += 1;
    if (pollTimer) {
      clearTimeout(pollTimer);
      pollTimer = null;
    }
    pollJob(pollGeneration);
  }

  async function startTranslation(overrideTargetUnits = null) {
    if (!activeJobId) return;
    const mode = els.rangeModeSelect.value;
    let targetUnits = activeTotalUnits;
    let chapterSelection = "";
    if (overrideTargetUnits !== null) {
      targetUnits = overrideTargetUnits;
      chapterSelection = "";
    } else if (mode === "custom") {
      const rawSpec = els.customRangeInput ? els.customRangeInput.value.trim() : "";
      const parsed = parseChapterSelectionClient(rawSpec, activeTotalUnits);
      if (!parsed.ok) {
        updateRangeSelectionPreview();
        alert(parsed.error);
        return;
      }
      chapterSelection = rawSpec;
      targetUnits = parsed.units.length;
    } else if (mode === "partial") {
      targetUnits = Math.max(1, parseInt(els.unitCountInput.value || "1", 10));
    }

    const skipParsed = getSkippedUnitsParsed();
    if (!skipParsed.ok) {
      updateRangeSelectionPreview();
      alert(`Mục bỏ qua không hợp lệ: ${skipParsed.error}`);
      return;
    }
    const skipChapters = els.skipChaptersInput ? els.skipChaptersInput.value.trim() : "";

    clearErrorBox();
    els.progressCard.classList.remove("hidden");
    els.statusBadge.textContent = "Đang khởi động";
    els.statusBadge.className = "badge running";
    els.statusMessage.textContent = "Đang gửi yêu cầu dịch tới máy chủ...";
    appendActivity("Bắt đầu / tiếp tục phiên dịch...");
    activeJobTokensPerSec = null;
    startElapsedTimer(null);

    activeJobRunning = true;
    setFileTabLocked(true);
    els.pauseBtn.classList.remove("hidden");
    els.pauseBtn.disabled = false;
    els.pauseBtn.textContent = "Tạm dừng";
    els.pdfPreviewWrap.classList.add("hidden");
    els.pdfPreviewFrame.removeAttribute("src");
    els.resumeBtn.classList.add("hidden");
    els.translateAllBtn.classList.add("hidden");
    els.resetBtn.classList.add("hidden");

    try {
      const res = await fetch(`/api/jobs/${activeJobId}/start`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          model_preset: els.modelPresetSelect ? els.modelPresetSelect.value : "default",
          polish_mode: els.filePolishSelect ? els.filePolishSelect.value : "",
          source_lang: els.sourceLangSelect ? els.sourceLangSelect.value : "auto",
          genre: els.genreSelect.value,
          include_footnotes: els.footnotesCheckbox.checked,
          target_units: targetUnits,
          chapter_selection: chapterSelection || null,
          skip_chapters: skipChapters,
          custom_notes: els.fileCustomNotesInput ? els.fileCustomNotesInput.value : "",
        }),
      });
      const body = await res.json();
      if (!res.ok) {
        alert(body.detail || "Không thể bắt đầu dịch.");
        activeJobRunning = false;
        setFileTabLocked(false);
        syncFileModelCapabilities();
        await pollJob();
        return;
      }
      lastPreviewCompleted = 0;
      startPolling();
    } catch (err) {
      alert("Lỗi kết nối server: " + err.message);
      activeJobRunning = false;
      setFileTabLocked(false);
      syncFileModelCapabilities();
    }
  }

  async function loadHistory() {
    try {
      const res = await fetch("/api/jobs");
      const data = await res.json();
      const jobs = data.jobs || [];
      if (!jobs.length) {
        els.historyList.innerHTML = "";
        els.historyCard.classList.add("hidden");
        return;
      }
      els.historyCard.classList.remove("hidden");
      els.historyList.innerHTML = "";
      jobs.forEach((j) => {
        const li = document.createElement("li");
        const left = document.createElement("div");
        const titleEl = document.createElement("strong");
        titleEl.textContent = j.title;
        const metaEl = document.createElement("span");
        metaEl.className = "muted";
        const jSel = Array.isArray(j.selected_units) ? j.selected_units : [];
        if (jSel.length > 0) {
          const jSelDone = typeof j.selected_completed_units === "number" ? j.selected_completed_units : j.completed_units;
          metaEl.textContent = ` (Đã chọn ${jSelDone}/${jSel.length} • Tổng ${j.completed_units}/${j.total_units} - ${STATUS_LABELS[j.status] || j.status})`;
        } else {
          metaEl.textContent = ` (${j.completed_units}/${j.target_units} - ${STATUS_LABELS[j.status] || j.status})`;
        }
        left.appendChild(titleEl);
        left.appendChild(metaEl);

        const actions = document.createElement("div");
        actions.className = "history-actions";

        const openBtn = document.createElement("button");
        openBtn.type = "button";
        openBtn.className = "btn btn-small btn-outline";
        openBtn.textContent = "Mở";
        openBtn.disabled = activeJobRunning;
        openBtn.onclick = async () => {
          if (activeJobRunning) return;
          lastPreviewCompleted = -1;
          const r = await fetch(`/api/jobs/${j.id}`);
          if (r.ok) {
            const d = await r.json();
            if (els.modelPresetSelect && d.job.model_preset) {
              els.modelPresetSelect.value = d.job.model_preset;
            }
            if (els.filePolishSelect) {
              els.filePolishSelect.value = d.job.polish_mode || "";
            }
            if (els.sourceLangSelect && d.job.source_lang) {
              els.sourceLangSelect.value = d.job.source_lang;
            }
            setNotesBox(els.fileNotesDetails, els.fileCustomNotesInput, d.job.custom_notes || "");
            if (Array.isArray(d.job.selected_units) && d.job.selected_units.length > 0) {
              els.rangeModeSelect.value = "custom";
              if (els.customRangeInput) {
                els.customRangeInput.value = formatUnitRangesClient(d.job.selected_units);
              }
            } else if (d.job.target_units < d.job.total_units) {
              els.rangeModeSelect.value = "partial";
              els.unitCountInput.value = String(d.job.target_units);
            } else {
              els.rangeModeSelect.value = "all";
            }
            if (els.skipChaptersInput) {
              els.skipChaptersInput.value = Array.isArray(d.job.skipped_units) && d.job.skipped_units.length > 0
                ? formatUnitRangesClient(d.job.skipped_units)
                : "";
            }
            renderFileSummary({
              title: d.job.title,
              author: d.job.author,
              filename: d.job.filename,
              sourceLang: d.job.source_lang || "vi_convert",
              splitMode: d.job.split_mode,
              totalUnits: d.job.total_units,
              completedUnits: d.audit ? d.audit.valid_completed_units : (d.job.completed_units || 0),
              hasChapters: d.job.has_chapters,
              wordCount: d.job.word_count,
              approxTokenCount: d.job.approx_token_count,
              isInspect: false,
            });
            renderJobState(d);
            updateRangeUI();
            syncFileModelCapabilities();
            if (d.is_running) startPolling();
          }
        };

        const dismissBtn = document.createElement("button");
        dismissBtn.type = "button";
        dismissBtn.className = "btn btn-small btn-outline btn-icon-close";
        dismissBtn.textContent = "×";
        dismissBtn.disabled = activeJobRunning;
        dismissBtn.title = "Xóa khỏi danh sách gần đây (dữ liệu đã dịch vẫn được lưu trong CSDL)";
        dismissBtn.setAttribute("aria-label", `Xóa ${j.title} khỏi danh sách gần đây`);
        dismissBtn.onclick = async () => {
          if (activeJobRunning) return;
          dismissBtn.disabled = true;
          try {
            const r = await fetch(`/api/jobs/${j.id}/hide`, { method: "POST" });
            if (!r.ok) {
              const body = await r.json().catch(() => ({}));
              alert(body.detail || "Không thể xóa mục khỏi danh sách.");
              dismissBtn.disabled = false;
              return;
            }
            await loadHistory();
          } catch (err) {
            alert("Lỗi kết nối server: " + err.message);
            dismissBtn.disabled = false;
          }
        };

        actions.appendChild(openBtn);
        actions.appendChild(dismissBtn);
        li.appendChild(left);
        li.appendChild(actions);
        els.historyList.appendChild(li);
      });
    } catch (_) {}
  }

  if (els.clearHistoryBtn) {
    els.clearHistoryBtn.addEventListener("click", async () => {
      els.clearHistoryBtn.disabled = true;
      try {
        const res = await fetch("/api/jobs/clear-history", { method: "POST" });
        if (!res.ok) {
          const body = await res.json().catch(() => ({}));
          alert(body.detail || "Không thể xóa danh sách gần đây.");
          return;
        }
        await loadHistory();
      } catch (err) {
        alert("Lỗi kết nối server: " + err.message);
      } finally {
        els.clearHistoryBtn.disabled = false;
      }
    });
  }

  function detectSourceLangClient(text) {
    const sample = (text || "").slice(0, 25000);
    const cjkMatches = sample.match(CJK_CHAR_RE);
    const viMatches = sample.match(VI_DIACRITIC_RE);
    const latinMatches = sample.match(LATIN_ASCII_RE);
    const cjk = cjkMatches ? cjkMatches.length : 0;
    const vi = viMatches ? viMatches.length : 0;
    const latin = latinMatches ? latinMatches.length : 0;
    const total = cjk + vi + latin;
    if (total === 0) return "vi_convert";
    const cjkRatio = cjk / total;
    if ((cjk >= 2 && cjkRatio >= 0.3) || (cjk >= 20 && cjkRatio >= 0.15)) return "zh";
    if (vi >= 1 && vi / Math.max(1, latin + vi) >= 0.04) return "vi_convert";
    if (latin >= 3) return "en";
    if (cjk > 0) return "zh";
    return "vi_convert";
  }

  function syncNotesFormatHint(preset, textareaEl, warnEl, polishSelect = null) {
    if (!textareaEl) return;
    const isHunyuan = preset && preset.prompt_profile === "hunyuan_mt";
    const hasPolish = Boolean(isHunyuan && polishSelect && polishSelect.value);
    if (hasPolish) {
      textareaEl.placeholder =
        "Pass 1 (Hunyuan MT) dùng cặp 'Từ gốc = Tên Việt' (VD: 隗辛 = Ngỗi Tân).\n" +
        "Pass 2 hiểu cả quy tắc xưng hô tự do (VD: Ngỗi Tân là học sinh, gọi Trương Mẹ là cô/bác).";
    } else {
      textareaEl.placeholder = isHunyuan ? HUNYUAN_NOTES_PLACEHOLDER : DEFAULT_NOTES_PLACEHOLDER;
    }
    if (!warnEl) return;
    if (!isHunyuan || hasPolish) {
      warnEl.textContent = "";
      warnEl.classList.add("hidden");
      return;
    }
    const rawLines = (textareaEl.value || "").split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
    const hasInvalidLine = rawLines.some((line) => !HUNYUAN_PAIR_LINE_RE.test(line));
    if (hasInvalidLine) {
      warnEl.textContent =
        'Hunyuan MT 1.5 chỉ khóa được tên theo cặp "Từ gốc = Tên Việt" (VD: 隗辛 = Ngỗi Tân). ' +
        'Các dòng mô tả tự do như "nhân vật chính là..." sẽ bị bỏ qua trừ khi bật "Nhuận sắc & chỉnh xưng hô (Pass 2)" hoặc chọn Gemini / Gemma 3 4B.';
      warnEl.classList.remove("hidden");
    } else {
      warnEl.textContent = "";
      warnEl.classList.add("hidden");
    }
  }

  function getModelPresetMeta(id) {
    const models = defaults.models || [];
    return models.find((m) => m.id === id) || models[0] || {
      id: "default",
      supported_source_langs: ["auto", "vi_convert", "zh", "en"],
      supports_genre: true,
      supports_footnotes: true,
      hint: "",
    };
  }

  function syncModelCapabilities({
    modelSelect,
    langSelect,
    genreField,
    genreSelect,
    polishField,
    polishSelect,
    footnotesLabel,
    footnotesCheckbox,
    hintEl,
    warnEl,
    notesTextarea,
    notesWarnEl,
    autoTextSample = "",
  }) {
    const preset = getModelPresetMeta(modelSelect ? modelSelect.value : "default");
    const supportsGenre = preset.supports_genre !== false;
    const supportsFootnotes = preset.supports_footnotes !== false;
    const supportedLangs = preset.supported_source_langs || ["auto", "vi_convert", "zh", "en"];
    const isHunyuan = preset.prompt_profile === "hunyuan_mt";

    if (genreSelect) genreSelect.disabled = !supportsGenre;
    if (genreField) genreField.classList.toggle("disabled-control", !supportsGenre);
    if (polishField) polishField.classList.toggle("hidden", !isHunyuan);
    if (polishSelect) polishSelect.disabled = !isHunyuan;
    if (footnotesCheckbox) footnotesCheckbox.disabled = !supportsFootnotes;
    if (footnotesLabel) footnotesLabel.classList.toggle("disabled-control", !supportsFootnotes);
    syncNotesFormatHint(preset, notesTextarea, notesWarnEl, polishSelect);

    if (hintEl) {
      if (preset.hint) {
        hintEl.textContent = preset.hint;
        hintEl.classList.remove("hidden");
      } else {
        hintEl.textContent = "";
        hintEl.classList.add("hidden");
      }
    }

    const selectedLang = langSelect ? langSelect.value : "auto";
    let effectiveLang = selectedLang;
    if (selectedLang === "auto" && autoTextSample && autoTextSample.trim()) {
      effectiveLang = detectSourceLangClient(autoTextSample);
    }
    const compatible = supportedLangs.includes(effectiveLang);
    if (warnEl) {
      if (!compatible) {
        warnEl.textContent =
          `Mô hình ${preset.label || preset.id} chỉ hỗ trợ Tiếng Trung gốc và Tiếng Anh, không hỗ trợ dịch Convert Hán Việt. ` +
          `Nếu văn bản gốc thực chất là tiếng Trung/Anh, hãy chọn trực tiếp ở mục Ngôn ngữ gốc; ngược lại hãy chọn Gemini, Gemma 3 4B hoặc dòng Gemma 4.`;
        warnEl.classList.remove("hidden");
      } else {
        warnEl.textContent = "";
        warnEl.classList.add("hidden");
      }
    }
    return { preset, compatible };
  }

  function syncFileModelCapabilities() {
    const { compatible } = syncModelCapabilities({
      modelSelect: els.modelPresetSelect,
      langSelect: els.sourceLangSelect,
      genreField: els.fileGenreField,
      genreSelect: els.genreSelect,
      polishField: els.filePolishField,
      polishSelect: els.filePolishSelect,
      footnotesLabel: els.fileFootnotesLabel,
      footnotesCheckbox: els.footnotesCheckbox,
      hintEl: els.fileModelHint,
      warnEl: els.fileCompatWarning,
      notesTextarea: els.fileCustomNotesInput,
      notesWarnEl: els.fileNotesFormatWarning,
    });
    if (els.startBtn) {
      els.startBtn.disabled = !activeJobId || !compatible || activeJobRunning || !isRangeSelectionValid();
    }
    if (els.resumeBtn) els.resumeBtn.disabled = activeJobRunning || !compatible || !isRangeSelectionValid();
    if (els.translateAllBtn) els.translateAllBtn.disabled = activeJobRunning || !compatible;
    if (activeJobRunning) setFileTabLocked(true);
    return compatible;
  }

  function syncTextModelCapabilities() {
    const res = syncModelCapabilities({
      modelSelect: els.textModelPresetSelect,
      langSelect: els.textSourceLangSelect,
      genreField: els.textGenreField,
      genreSelect: els.textGenreSelect,
      polishField: els.textPolishField,
      polishSelect: els.textPolishSelect,
      footnotesLabel: els.textFootnotesLabel,
      footnotesCheckbox: els.textFootnotesCheckbox,
      hintEl: els.textModelHint,
      warnEl: els.textCompatWarning,
      notesTextarea: els.textCustomNotesInput,
      notesWarnEl: els.textNotesFormatWarning,
      autoTextSample: els.textSourceInput ? els.textSourceInput.value : "",
    });
    if (textTranslateAbortController) setTextTabLocked(true);
    return res;
  }

  function setNotesBox(detailsEl, textareaEl, value) {
    const val = value || "";
    if (textareaEl) textareaEl.value = val;
    if (detailsEl) detailsEl.open = Boolean(val.trim());
  }

  function populateSelectOptions(selectEl, items) {
    if (!selectEl) return;
    selectEl.innerHTML = "";
    (items || []).forEach((item) => {
      const opt = document.createElement("option");
      opt.value = item.id;
      opt.textContent = item.label;
      selectEl.appendChild(opt);
    });
  }

  function switchTab(tabName) {
    const mode = tabName === "text" ? "text" : tabName === "cover" ? "cover" : "file";
    const isFile = mode === "file";
    const isText = mode === "text";
    const isCover = mode === "cover";
    if (els.tabBtnFile) {
      els.tabBtnFile.classList.toggle("active", isFile);
      els.tabBtnFile.setAttribute("aria-selected", String(isFile));
    }
    if (els.tabBtnText) {
      els.tabBtnText.classList.toggle("active", isText);
      els.tabBtnText.setAttribute("aria-selected", String(isText));
    }
    if (els.tabBtnCover) {
      els.tabBtnCover.classList.toggle("active", isCover);
      els.tabBtnCover.setAttribute("aria-selected", String(isCover));
    }
    if (els.fileTabPanel) els.fileTabPanel.classList.toggle("hidden", !isFile);
    if (els.textTabPanel) els.textTabPanel.classList.toggle("hidden", !isText);
    if (els.coverTabPanel) els.coverTabPanel.classList.toggle("hidden", !isCover);
    if (els.appContainer) els.appContainer.classList.toggle("wide-mode", isText);
    try {
      localStorage.setItem(TAB_STORAGE_KEY, mode);
    } catch (_) {}
  }

  function countWordsAndTokensClient(text) {
    if (!text) return { wordCount: 0, approxTokens: 0 };
    const trimmed = text.trim();
    if (!trimmed) return { wordCount: 0, approxTokens: 0 };

    const totalChars = text.length;
    let cjkChars = 0;
    let totalWords = 0;

    if (CJK_TEST_RE.test(text)) {
      const cjkMatches = text.match(CJK_CHAR_RE);
      cjkChars = cjkMatches ? cjkMatches.length : 0;
      const nonCjkStripped = text.replace(CJK_CHAR_RE, " ").trim();
      const nonCjkWords = nonCjkStripped ? nonCjkStripped.split(/\s+/).length : 0;
      totalWords = cjkChars + nonCjkWords;
    } else {
      totalWords = trimmed.split(/\s+/).length;
    }

    if (totalWords === 0) return { wordCount: 0, approxTokens: 0 };

    const nonCjkChars = Math.max(0, totalChars - cjkChars);
    const nonCjkWords = Math.max(0, totalWords - cjkChars);
    const nonCjkTokens =
      nonCjkWords > 0
        ? (nonCjkChars / 3.5 + nonCjkWords * 1.4) / 2.0
        : nonCjkChars / 3.5;

    return {
      wordCount: totalWords,
      approxTokens: Math.max(1, Math.round(cjkChars + nonCjkTokens)),
    };
  }

  function showTextError(msg) {
    if (!els.textErrorBox) return;
    if (!msg) {
      els.textErrorBox.textContent = "";
      els.textErrorBox.classList.add("hidden");
      return;
    }
    els.textErrorBox.textContent = msg;
    els.textErrorBox.classList.remove("hidden");
  }

  function getTextCopyPayload() {
    const body = (textTranslationState.translatedText || "").trim();
    if (!body) return "";
    const includeFootnotes = els.textFootnotesCheckbox ? els.textFootnotesCheckbox.checked : true;
    const footnotes = (textTranslationState.footnotesText || "").trim();
    if (includeFootnotes && footnotes) {
      return `${body}\n\n---\nChú giải:\n${footnotes}`;
    }
    return body;
  }

  function saveTextStateToStorage() {
    try {
      const payload = {
        modelPreset: els.textModelPresetSelect ? els.textModelPresetSelect.value : "default",
        polishMode: els.textPolishSelect ? els.textPolishSelect.value : "",
        text: els.textSourceInput ? els.textSourceInput.value : "",
        sourceLang: els.textSourceLangSelect ? els.textSourceLangSelect.value : "auto",
        genre: els.textGenreSelect ? els.textGenreSelect.value : "auto",
        includeFootnotes: els.textFootnotesCheckbox ? els.textFootnotesCheckbox.checked : true,
        customNotes: els.textCustomNotesInput ? els.textCustomNotesInput.value : "",
        translatedText: textTranslationState.translatedText || "",
        footnotesText: textTranslationState.footnotesText || "",
        detectedSourceLang: textTranslationState.detectedSourceLang || "",
        chunksUsed: textTranslationState.chunksUsed || 0,
        elapsedSeconds: textTranslationState.elapsedSeconds,
        tokensPerSec: textTranslationState.tokensPerSec,
      };
      sessionStorage.setItem(TEXT_STATE_STORAGE_KEY, JSON.stringify(payload));
      localStorage.removeItem(TEXT_STATE_STORAGE_KEY);
    } catch (_) {}
  }

  function renderTextOutput() {
    if (!els.textOutputContent) return;
    const tr = (textTranslationState.translatedText || "").trim();
    const fn = (textTranslationState.footnotesText || "").trim();
    const hasOutput = Boolean(tr);

    if (hasOutput) {
      els.textOutputContent.textContent = tr;
      els.textOutputContent.classList.remove("is-empty");
    } else {
      els.textOutputContent.textContent = "Bản dịch sẽ hiển thị tại đây...";
      els.textOutputContent.classList.add("is-empty");
    }

    if (hasOutput && fn && (!els.textFootnotesCheckbox || els.textFootnotesCheckbox.checked)) {
      els.textFootnotesContent.textContent = fn;
      els.textFootnotesWrap.classList.remove("hidden");
    } else {
      els.textFootnotesContent.textContent = "";
      els.textFootnotesWrap.classList.add("hidden");
    }

    if (els.textOutputMeta) {
      if (hasOutput) {
        const langLabel =
          SOURCE_LANG_LABELS[textTranslationState.detectedSourceLang] ||
          textTranslationState.detectedSourceLang ||
          "";
        const parts = [];
        if (langLabel) parts.push(`Ngôn ngữ: ${langLabel}`);
        if (textTranslationState.chunksUsed > 1) {
          parts.push(`Chia ${textTranslationState.chunksUsed} phần dịch nối mạch`);
        }
        els.textOutputMeta.textContent = parts.join(" • ");
      } else {
        els.textOutputMeta.textContent = "";
      }
    }

    if (els.textElapsedTime && !textTranslateAbortController) {
      if (hasOutput && textTranslationState.elapsedSeconds != null) {
        const secs = Math.max(0, Number(textTranslationState.elapsedSeconds));
        els.textElapsedTime.textContent = formatElapsedAndSpeed(
          secs,
          textTranslationState.tokensPerSec,
          secs < 10
        );
      } else {
        els.textElapsedTime.textContent = "";
      }
    }

    if (els.textCopyBtn) els.textCopyBtn.disabled = !hasOutput;
    if (els.textDownloadBtn) els.textDownloadBtn.disabled = !hasOutput;
  }

  function updateTextInputMetrics() {
    if (!els.textSourceInput || !els.textLiveCounter) return;
    const text = els.textSourceInput.value || "";
    const maxWords = Number(defaults.text_max_words || 5000);
    const { wordCount, approxTokens } = countWordsAndTokensClient(text);
    const overLimit = wordCount > maxWords;

    els.textLiveCounter.textContent = `${formatCount(wordCount)} / ${formatCount(maxWords)} từ • ~${formatCount(approxTokens)} token`;
    els.textLiveCounter.classList.toggle("over-limit", overLimit);

    if (els.textSourceInput) {
      els.textSourceInput.placeholder = `Dán đoạn truyện Convert Hán Việt, Tiếng Trung gốc hoặc Tiếng Anh vào đây (tối đa ${formatCount(maxWords)} từ/ký tự Hán)...`;
    }

    if (overLimit) {
      showTextError(
        `Văn bản hiện có ${formatCount(wordCount)} từ/ký tự Hán, vượt giới hạn ${formatCount(maxWords)}. Vui lòng rút ngắn hoặc chuyển sang tab "Dịch File Truyện".`
      );
    } else if (els.textErrorBox && els.textErrorBox.dataset.limitError === "1") {
      showTextError("");
    }
    if (els.textErrorBox) {
      els.textErrorBox.dataset.limitError = overLimit ? "1" : "0";
    }

    const { compatible } = syncTextModelCapabilities();
    if (els.textTranslateBtn && !textTranslateAbortController) {
      els.textTranslateBtn.disabled = wordCount === 0 || overLimit || !compatible;
    }
  }

  function restoreTextStateFromStorage() {
    try {
      // Remove any legacy plaintext draft previously stored in localStorage
      localStorage.removeItem(TEXT_STATE_STORAGE_KEY);
      const raw = sessionStorage.getItem(TEXT_STATE_STORAGE_KEY);
      if (!raw) return;
      const saved = JSON.parse(raw);
      if (!saved || typeof saved !== "object") return;
      if (els.textModelPresetSelect && saved.modelPreset) {
        els.textModelPresetSelect.value = saved.modelPreset;
      }
      if (els.textPolishSelect && typeof saved.polishMode === "string") {
        els.textPolishSelect.value = saved.polishMode;
      }
      if (els.textSourceInput && typeof saved.text === "string") {
        els.textSourceInput.value = saved.text;
      }
      if (els.textSourceLangSelect && saved.sourceLang) {
        els.textSourceLangSelect.value = saved.sourceLang;
      }
      if (els.textGenreSelect && saved.genre) {
        els.textGenreSelect.value = saved.genre;
      }
      if (els.textFootnotesCheckbox && typeof saved.includeFootnotes === "boolean") {
        els.textFootnotesCheckbox.checked = saved.includeFootnotes;
      }
      if (typeof saved.customNotes === "string") {
        setNotesBox(els.textNotesDetails, els.textCustomNotesInput, saved.customNotes);
      }
      textTranslationState = {
        translatedText: saved.translatedText || "",
        footnotesText: saved.footnotesText || "",
        detectedSourceLang: saved.detectedSourceLang || "",
        chunksUsed: Number(saved.chunksUsed || 0),
        elapsedSeconds: typeof saved.elapsedSeconds === "number" ? saved.elapsedSeconds : null,
        tokensPerSec:
          typeof saved.tokensPerSec === "number" && saved.tokensPerSec > 0 ? saved.tokensPerSec : null,
      };
    } catch (_) {}
  }

  async function init() {
    const res = await fetch("/api/defaults");
    if (res.ok) {
      defaults = await res.json();
      populateSelectOptions(els.modelPresetSelect, defaults.models);
      populateSelectOptions(els.sourceLangSelect, defaults.source_languages);
      populateSelectOptions(els.genreSelect, defaults.genres);
      populateSelectOptions(els.textModelPresetSelect, defaults.models);
      populateSelectOptions(els.textSourceLangSelect, defaults.source_languages);
      populateSelectOptions(els.textGenreSelect, defaults.genres);
    }
    restoreTextStateFromStorage();
    syncFileModelCapabilities();
    updateTextInputMetrics();
    renderTextOutput();
    updateRangeUI();
    loadHistory();

    let initialTab = "file";
    try {
      const savedTab = localStorage.getItem(TAB_STORAGE_KEY);
      if (savedTab === "text" || savedTab === "cover") {
        initialTab = savedTab;
      }
    } catch (_) {}
    switchTab(initialTab);
  }

  els.rangeModeSelect.addEventListener("change", () => {
    updateRangeUI();
    syncFileModelCapabilities();
  });
  if (els.unitCountInput) {
    els.unitCountInput.addEventListener("input", () => {
      updateRangeSelectionPreview();
      syncFileModelCapabilities();
    });
  }
  if (els.customRangeInput) {
    els.customRangeInput.addEventListener("input", () => {
      updateRangeSelectionPreview();
      syncFileModelCapabilities();
    });
  }
  if (els.skipChaptersInput) {
    els.skipChaptersInput.addEventListener("input", () => {
      updateRangeSelectionPreview();
      syncFileModelCapabilities();
    });
  }

  els.fileInput.addEventListener("change", async () => {
    const file = els.fileInput.files[0];
    if (!file) return;
    els.inspectStatus.textContent = "Đang đọc và phân tích cấu trúc truyện...";
    els.startBtn.disabled = true;
    els.fileSummary.classList.add("hidden");
    const skipParsed = getSkippedUnitsParsed();
    if (!skipParsed.ok) {
      updateRangeSelectionPreview();
      alert(`Mục bỏ qua không hợp lệ: ${skipParsed.error}`);
      return;
    }
    const skipChapters = els.skipChaptersInput ? els.skipChaptersInput.value.trim() : "";

    clearErrorBox();
    clearGapNotice();
    resetActivityLog();
    manualPreviewLoaded = false;
    els.pdfPreviewFrame.removeAttribute("src");
    els.previewHint.textContent = "";

    const formData = new FormData();
    formData.append("file", file);

    try {
      const res = await fetch("/api/inspect", { method: "POST", body: formData });
      const data = await res.json();
      if (!res.ok) {
        els.inspectStatus.textContent = "";
        alert(data.detail || "Không đọc được file.");
        return;
      }
      activeJobId = data.job_id;
      activeTotalUnits = data.total_units;
      activeHasChapters = data.has_chapters;
      activeCompletedUnits = new Set((data.completed_unit_indices || []).map((n) => Number(n)));
      activeJobRunning = false;
      activeJobTokensPerSec = null;
      lastPreviewCompleted = 0;

      const unitLabel = data.has_chapters ? "chương" : "đoạn (chunk)";
      if (data.resumed) {
        const done = data.completed_units || 0;
        const gaps = data.missing_in_between || [];
        if (gaps.length > 0) {
          els.inspectStatus.textContent = `📂 Tìm thấy phiên dịch cũ: đã dịch hợp lệ ${done}/${data.total_units} ${unitLabel}. Phát hiện ${gaps.length} mục thiếu/lỗi ở giữa (${formatGapSummary(gaps)}) — sẽ tự động dịch bù trước khi tiếp tục!`;
        } else {
          const nextUnit = data.next_unit || done + 1;
          els.inspectStatus.textContent = `📂 Tìm thấy phiên dịch cũ: đã dịch đủ ${done}/${data.total_units} ${unitLabel} (không thiếu mục nào ở giữa). Tiếp tục từ mục ${nextUnit}.`;
        }
        if (Array.isArray(data.selected_units) && data.selected_units.length > 0) {
          els.rangeModeSelect.value = "custom";
          if (els.customRangeInput) {
            els.customRangeInput.value = formatUnitRangesClient(data.selected_units);
          }
        }
        if (els.skipChaptersInput) {
          els.skipChaptersInput.value = Array.isArray(data.skipped_units) && data.skipped_units.length > 0
            ? formatUnitRangesClient(data.skipped_units)
            : "";
        }
        lastPreviewCompleted = -1; // force PDF reload when output card opens
      } else {
        els.inspectStatus.textContent = "Đã phân tích xong.";
        if (els.rangeModeSelect.value === "custom" && els.customRangeInput) {
          els.customRangeInput.value = "";
        }
        if (els.skipChaptersInput) {
          els.skipChaptersInput.value = "";
        }
      }
      if (els.modelPresetSelect && data.model_preset) {
        els.modelPresetSelect.value = data.model_preset;
      }
      if (els.filePolishSelect) {
        els.filePolishSelect.value = data.polish_mode || "";
      }
      if (els.sourceLangSelect && data.source_lang) {
        els.sourceLangSelect.value = data.source_lang;
      }
      setNotesBox(els.fileNotesDetails, els.fileCustomNotesInput, data.custom_notes || "");
      renderFileSummary({
        title: data.title,
        author: data.author,
        filename: data.filename,
        sourceLang: data.source_lang || "vi_convert",
        splitMode: data.split_mode,
        totalUnits: data.total_units,
        completedUnits: data.completed_units || 0,
        hasChapters: data.has_chapters,
        wordCount: data.word_count,
        approxTokenCount: data.approx_token_count,
        isInspect: true,
      });
      els.unitCountInput.max = String(data.total_units);
      if (parseInt(els.unitCountInput.value, 10) > data.total_units) {
        els.unitCountInput.value = String(data.total_units);
      }
      updateRangeUI();
      if (data.resumed) {
        // Show current progress card & output immediately from history
        const r = await fetch(`/api/jobs/${data.job_id}`);
        if (r.ok) {
          const d = await r.json();
          renderJobState(d);
          if (d.is_running) startPolling();
        }
      } else {
        els.progressCard.classList.add("hidden");
        els.outputCard.classList.add("hidden");
      }
      syncFileModelCapabilities();
      loadHistory();
    } catch (err) {
      els.inspectStatus.textContent = "";
      alert("Lỗi khi tải file: " + err.message);
    }
  });

  els.startBtn.addEventListener("click", () => startTranslation());
  els.resumeBtn.addEventListener("click", () => startTranslation());
  els.translateAllBtn.addEventListener("click", () => {
    els.rangeModeSelect.value = "all";
    updateRangeUI();
    startTranslation(activeTotalUnits);
  });

  els.pauseBtn.addEventListener("click", async () => {
    if (!activeJobId) return;
    els.pauseBtn.disabled = true;
    els.pauseBtn.textContent = "Đang tạm dừng...";
    els.statusBadge.textContent = "Đang tạm dừng...";
    els.statusBadge.className = "badge paused";
    els.statusMessage.textContent = "Đang gửi lệnh tạm dừng (sẽ lưu xong đoạn AI đang chạy rồi dừng)...";
    appendActivity("Đã bấm Tạm dừng...");

    try {
      const res = await fetch(`/api/jobs/${activeJobId}/pause`, { method: "POST" });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        alert(body.detail || "Không thể tạm dừng tác vụ.");
        els.pauseBtn.disabled = false;
        els.pauseBtn.textContent = "Tạm dừng";
      }
      await pollJob();
    } catch (err) {
      alert("Lỗi kết nối server khi tạm dừng: " + err.message);
      els.pauseBtn.disabled = false;
      els.pauseBtn.textContent = "Tạm dừng";
    }
  });

  async function handleResetJobProgress() {
    if (!activeJobId) return;
    if (!confirm("Bạn có chắc muốn xóa toàn bộ tiến độ đã dịch của truyện này trong CSDL để dịch lại từ đầu?")) {
      return;
    }
    const res = await fetch(`/api/jobs/${activeJobId}/reset`, { method: "POST" });
    if (!res.ok) {
      const body = await res.json().catch(() => ({}));
      alert(body.detail || "Không thể đặt lại tiến độ.");
      return;
    }
    lastPreviewCompleted = 0;
    manualPreviewLoaded = false;
    activeJobTokensPerSec = null;
    activeCompletedUnits = new Set();
    resetActivityLog(activeJobId);
    clearErrorBox();
    clearGapNotice();
    els.pdfPreviewFrame.removeAttribute("src");
    els.previewHint.textContent = "";
    els.outputCard.classList.add("hidden");
    els.startBtn.disabled = false;
    await pollJob();
    updateRangeUI();
    syncFileModelCapabilities();
    loadHistory();
  }

  els.resetBtn.addEventListener("click", handleResetJobProgress);
  if (els.clearProgressBtn) {
    els.clearProgressBtn.addEventListener("click", handleResetJobProgress);
  }

  els.refreshPreviewBtn.addEventListener("click", () => {
    if (activeJobId && !els.refreshPreviewBtn.disabled) {
      manualPreviewLoaded = true;
      refreshPdfPreview(activeJobId);
    }
  });

  if (els.tabBtnFile) els.tabBtnFile.addEventListener("click", () => switchTab("file"));
  if (els.tabBtnText) els.tabBtnText.addEventListener("click", () => switchTab("text"));
  if (els.tabBtnCover) els.tabBtnCover.addEventListener("click", () => switchTab("cover"));

  if (els.textSourceInput) {
    els.textSourceInput.addEventListener("input", () => {
      updateTextInputMetrics();
      saveTextStateToStorage();
    });
  }
  if (els.modelPresetSelect) {
    els.modelPresetSelect.addEventListener("change", syncFileModelCapabilities);
  }
  if (els.filePolishSelect) {
    els.filePolishSelect.addEventListener("change", syncFileModelCapabilities);
  }
  if (els.sourceLangSelect) {
    els.sourceLangSelect.addEventListener("change", syncFileModelCapabilities);
  }
  if (els.textModelPresetSelect) {
    els.textModelPresetSelect.addEventListener("change", () => {
      updateTextInputMetrics();
      saveTextStateToStorage();
    });
  }
  if (els.textPolishSelect) {
    els.textPolishSelect.addEventListener("change", () => {
      syncTextModelCapabilities();
      saveTextStateToStorage();
    });
  }
  if (els.textSourceLangSelect) {
    els.textSourceLangSelect.addEventListener("change", () => {
      updateTextInputMetrics();
      saveTextStateToStorage();
    });
  }
  if (els.textGenreSelect) {
    els.textGenreSelect.addEventListener("change", saveTextStateToStorage);
  }
  if (els.textFootnotesCheckbox) {
    els.textFootnotesCheckbox.addEventListener("change", () => {
      renderTextOutput();
      saveTextStateToStorage();
    });
  }
  if (els.fileCustomNotesInput) {
    els.fileCustomNotesInput.addEventListener("input", syncFileModelCapabilities);
  }
  if (els.textCustomNotesInput) {
    els.textCustomNotesInput.addEventListener("input", () => {
      syncTextModelCapabilities();
      saveTextStateToStorage();
    });
  }

  if (els.textClearBtn) {
    els.textClearBtn.addEventListener("click", () => {
      if (textTranslateAbortController) {
        textTranslateAbortController.abort();
      }
      if (els.textSourceInput) els.textSourceInput.value = "";
      textTranslationState = {
        translatedText: "",
        footnotesText: "",
        detectedSourceLang: "",
        chunksUsed: 0,
        elapsedSeconds: null,
        tokensPerSec: null,
      };
      stopTextElapsedTimer(null);
      showTextError("");
      updateTextInputMetrics();
      renderTextOutput();
      saveTextStateToStorage();
    });
  }

  if (els.textCancelBtn) {
    els.textCancelBtn.addEventListener("click", () => {
      if (textTranslateAbortController) {
        textTranslateAbortController.abort();
      }
    });
  }

  if (els.textTranslateBtn) {
    els.textTranslateBtn.addEventListener("click", async () => {
      if (!els.textSourceInput || textTranslateAbortController) return;
      const text = els.textSourceInput.value || "";
      const maxWords = Number(defaults.text_max_words || 5000);
      const { wordCount } = countWordsAndTokensClient(text);
      if (wordCount === 0 || wordCount > maxWords) return;

      showTextError("");
      if (els.textErrorBox) els.textErrorBox.dataset.limitError = "0";
      textTranslateAbortController = new AbortController();
      setTextTabLocked(true);
      els.textTranslateBtn.textContent = "Đang dịch...";
      if (els.textCancelBtn) els.textCancelBtn.classList.remove("hidden");
      if (els.textOutputMeta) els.textOutputMeta.textContent = "Đang gửi tới AI và xử lý bản dịch...";
      textTranslationState.tokensPerSec = null;
      const textStartMs = startTextElapsedTimer();

      const completedParts = [];
      let liveChunkText = "";
      let totalChunks = 1;
      let detectedLang = "";
      let streamFinished = false;
      let streamErrorMsg = "";
      let finalElapsedFromStream = null;

      function updateLiveOutputDisplay() {
        const segments = completedParts.slice();
        if (liveChunkText) segments.push(liveChunkText);
        const combined = segments.join("\n\n");
        if (els.textOutputContent) {
          if (combined.trim()) {
            els.textOutputContent.textContent = combined;
            els.textOutputContent.classList.remove("is-empty");
          } else {
            els.textOutputContent.textContent = "Bản dịch sẽ hiển thị tại đây...";
            els.textOutputContent.classList.add("is-empty");
          }
        }
        const hasAny = Boolean(combined.trim());
        textTranslationState.translatedText = combined;
        if (!textTranslateAbortController) {
          if (els.textCopyBtn) els.textCopyBtn.disabled = !hasAny;
          if (els.textDownloadBtn) els.textDownloadBtn.disabled = !hasAny;
        }
      }

      function refreshLiveTextSpeed(ev) {
        if (typeof ev.tokens_per_sec === "number" && Number.isFinite(ev.tokens_per_sec) && ev.tokens_per_sec > 0) {
          textTranslationState.tokensPerSec = ev.tokens_per_sec;
          if (els.textElapsedTime) {
            const secs = (Date.now() - textStartMs) / 1000;
            els.textElapsedTime.textContent = formatElapsedAndSpeed(secs, textTranslationState.tokensPerSec);
          }
        }
      }

      function handleStreamEvent(ev) {
        if (!ev || typeof ev !== "object") return;
        if (ev.type === "start") {
          completedParts.length = 0;
          liveChunkText = "";
          totalChunks = Number(ev.total_chunks || 1);
          detectedLang = ev.detected_source_lang || "";
          textTranslationState = {
            translatedText: "",
            footnotesText: "",
            detectedSourceLang: detectedLang,
            chunksUsed: totalChunks,
            elapsedSeconds: null,
            tokensPerSec: null,
          };
          if (els.textFootnotesContent) els.textFootnotesContent.textContent = "";
          if (els.textFootnotesWrap) els.textFootnotesWrap.classList.add("hidden");
          updateLiveOutputDisplay();
          if (els.textOutputMeta) {
            const langLabel = SOURCE_LANG_LABELS[detectedLang] || detectedLang || "";
            const parts = [];
            if (langLabel) parts.push(`Ngôn ngữ: ${langLabel}`);
            parts.push(totalChunks > 1 ? `Chia ${totalChunks} phần • Đang xử lý...` : "Đang dịch...");
            els.textOutputMeta.textContent = parts.join(" • ");
          }
        } else if (ev.type === "chunk_start" || ev.type === "chunk_reset") {
          liveChunkText = "";
          updateLiveOutputDisplay();
          if (els.textOutputMeta) {
            const langLabel = SOURCE_LANG_LABELS[detectedLang] || detectedLang || "";
            const idx = Number(ev.chunk_index || 1);
            const tot = Number(ev.total_chunks || totalChunks || 1);
            const prefix = langLabel ? `Ngôn ngữ: ${langLabel} • ` : "";
            els.textOutputMeta.textContent = tot > 1 ? `${prefix}Đang dịch phần ${idx}/${tot}...` : `${prefix}Đang dịch...`;
          }
        } else if (ev.type === "polish_start") {
          liveChunkText = "";
          refreshLiveTextSpeed(ev);
          if (els.textOutputMeta) {
            const langLabel = SOURCE_LANG_LABELS[detectedLang] || detectedLang || "";
            const idx = Number(ev.chunk_index || 1);
            const tot = Number(ev.total_chunks || totalChunks || 1);
            const prefix = langLabel ? `Ngôn ngữ: ${langLabel} • ` : "";
            els.textOutputMeta.textContent = tot > 1
              ? `${prefix}Đang nhuận sắc & chỉnh xưng hô phần ${idx}/${tot} (Pass 2)...`
              : `${prefix}Đang nhuận sắc & chỉnh xưng hô (Pass 2)...`;
          }
        } else if (ev.type === "delta") {
          liveChunkText += ev.text || "";
          refreshLiveTextSpeed(ev);
          updateLiveOutputDisplay();
        } else if (ev.type === "chunk_done") {
          if (ev.chunk_text) {
            completedParts.push(ev.chunk_text);
          }
          liveChunkText = "";
          refreshLiveTextSpeed(ev);
          if (typeof ev.footnotes_text === "string") {
            textTranslationState.footnotesText = ev.footnotes_text;
          }
          updateLiveOutputDisplay();
          if (els.textOutputMeta) {
            const langLabel = SOURCE_LANG_LABELS[detectedLang] || detectedLang || "";
            const idx = Number(ev.chunk_index || 1);
            const tot = Number(ev.total_chunks || totalChunks || 1);
            const prefix = langLabel ? `Ngôn ngữ: ${langLabel} • ` : "";
            els.textOutputMeta.textContent = tot > 1 ? `${prefix}Đã xong phần ${idx}/${tot}...` : `${prefix}Đang hoàn tất...`;
          }
        } else if (ev.type === "done") {
          streamFinished = true;
          const clientElapsedSecs = (Date.now() - textStartMs) / 1000;
          finalElapsedFromStream =
            typeof ev.elapsed_seconds === "number" ? ev.elapsed_seconds : clientElapsedSecs;
          const finalTps =
            typeof ev.tokens_per_sec === "number" && Number.isFinite(ev.tokens_per_sec) && ev.tokens_per_sec > 0
              ? ev.tokens_per_sec
              : textTranslationState.tokensPerSec;
          textTranslationState = {
            translatedText: ev.translated_text || "",
            footnotesText: ev.footnotes_text || "",
            detectedSourceLang: ev.detected_source_lang || detectedLang,
            chunksUsed: Number(ev.chunks_used || totalChunks || 1),
            elapsedSeconds: finalElapsedFromStream,
            tokensPerSec: finalTps,
          };
        } else if (ev.type === "error") {
          streamErrorMsg = ev.detail || "Không thể dịch văn bản.";
          finalElapsedFromStream = typeof ev.elapsed_seconds === "number" ? ev.elapsed_seconds : null;
        }
      }

      try {
        const res = await fetch("/api/translate-text/stream", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          signal: textTranslateAbortController.signal,
          body: JSON.stringify({
            text,
            model_preset: els.textModelPresetSelect ? els.textModelPresetSelect.value : "default",
            polish_mode: els.textPolishSelect ? els.textPolishSelect.value : "",
            source_lang: els.textSourceLangSelect ? els.textSourceLangSelect.value : "auto",
            genre: els.textGenreSelect ? els.textGenreSelect.value : "auto",
            include_footnotes: els.textFootnotesCheckbox ? els.textFootnotesCheckbox.checked : true,
            custom_notes: els.textCustomNotesInput ? els.textCustomNotesInput.value : "",
          }),
        });

        if (!res.ok) {
          const data = await res.json().catch(() => ({}));
          const clientElapsedSecs = (Date.now() - textStartMs) / 1000;
          stopTextElapsedTimer(clientElapsedSecs);
          showTextError(data.detail || "Không thể dịch văn bản.");
          if (els.textOutputMeta) els.textOutputMeta.textContent = "";
          return;
        }

        if (!res.body || !res.body.getReader) {
          const fallbackText = await res.text();
          fallbackText.split("\n").forEach((line) => {
            const trimmed = line.trim();
            if (trimmed) handleStreamEvent(JSON.parse(trimmed));
          });
        } else {
          const reader = res.body.getReader();
          const decoder = new TextDecoder("utf-8");
          let buffer = "";
          while (true) {
            const { value, done } = await reader.read();
            if (done) break;
            buffer += decoder.decode(value, { stream: true });
            const lines = buffer.split("\n");
            buffer = lines.pop() || "";
            for (const line of lines) {
              const trimmed = line.trim();
              if (!trimmed) continue;
              handleStreamEvent(JSON.parse(trimmed));
            }
          }
          buffer += decoder.decode();
          if (buffer.trim()) {
            handleStreamEvent(JSON.parse(buffer.trim()));
          }
        }

        const clientElapsedSecs = (Date.now() - textStartMs) / 1000;
        const resolvedElapsed = finalElapsedFromStream !== null ? finalElapsedFromStream : clientElapsedSecs;

        if (streamErrorMsg) {
          stopTextElapsedTimer(resolvedElapsed);
          showTextError(streamErrorMsg);
          if (els.textOutputMeta) els.textOutputMeta.textContent = "";
          return;
        }

        if (streamFinished) {
          textTranslateAbortController = null;
          stopTextElapsedTimer(resolvedElapsed);
          renderTextOutput();
          saveTextStateToStorage();
        } else {
          stopTextElapsedTimer(resolvedElapsed);
        }
      } catch (err) {
        const clientElapsedSecs = (Date.now() - textStartMs) / 1000;
        textTranslateAbortController = null;
        stopTextElapsedTimer(clientElapsedSecs);
        if (err && err.name === "AbortError") {
          if (els.textOutputMeta) els.textOutputMeta.textContent = "Đã hủy yêu cầu dịch.";
          saveTextStateToStorage();
        } else {
          showTextError("Lỗi kết nối server: " + (err ? err.message : String(err)));
          if (els.textOutputMeta) els.textOutputMeta.textContent = "";
        }
      } finally {
        textTranslateAbortController = null;
        setTextTabLocked(false);
        const hasTranslated = Boolean((textTranslationState.translatedText || "").trim());
        if (els.textCopyBtn) els.textCopyBtn.disabled = !hasTranslated;
        if (els.textDownloadBtn) els.textDownloadBtn.disabled = !hasTranslated;
        els.textTranslateBtn.textContent = "Dịch văn bản";
        if (els.textCancelBtn) els.textCancelBtn.classList.add("hidden");
        updateTextInputMetrics();
      }
    });
  }

  if (els.textCopyBtn) {
    els.textCopyBtn.addEventListener("click", async () => {
      const content = getTextCopyPayload();
      if (!content) return;
      try {
        if (navigator.clipboard && navigator.clipboard.writeText) {
          await navigator.clipboard.writeText(content);
        } else {
          const ta = document.createElement("textarea");
          ta.value = content;
          document.body.appendChild(ta);
          ta.select();
          document.execCommand("copy");
          document.body.removeChild(ta);
        }
        els.textCopyBtn.textContent = "Đã sao chép!";
        setTimeout(() => {
          els.textCopyBtn.textContent = "Sao chép";
        }, 1800);
      } catch (err) {
        alert("Không thể sao chép vào clipboard: " + err.message);
      }
    });
  }

  if (els.textDownloadBtn) {
    els.textDownloadBtn.addEventListener("click", () => {
      const content = getTextCopyPayload();
      if (!content) return;
      const blob = new Blob([content], { type: "text/plain;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = "ban-dich-van-ban.txt";
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
      setTimeout(() => URL.revokeObjectURL(url), 1000);
    });
  }

  // ---- Tab 3: Thêm bìa sách ----
  let coverBookFile = null;
  let coverImageFile = null;
  let coverPreviewObjectUrl = null;
  let coverBusy = false;

  function formatBytesCompact(bytes) {
    if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
  }

  function setCoverError(message) {
    if (!els.coverErrorBox) return;
    if (message) {
      els.coverErrorBox.textContent = message;
      els.coverErrorBox.classList.remove("hidden");
    } else {
      els.coverErrorBox.textContent = "";
      els.coverErrorBox.classList.add("hidden");
    }
  }

  function setCoverStatus(message) {
    if (els.coverStatusBox) {
      els.coverStatusBox.textContent = message || "";
    }
  }

  function syncCoverControls() {
    const canApply = Boolean(coverBookFile && coverImageFile && !coverBusy);
    if (els.applyCoverBtn) els.applyCoverBtn.disabled = !canApply;
    if (els.coverBookInput) els.coverBookInput.disabled = coverBusy;
    if (els.coverImageInput) els.coverImageInput.disabled = coverBusy;
    if (els.coverPdfFitSelect) els.coverPdfFitSelect.disabled = coverBusy;
    if (els.coverClearBtn) els.coverClearBtn.disabled = coverBusy;
  }

  function clearCoverPreviewUrl() {
    if (coverPreviewObjectUrl) {
      URL.revokeObjectURL(coverPreviewObjectUrl);
      coverPreviewObjectUrl = null;
    }
  }

  function resetCoverExistingPreview(placeholderText = "Chưa chọn file sách") {
    if (els.coverExistingTitle) els.coverExistingTitle.textContent = "Trang đầu / Bìa hiện tại";
    if (els.coverExistingMeta) els.coverExistingMeta.textContent = "";
    if (els.coverExistingFrame) {
      els.coverExistingFrame.classList.add("is-empty");
      els.coverExistingFrame.innerHTML = "";
      const span = document.createElement("span");
      span.className = "muted";
      span.textContent = placeholderText;
      els.coverExistingFrame.appendChild(span);
    }
    if (els.coverStackBadge) {
      els.coverStackBadge.textContent = "";
      els.coverStackBadge.classList.add("hidden");
    }
  }

  function parseDownloadFilename(contentDisposition, fallbackName) {
    if (!contentDisposition) return fallbackName;
    const utf8Match = contentDisposition.match(/filename\*\s*=\s*UTF-8''([^;]+)/i);
    if (utf8Match && utf8Match[1]) {
      try {
        return decodeURIComponent(utf8Match[1].trim());
      } catch (_) {}
    }
    const basicMatch = contentDisposition.match(/filename\s*=\s*"?([^";]+)"?/i);
    if (basicMatch && basicMatch[1]) return basicMatch[1].trim();
    return fallbackName;
  }

  if (els.coverBookInput) {
    els.coverBookInput.addEventListener("change", async () => {
      const file = els.coverBookInput.files && els.coverBookInput.files[0];
      coverBookFile = null;
      setCoverError("");
      setCoverStatus("");
      resetCoverExistingPreview();
      if (els.coverPdfFitField) els.coverPdfFitField.classList.add("hidden");
      syncCoverControls();
      if (!file) return;

      const lowerName = (file.name || "").toLowerCase();
      if (!lowerName.endsWith(".pdf") && !lowerName.endsWith(".epub") && !lowerName.endsWith(".docx")) {
        setCoverError(
          "Định dạng này chưa được hỗ trợ thêm bìa trực tiếp. Hỗ trợ: PDF, EPUB, DOCX."
        );
        return;
      }

      if (els.coverPdfFitField && lowerName.endsWith(".pdf")) {
        els.coverPdfFitField.classList.remove("hidden");
      }

      coverBusy = true;
      syncCoverControls();
      setCoverStatus("Đang kiểm tra file sách và tải ảnh xem trước...");

      try {
        const fd = new FormData();
        fd.append("file", file);
        const res = await fetch("/api/cover/inspect", { method: "POST", body: fd });
        const payload = await res.json().catch(() => ({}));
        if (!res.ok) {
          throw new Error(payload.detail || "Không thể đọc file sách.");
        }
        coverBookFile = file;
        if (els.coverExistingTitle) {
          els.coverExistingTitle.textContent = payload.preview_label || "Trang đầu / Bìa hiện tại";
        }
        if (els.coverExistingMeta) {
          const fmt = String(payload.format || "").toUpperCase();
          const unitLabel = fmt === "PDF" ? "trang" : fmt === "EPUB" ? "mục" : "đoạn";
          els.coverExistingMeta.textContent = `${fmt} • ${payload.page_count || 0} ${unitLabel} • ${formatBytesCompact(file.size)}`;
        }
        if (els.coverExistingFrame) {
          els.coverExistingFrame.innerHTML = "";
          if (payload.existing_preview_data_url) {
            const img = document.createElement("img");
            img.src = payload.existing_preview_data_url;
            img.alt = "Bìa/Trang đầu hiện tại";
            els.coverExistingFrame.classList.remove("is-empty");
            els.coverExistingFrame.appendChild(img);
          } else {
            els.coverExistingFrame.classList.add("is-empty");
            const span = document.createElement("span");
            span.className = "muted";
            span.textContent = "Chưa có ảnh xem trước bìa cũ (sẽ chèn bìa mới lên Trang 1)";
            els.coverExistingFrame.appendChild(span);
          }
        }
        if (els.coverStackBadge) {
          els.coverStackBadge.textContent = payload.has_existing_cover
            ? "Đã phát hiện bìa/ảnh cũ — bìa mới sẽ chồng lên Trang 1, bìa cũ giữ nguyên ở Trang 2."
            : "Bìa mới sẽ được thêm làm Trang 1 và đặt làm thumbnail chính của sách.";
          els.coverStackBadge.classList.remove("hidden");
        }
        setCoverStatus(`Đã tải "${file.name}". Chọn ảnh bìa mới để tiếp tục.`);
      } catch (err) {
        coverBookFile = null;
        if (els.coverPdfFitField) els.coverPdfFitField.classList.add("hidden");
        setCoverError(err.message || "Không thể kiểm tra file sách.");
        setCoverStatus("");
      } finally {
        coverBusy = false;
        syncCoverControls();
      }
    });
  }

  if (els.coverImageInput) {
    els.coverImageInput.addEventListener("change", () => {
      const file = els.coverImageInput.files && els.coverImageInput.files[0];
      clearCoverPreviewUrl();
      coverImageFile = null;
      setCoverError("");
      if (els.coverNewMeta) els.coverNewMeta.textContent = "";
      if (els.coverNewFrame) {
        els.coverNewFrame.classList.add("is-empty");
        els.coverNewFrame.innerHTML = "";
      }
      if (!file) {
        if (els.coverNewFrame) {
          const span = document.createElement("span");
          span.className = "muted";
          span.textContent = "Chưa chọn ảnh bìa";
          els.coverNewFrame.appendChild(span);
        }
        syncCoverControls();
        return;
      }

      const lowerName = (file.name || "").toLowerCase();
      if (
        !lowerName.endsWith(".png") &&
        !lowerName.endsWith(".jpg") &&
        !lowerName.endsWith(".jpeg") &&
        !lowerName.endsWith(".webp")
      ) {
        setCoverError("Định dạng ảnh chưa được hỗ trợ. Hỗ trợ: PNG, JPG, JPEG, WEBP.");
        syncCoverControls();
        return;
      }

      coverImageFile = file;
      coverPreviewObjectUrl = URL.createObjectURL(file);
      const img = document.createElement("img");
      img.src = coverPreviewObjectUrl;
      img.alt = "Xem trước ảnh bìa mới";
      img.onload = () => {
        if (els.coverNewMeta) {
          els.coverNewMeta.textContent = `${img.naturalWidth}×${img.naturalHeight} px • ${formatBytesCompact(file.size)}`;
        }
      };
      if (els.coverNewFrame) {
        els.coverNewFrame.classList.remove("is-empty");
        els.coverNewFrame.appendChild(img);
      }
      syncCoverControls();
    });
  }

  function convertWebpFileToPng(file) {
    return new Promise((resolve, reject) => {
      const objUrl = URL.createObjectURL(file);
      const img = new Image();
      img.onload = () => {
        try {
          const canvas = document.createElement("canvas");
          canvas.width = img.naturalWidth || img.width;
          canvas.height = img.naturalHeight || img.height;
          const ctx = canvas.getContext("2d");
          if (!ctx) throw new Error("Không thể khởi tạo canvas chuyển đổi .webp.");
          ctx.drawImage(img, 0, 0);
          canvas.toBlob(
            (blob) => {
              URL.revokeObjectURL(objUrl);
              if (!blob) {
                reject(new Error("Không thể chuyển đổi ảnh .webp sang .png."));
                return;
              }
              const stem = file.name.replace(/\.webp$/i, "") || "cover";
              resolve(new File([blob], `${stem}.png`, { type: "image/png" }));
            },
            "image/png"
          );
        } catch (err) {
          URL.revokeObjectURL(objUrl);
          reject(err);
        }
      };
      img.onerror = () => {
        URL.revokeObjectURL(objUrl);
        reject(new Error("Không thể đọc ảnh .webp (file bị hỏng)."));
      };
      img.src = objUrl;
    });
  }

  if (els.applyCoverBtn) {
    els.applyCoverBtn.addEventListener("click", async () => {
      if (!coverBookFile || !coverImageFile || coverBusy) return;
      setCoverError("");
      coverBusy = true;
      syncCoverControls();
      const origLabel = els.applyCoverBtn.textContent;
      els.applyCoverBtn.textContent = "Đang gắn bìa...";
      setCoverStatus("Đang chèn bìa mới lên Trang 1 và giữ nguyên bìa cũ...");

      try {
        let uploadCoverFile = coverImageFile;
        if (/\.webp$/i.test(coverImageFile.name || "") || coverImageFile.type === "image/webp") {
          setCoverStatus("Đang chuyển ảnh .webp sang .png để tương thích mọi trình đọc...");
          uploadCoverFile = await convertWebpFileToPng(coverImageFile);
        }
        const fd = new FormData();
        fd.append("file", coverBookFile);
        fd.append("cover", uploadCoverFile);
        fd.append("pdf_fit", (els.coverPdfFitSelect && els.coverPdfFitSelect.value) || "match_image");

        const res = await fetch("/api/cover/apply", { method: "POST", body: fd });
        if (!res.ok) {
          const payload = await res.json().catch(() => ({}));
          throw new Error(payload.detail || "Không thể thêm bìa sách.");
        }

        const blob = await res.blob();
        const dotIdx = coverBookFile.name.lastIndexOf(".");
        const stem = dotIdx > 0 ? coverBookFile.name.slice(0, dotIdx) : coverBookFile.name;
        const ext = dotIdx > 0 ? coverBookFile.name.slice(dotIdx) : ".pdf";
        const fallbackName = `${stem}_bia${ext}`;
        const downloadName = parseDownloadFilename(
          res.headers.get("content-disposition"),
          fallbackName
        );

        const url = URL.createObjectURL(blob);
        const link = document.createElement("a");
        link.href = url;
        link.download = downloadName;
        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);
        setTimeout(() => URL.revokeObjectURL(url), 1500);

        setCoverStatus(`✓ Hoàn tất! Đã tải xuống "${downloadName}" (${formatBytesCompact(blob.size)}).`);
      } catch (err) {
        setCoverError(err.message || "Không thể thêm bìa sách.");
        setCoverStatus("");
      } finally {
        coverBusy = false;
        els.applyCoverBtn.textContent = origLabel;
        syncCoverControls();
      }
    });
  }

  if (els.coverClearBtn) {
    els.coverClearBtn.addEventListener("click", () => {
      if (coverBusy) return;
      clearCoverPreviewUrl();
      coverBookFile = null;
      coverImageFile = null;
      if (els.coverBookInput) els.coverBookInput.value = "";
      if (els.coverImageInput) els.coverImageInput.value = "";
      if (els.coverPdfFitField) els.coverPdfFitField.classList.add("hidden");
      if (els.coverNewMeta) els.coverNewMeta.textContent = "";
      if (els.coverNewFrame) {
        els.coverNewFrame.classList.add("is-empty");
        els.coverNewFrame.innerHTML = "";
        const span = document.createElement("span");
        span.className = "muted";
        span.textContent = "Chưa chọn ảnh bìa";
        els.coverNewFrame.appendChild(span);
      }
      resetCoverExistingPreview();
      setCoverError("");
      setCoverStatus("");
      syncCoverControls();
    });
  }

  init();
})();
