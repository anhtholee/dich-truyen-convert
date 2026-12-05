(() => {
  const els = {
    appContainer: document.getElementById("appContainer"),
    tabBtnFile: document.getElementById("tabBtnFile"),
    tabBtnText: document.getElementById("tabBtnText"),
    fileTabPanel: document.getElementById("fileTabPanel"),
    textTabPanel: document.getElementById("textTabPanel"),
    fileInput: document.getElementById("fileInput"),
    inspectStatus: document.getElementById("inspectStatus"),
    fileSummary: document.getElementById("fileSummary"),
    bookTitle: document.getElementById("bookTitle"),
    fileNameMeta: document.getElementById("fileNameMeta"),
    fileStats: document.getElementById("fileStats"),
    splitInfo: document.getElementById("splitInfo"),
    sourceLangSelect: document.getElementById("sourceLangSelect"),
    genreSelect: document.getElementById("genreSelect"),
    rangeModeSelect: document.getElementById("rangeModeSelect"),
    unitCountField: document.getElementById("unitCountField"),
    unitCountLabel: document.getElementById("unitCountLabel"),
    unitCountInput: document.getElementById("unitCountInput"),
    footnotesCheckbox: document.getElementById("footnotesCheckbox"),
    fileNotesDetails: document.getElementById("fileNotesDetails"),
    fileCustomNotesInput: document.getElementById("fileCustomNotesInput"),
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
    textSourceLangSelect: document.getElementById("textSourceLangSelect"),
    textGenreSelect: document.getElementById("textGenreSelect"),
    textFootnotesCheckbox: document.getElementById("textFootnotesCheckbox"),
    textNotesDetails: document.getElementById("textNotesDetails"),
    textCustomNotesInput: document.getElementById("textCustomNotesInput"),
    textClearBtn: document.getElementById("textClearBtn"),
    textSourceInput: document.getElementById("textSourceInput"),
    textErrorBox: document.getElementById("textErrorBox"),
    textLiveCounter: document.getElementById("textLiveCounter"),
    textCancelBtn: document.getElementById("textCancelBtn"),
    textTranslateBtn: document.getElementById("textTranslateBtn"),
    textCopyBtn: document.getElementById("textCopyBtn"),
    textDownloadBtn: document.getElementById("textDownloadBtn"),
    textOutputMeta: document.getElementById("textOutputMeta"),
    textOutputContent: document.getElementById("textOutputContent"),
    textFootnotesWrap: document.getElementById("textFootnotesWrap"),
    textFootnotesContent: document.getElementById("textFootnotesContent"),
  };

  let defaults = {
    source_languages: [],
    genres: [],
    text_max_words: 5000,
  };
  const AUTO_PREVIEW_MAX_CHAPTERS = 20;
  const TAB_STORAGE_KEY = "dich_truyen_active_tab";
  const TEXT_STATE_STORAGE_KEY = "dich_truyen_text_state";
  const CJK_CHAR_RE = /[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]/g;
  const CJK_TEST_RE = /[\u4e00-\u9fff\u3400-\u4dbf\uf900-\ufaff]/;
  let textTranslateAbortController = null;
  let textTranslationState = {
    translatedText: "",
    footnotesText: "",
    detectedSourceLang: "",
    chunksUsed: 0,
  };
  let activeJobId = null;
  let activeTotalUnits = 0;
  let activeHasChapters = true;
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
    els.splitInfo.textContent = isInspect
      ? `${SPLIT_MODE_LABELS[splitMode] || splitMode} • Phát hiện ${totalUnits} ${unitLabel}`
      : `${SPLIT_MODE_LABELS[splitMode] || splitMode} • ${totalUnits} mục`;
    els.fileSummary.classList.remove("hidden");
  }

  function updateRangeUI() {
    const isPartial = els.rangeModeSelect.value === "partial";
    els.unitCountField.classList.toggle("hidden", !isPartial);
    els.unitCountLabel.textContent = activeHasChapters ? "Số chương đầu muốn dịch" : "Số đoạn (chunk) đầu muốn dịch";
  }

  function formatDuration(seconds) {
    if (seconds < 60) return `${Math.round(seconds)}s`;
    const m = Math.floor(seconds / 60), s = Math.round(seconds % 60);
    if (m < 60) return `${m}m ${s}s`;
    const h = Math.floor(m / 60);
    return `${h}h ${m % 60}m ${s}s`;
  }

  function startElapsedTimer(startedAtIso) {
    if (elapsedTimer) clearInterval(elapsedTimer);
    const start = startedAtIso ? new Date(startedAtIso) : new Date();
    const el = document.getElementById("elapsedTime");
    function tick() {
      const secs = (Date.now() - start.getTime()) / 1000;
      if (el) el.textContent = `Đã qua: ${formatDuration(secs)}`;
    }
    tick();
    elapsedTimer = setInterval(tick, 1000);
  }

  function stopElapsedTimer(startedAtIso, finishedAtIso) {
    if (elapsedTimer) { clearInterval(elapsedTimer); elapsedTimer = null; }
    const el = document.getElementById("elapsedTime");
    if (!el) return;
    if (startedAtIso && finishedAtIso) {
      const secs = (new Date(finishedAtIso) - new Date(startedAtIso)) / 1000;
      el.textContent = `Thời gian dịch: ${formatDuration(secs)}`;
    } else if (startedAtIso) {
      const secs = (Date.now() - new Date(startedAtIso).getTime()) / 1000;
      el.textContent = `Đã qua: ${formatDuration(secs)}`;
    } else {
      el.textContent = "";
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

    els.progressCard.classList.remove("hidden");
    const target = Math.max(1, job.target_units);
    const done = job.completed_units || 0;
    const pct = Math.min(100, Math.round((done / target) * 100));

    els.progressFill.style.width = `${pct}%`;
    els.progressPercent.textContent = `${pct}%`;
    els.unitCounter.textContent = `${done} / ${target} (Tổng: ${job.total_units})`;
    const clock = formatClockTime(job.updated_at);
    els.lastUpdated.textContent = clock ? `Cập nhật: ${clock}` : "";

    // Trust live thread state (is_running) so an orphaned DB 'running' row does not spin forever
    const running = Boolean(is_running);
    const orphanedRunning = !running && job.status === "running";
    const displayStatus = orphanedRunning ? "paused" : job.status;
    const statusText = orphanedRunning
      ? "Luồng dịch không còn chạy (máy chủ có thể đã dừng). Bấm 'Tiếp tục dịch' để chạy tiếp."
      : (job.status_message || "");

    els.statusMessage.textContent = statusText;
    if (running) {
      startElapsedTimer(job.started_at || null);
    } else {
      stopElapsedTimer(job.started_at || null, job.finished_at || null);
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

    const gaps = (data.audit && data.audit.missing_in_between) || [];
    if (gaps.length > 0 && els.gapNotice) {
      els.gapNotice.textContent = `Phát hiện ${gaps.length} mục bị thiếu hoặc dịch chưa đạt ở giữa (mục ${formatGapSummary(gaps)}). Khi chạy tiếp, hệ thống sẽ tự động dịch bù các mục này trước.`;
      els.gapNotice.classList.remove("hidden");
    } else {
      clearGapNotice();
    }

    const isPausing = running && (job.status_message || "").startsWith("Đang tạm dừng");
    els.startBtn.disabled = running || !activeJobId;
    els.pauseBtn.classList.toggle("hidden", !running);
    els.pauseBtn.disabled = isPausing;
    els.pauseBtn.textContent = isPausing ? "Đang tạm dừng..." : "Tạm dừng";
    const canResume = !running && (job.status === "paused" || job.status === "failed" || done < target);
    els.resumeBtn.classList.toggle("hidden", !canResume);
    const hasRemaining = !running && target < job.total_units;
    els.translateAllBtn.classList.toggle("hidden", !hasRemaining);
    const canReset = !running && (done > 0 || job.status === "paused" || job.status === "failed" || job.status === "completed");
    els.resetBtn.classList.toggle("hidden", !canReset);

    els.refreshPreviewBtn.disabled = running;
    if (done > 0) {
      els.outputCard.classList.remove("hidden");
      updateDownloadLinks(job.id);
      if (running) {
        els.pdfPreviewWrap.classList.add("hidden");
        els.pdfPreviewFrame.removeAttribute("src");
        els.previewHint.textContent =
          "Xem trước PDF tạm tắt khi đang dịch (bạn vẫn có thể tải file hoặc xem trước sau khi tạm dừng/hoàn thành).";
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

    if (!running && pollTimer) {
      clearInterval(pollTimer);
      pollTimer = null;
      loadHistory();
    }
  }

  async function pollJob() {
    if (!activeJobId) return;
    try {
      const fetchOpts =
        typeof AbortSignal !== "undefined" && typeof AbortSignal.timeout === "function"
          ? { signal: AbortSignal.timeout(8000) }
          : {};
      const res = await fetch(`/api/jobs/${activeJobId}`, fetchOpts);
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
    }
  }

  function startPolling() {
    consecutivePollFailures = 0;
    if (pollTimer) clearInterval(pollTimer);
    pollJob();
    pollTimer = setInterval(pollJob, 1500);
  }

  async function startTranslation(overrideTargetUnits = null) {
    if (!activeJobId) return;
    const isPartial = els.rangeModeSelect.value === "partial";
    let targetUnits = activeTotalUnits;
    if (overrideTargetUnits !== null) {
      targetUnits = overrideTargetUnits;
    } else if (isPartial) {
      targetUnits = Math.max(1, parseInt(els.unitCountInput.value || "1", 10));
    }

    clearErrorBox();
    els.progressCard.classList.remove("hidden");
    els.statusBadge.textContent = "Đang khởi động";
    els.statusBadge.className = "badge running";
    els.statusMessage.textContent = "Đang gửi yêu cầu dịch tới máy chủ...";
    appendActivity("Bắt đầu / tiếp tục phiên dịch...");

    els.startBtn.disabled = true;
    els.refreshPreviewBtn.disabled = true;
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
          source_lang: els.sourceLangSelect ? els.sourceLangSelect.value : "auto",
          genre: els.genreSelect.value,
          include_footnotes: els.footnotesCheckbox.checked,
          target_units: targetUnits,
          custom_notes: els.fileCustomNotesInput ? els.fileCustomNotesInput.value : "",
        }),
      });
      const body = await res.json();
      if (!res.ok) {
        alert(body.detail || "Không thể bắt đầu dịch.");
        els.startBtn.disabled = false;
        await pollJob();
        return;
      }
      lastPreviewCompleted = 0;
      startPolling();
    } catch (err) {
      alert("Lỗi kết nối server: " + err.message);
      els.startBtn.disabled = false;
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
        metaEl.textContent = ` (${j.completed_units}/${j.target_units} - ${STATUS_LABELS[j.status] || j.status})`;
        left.appendChild(titleEl);
        left.appendChild(metaEl);

        const actions = document.createElement("div");
        actions.className = "history-actions";

        const openBtn = document.createElement("button");
        openBtn.type = "button";
        openBtn.className = "btn btn-small btn-outline";
        openBtn.textContent = "Mở";
        openBtn.onclick = async () => {
          lastPreviewCompleted = -1;
          const r = await fetch(`/api/jobs/${j.id}`);
          if (r.ok) {
            const d = await r.json();
            if (els.sourceLangSelect && d.job.source_lang) {
              els.sourceLangSelect.value = d.job.source_lang;
            }
            setNotesBox(els.fileNotesDetails, els.fileCustomNotesInput, d.job.custom_notes || "");
            renderFileSummary({
              title: d.job.title,
              author: d.job.author,
              filename: d.job.filename,
              sourceLang: d.job.source_lang || "vi_convert",
              splitMode: d.job.split_mode,
              totalUnits: d.job.total_units,
              hasChapters: d.job.has_chapters,
              wordCount: d.job.word_count,
              approxTokenCount: d.job.approx_token_count,
              isInspect: false,
            });
            els.startBtn.disabled = false;
            renderJobState(d);
            if (d.is_running) startPolling();
          }
        };

        const dismissBtn = document.createElement("button");
        dismissBtn.type = "button";
        dismissBtn.className = "btn btn-small btn-outline btn-icon-close";
        dismissBtn.textContent = "×";
        dismissBtn.title = "Xóa khỏi danh sách gần đây (dữ liệu đã dịch vẫn được lưu trong CSDL)";
        dismissBtn.setAttribute("aria-label", `Xóa ${j.title} khỏi danh sách gần đây`);
        dismissBtn.onclick = async () => {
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
    const isText = tabName === "text";
    if (els.tabBtnFile) {
      els.tabBtnFile.classList.toggle("active", !isText);
      els.tabBtnFile.setAttribute("aria-selected", String(!isText));
    }
    if (els.tabBtnText) {
      els.tabBtnText.classList.toggle("active", isText);
      els.tabBtnText.setAttribute("aria-selected", String(isText));
    }
    if (els.fileTabPanel) els.fileTabPanel.classList.toggle("hidden", isText);
    if (els.textTabPanel) els.textTabPanel.classList.toggle("hidden", !isText);
    if (els.appContainer) els.appContainer.classList.toggle("wide-mode", isText);
    try {
      localStorage.setItem(TAB_STORAGE_KEY, isText ? "text" : "file");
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
        text: els.textSourceInput ? els.textSourceInput.value : "",
        sourceLang: els.textSourceLangSelect ? els.textSourceLangSelect.value : "auto",
        genre: els.textGenreSelect ? els.textGenreSelect.value : "auto",
        includeFootnotes: els.textFootnotesCheckbox ? els.textFootnotesCheckbox.checked : true,
        customNotes: els.textCustomNotesInput ? els.textCustomNotesInput.value : "",
        translatedText: textTranslationState.translatedText || "",
        footnotesText: textTranslationState.footnotesText || "",
        detectedSourceLang: textTranslationState.detectedSourceLang || "",
        chunksUsed: textTranslationState.chunksUsed || 0,
      };
      localStorage.setItem(TEXT_STATE_STORAGE_KEY, JSON.stringify(payload));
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

    if (els.textTranslateBtn && !textTranslateAbortController) {
      els.textTranslateBtn.disabled = wordCount === 0 || overLimit;
    }
  }

  function restoreTextStateFromStorage() {
    try {
      const raw = localStorage.getItem(TEXT_STATE_STORAGE_KEY);
      if (!raw) return;
      const saved = JSON.parse(raw);
      if (!saved || typeof saved !== "object") return;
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
      };
    } catch (_) {}
  }

  async function init() {
    const res = await fetch("/api/defaults");
    if (res.ok) {
      defaults = await res.json();
      populateSelectOptions(els.sourceLangSelect, defaults.source_languages);
      populateSelectOptions(els.genreSelect, defaults.genres);
      populateSelectOptions(els.textSourceLangSelect, defaults.source_languages);
      populateSelectOptions(els.textGenreSelect, defaults.genres);
    }
    restoreTextStateFromStorage();
    updateTextInputMetrics();
    renderTextOutput();
    updateRangeUI();
    loadHistory();

    let initialTab = "file";
    try {
      if (localStorage.getItem(TAB_STORAGE_KEY) === "text") {
        initialTab = "text";
      }
    } catch (_) {}
    switchTab(initialTab);
  }

  els.rangeModeSelect.addEventListener("change", updateRangeUI);

  els.fileInput.addEventListener("change", async () => {
    const file = els.fileInput.files[0];
    if (!file) return;
    els.inspectStatus.textContent = "Đang đọc và phân tích cấu trúc truyện...";
    els.startBtn.disabled = true;
    els.fileSummary.classList.add("hidden");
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
        lastPreviewCompleted = -1; // force PDF reload when output card opens
      } else {
        els.inspectStatus.textContent = "Đã phân tích xong.";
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
      els.startBtn.disabled = false;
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

  els.resetBtn.addEventListener("click", async () => {
    if (!activeJobId) return;
    if (!confirm("Bạn có chắc muốn xóa toàn bộ tiến độ đã dịch của truyện này để dịch lại từ đầu?")) {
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
    resetActivityLog(activeJobId);
    clearErrorBox();
    clearGapNotice();
    els.pdfPreviewFrame.removeAttribute("src");
    els.previewHint.textContent = "";
    els.outputCard.classList.add("hidden");
    els.startBtn.disabled = false;
    await pollJob();
    loadHistory();
  });

  els.refreshPreviewBtn.addEventListener("click", () => {
    if (activeJobId && !els.refreshPreviewBtn.disabled) {
      manualPreviewLoaded = true;
      refreshPdfPreview(activeJobId);
    }
  });

  if (els.tabBtnFile) els.tabBtnFile.addEventListener("click", () => switchTab("file"));
  if (els.tabBtnText) els.tabBtnText.addEventListener("click", () => switchTab("text"));

  if (els.textSourceInput) {
    els.textSourceInput.addEventListener("input", () => {
      updateTextInputMetrics();
      saveTextStateToStorage();
    });
  }
  if (els.textSourceLangSelect) {
    els.textSourceLangSelect.addEventListener("change", saveTextStateToStorage);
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
  if (els.textCustomNotesInput) {
    els.textCustomNotesInput.addEventListener("input", saveTextStateToStorage);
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
      };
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
      els.textTranslateBtn.disabled = true;
      els.textTranslateBtn.textContent = "Đang dịch...";
      if (els.textCancelBtn) els.textCancelBtn.classList.remove("hidden");
      if (els.textOutputMeta) els.textOutputMeta.textContent = "Đang gửi tới AI và xử lý bản dịch...";

      try {
        const res = await fetch("/api/translate-text", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          signal: textTranslateAbortController.signal,
          body: JSON.stringify({
            text,
            source_lang: els.textSourceLangSelect ? els.textSourceLangSelect.value : "auto",
            genre: els.textGenreSelect ? els.textGenreSelect.value : "auto",
            include_footnotes: els.textFootnotesCheckbox ? els.textFootnotesCheckbox.checked : true,
            custom_notes: els.textCustomNotesInput ? els.textCustomNotesInput.value : "",
          }),
        });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
          showTextError(data.detail || "Không thể dịch văn bản.");
          if (els.textOutputMeta) els.textOutputMeta.textContent = "";
          return;
        }
        textTranslationState = {
          translatedText: data.translated_text || "",
          footnotesText: data.footnotes_text || "",
          detectedSourceLang: data.detected_source_lang || "",
          chunksUsed: Number(data.chunks_used || 1),
        };
        renderTextOutput();
        saveTextStateToStorage();
      } catch (err) {
        if (err && err.name === "AbortError") {
          if (els.textOutputMeta) els.textOutputMeta.textContent = "Đã hủy yêu cầu dịch.";
        } else {
          showTextError("Lỗi kết nối server: " + (err ? err.message : String(err)));
          if (els.textOutputMeta) els.textOutputMeta.textContent = "";
        }
      } finally {
        textTranslateAbortController = null;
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

  init();
})();
