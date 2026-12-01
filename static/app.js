(() => {
  const els = {
    fileInput: document.getElementById("fileInput"),
    inspectStatus: document.getElementById("inspectStatus"),
    fileSummary: document.getElementById("fileSummary"),
    bookTitle: document.getElementById("bookTitle"),
    splitInfo: document.getElementById("splitInfo"),
    genreSelect: document.getElementById("genreSelect"),
    rangeModeSelect: document.getElementById("rangeModeSelect"),
    unitCountField: document.getElementById("unitCountField"),
    unitCountLabel: document.getElementById("unitCountLabel"),
    unitCountInput: document.getElementById("unitCountInput"),
    footnotesCheckbox: document.getElementById("footnotesCheckbox"),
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
  };

  let defaults = {
    genres: [],
  };
  const AUTO_PREVIEW_MAX_CHAPTERS = 20;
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
          genre: els.genreSelect.value,
          include_footnotes: els.footnotesCheckbox.checked,
          target_units: targetUnits,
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
            els.bookTitle.textContent = d.job.title;
            els.splitInfo.textContent = `${SPLIT_MODE_LABELS[d.job.split_mode] || d.job.split_mode} • ${d.job.total_units} mục`;
            els.fileSummary.classList.remove("hidden");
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

  async function init() {
    const res = await fetch("/api/defaults");
    if (res.ok) {
      defaults = await res.json();
      (defaults.genres || []).forEach((g) => {
        const opt = document.createElement("option");
        opt.value = g.id;
        opt.textContent = g.label;
        els.genreSelect.appendChild(opt);
      });
    }
    updateRangeUI();
    loadHistory();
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
      els.bookTitle.textContent = data.title + (data.author ? ` — ${data.author}` : "");
      els.splitInfo.textContent = `${SPLIT_MODE_LABELS[data.split_mode] || data.split_mode} • Phát hiện ${data.total_units} ${unitLabel}`;
      els.fileSummary.classList.remove("hidden");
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

  init();
})();
