// Uploads read in the background: scanned PDFs big enough that Tesseract takes
// minutes (GET /v1/ingest/jobs). The upload returns at once; this keeps an eye
// on the job, shows its progress in the Library, and says when it is ready.

const ACTIVE = new Set(["queued", "running"]);
const SECONDS_PER_PAGE = 1.1;   // measured: 1,214 scanned pages in 22 min, 6 at a time
const POLL_MS = 3000;

const count = (n) => Number(n || 0).toLocaleString("en-US");

export function minutesFor(pages) {
  const min = Math.round((pages * SECONDS_PER_PAGE) / 60);
  return min < 1 ? "under a minute" : min === 1 ? "about a minute" : `about ${min} minutes`;
}

export function uploadLine(job) {
  const total = count(job.pages_total);
  switch (job.status) {
    case "queued": return `Waiting to start · ${total} scanned pages`;
    case "running":
      return job.pages_done ? `Reading page ${count(job.pages_done)} of ${total}`
        : `Starting to read ${total} pages`;
    case "done": return job.kind === "chat" ? "Ready: the chat is open in your list" : "Saved to the library";
    case "cancelled": return "Cancelled";
    case "failed": return `Failed: ${job.error || "unknown error"}`;
    default: return job.status;
  }
}

export function startedText(job) {
  const where = job.kind === "chat" ? "The chat opens when it's ready." : "It will appear in the library when it's ready.";
  return `Reading ${count(job.pages_total)} scanned pages of “${job.filename}” in the background (${minutesFor(job.pages_total)}). ${where}`;
}

export function initUploads({ $, el, api, toast, toastAction, onLibraryChanged, onChatsChanged, openConversation }) {
  const seen = new Map();   // job id → last status seen in this tab
  let jobs = [], timer = null;

  function render() {
    const host = $("#libraryJobs");
    if (!host) return;
    const shown = jobs.filter((j) => ACTIVE.has(j.status) || seen.get(j.id) === "failed");
    host.replaceChildren(...shown.map((j) => {
      const pct = j.pages_total ? Math.min(100, Math.round((100 * (j.pages_done || 0)) / j.pages_total)) : 0;
      return el("div", { class: `upload-job ${j.status}` }, [
        el("div", { class: "upload-job-head" }, [
          el("span", { class: "upload-job-name", title: j.filename }, [j.filename]),
          ACTIVE.has(j.status)
            ? el("button", { class: "ghost-btn upload-job-cancel", type: "button", onclick: () => cancel(j) }, ["Cancel"])
            : null,
        ].filter(Boolean)),
        el("div", { class: "upload-job-line" }, [uploadLine(j)]),
        ACTIVE.has(j.status)
          ? el("div", { class: "upload-job-bar" }, [el("span", { style: `width:${pct}%` })])
          : null,
      ].filter(Boolean));
    }));
    host.hidden = shown.length === 0;
  }

  function announce(job) {
    if (job.status === "done" && job.kind === "chat") {
      toastAction(`“${job.filename}” is ready`, "Open chat",
        () => openConversation(job.result?.conversation_id), "success", 15000);
      onChatsChanged();
    } else if (job.status === "done") {
      toast(`Saved “${job.filename}” to the library`, "success", 6000);
      onLibraryChanged();
    } else if (job.status === "failed") {
      toast(`Couldn't read “${job.filename}”: ${job.error || "unknown error"}`, "error", 8000);
    }
  }

  async function refresh() {
    try {
      jobs = (await api.ingestJobs()).jobs || [];
    } catch {
      return;   // keep the last view; the next poll tries again
    }
    for (const j of jobs) {
      const before = seen.get(j.id);
      if (before && ACTIVE.has(before) && !ACTIVE.has(j.status)) announce(j);
      if (before || ACTIVE.has(j.status)) seen.set(j.id, j.status);
    }
    render();
    clearTimeout(timer);
    timer = jobs.some((j) => ACTIVE.has(j.status)) ? setTimeout(refresh, POLL_MS) : null;
  }

  async function cancel(job) {
    try {
      await api.cancelIngestJob(job.id);
      seen.set(job.id, "cancelled");
      toast(`Stopped reading “${job.filename}”`, "info");
    } catch (e) {
      toast(`Couldn't cancel: ${e.message}`, "error", 5000);
    }
    refresh();
  }

  function started(job) {
    seen.set(job.id, job.status);
    toast(startedText(job), "info", 9000);
    refresh();
  }

  return { refresh, started, render };
}
