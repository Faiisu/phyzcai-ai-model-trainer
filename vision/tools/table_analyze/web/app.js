/* Thin frontend client for Dining Table Analysis (PHYZRA-15).
 * Displays data and labels owned by the backend API (/api/overview, /api/timeline).
 */

const state = {
  overview: null,
  frames: [],
  activeFrameIdx: -1,
};

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined && text !== null) node.textContent = String(text);
  return node;
}

function showError(msg) {
  const banner = document.getElementById("error-banner");
  banner.textContent = msg;
  banner.hidden = false;
}

function hideError() {
  const banner = document.getElementById("error-banner");
  banner.hidden = true;
}

function currentRoute() {
  return window.location.pathname === "/metrics" ? "/metrics" : "/";
}

function setActiveRoute(route, push = false) {
  if (push && window.location.pathname !== route) {
    window.history.pushState({}, "", route);
  }
  document.getElementById("view-demo").hidden = route !== "/";
  document.getElementById("view-metrics").hidden = route !== "/metrics";
  document.querySelectorAll(".nav-link").forEach((a) => {
    a.classList.toggle("active", a.dataset.route === route);
  });
}

function renderFrame(frame) {
  if (!frame || frame.frame_idx === state.activeFrameIdx) return;
  state.activeFrameIdx = frame.frame_idx;

  document.getElementById("frame-timestamp").textContent = frame.t_formatted;
  document.getElementById("frame-index").textContent = `Frame ${frame.frame_idx}`;

  const c = frame.counts;
  const kpiHost = document.getElementById("live-kpis");
  kpiHost.replaceChildren();
  const kpis = [
    ["Occupied tables", `${c.occupied_tables} / ${c.total_tables}`, "tone-info"],
    ["Dirty (needs clearing)", `${c.free_dirty_tables}`, "tone-danger"],
    ["Free & clean", `${c.free_clean_tables}`, "tone-success"],
    ["Seated diners", `${c.seated_diners}`, ""],
    ["Passing persons (ignored)", `${c.passing_persons}`, "tone-warn"],
    ["Total turnovers", `${c.total_turnovers}`, ""],
  ];
  for (const [label, val, tone] of kpis) {
    const row = el("div", "kpi-row");
    row.append(el("dt", "", label), el("dd", tone, val));
    kpiHost.append(row);
  }

  const grid = document.getElementById("live-tables");
  grid.replaceChildren();
  for (const t of frame.tables) {
    const card = el("article", "table-card");
    const top = el("div", "table-card-top");
    const left = el("div");
    left.append(el("div", "table-id", t.table_id), el("div", "table-zone", t.table_name));
    const badge = el("span", `state-badge tone-${t.state_tone}`, t.state_label);
    top.append(left, badge);

    const stats = el("div", "table-stats");
    const cells = [
      ["Seated", t.people_count],
      ["Tableware", t.tableware_count],
      ["Turnovers", t.turnovers],
    ];
    for (const [lbl, val] of cells) {
      const cell = el("div", "stat-cell");
      cell.append(el("span", "stat-label", lbl), el("span", "stat-val", val));
      stats.append(cell);
    }
    card.append(top, stats);
    grid.append(card);
  }
}

function findNearestFrame(tSec) {
  const frames = state.frames;
  if (!frames.length) return null;
  let lo = 0;
  let hi = frames.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (frames[mid].t_s < tSec) lo = mid + 1;
    else hi = mid;
  }
  if (lo > 0 && Math.abs(frames[lo - 1].t_s - tSec) < Math.abs(frames[lo].t_s - tSec)) {
    return frames[lo - 1];
  }
  return frames[lo];
}

function renderOverview(ov) {
  document.getElementById("ticket-id").textContent = ov.ticket;
  document.getElementById("page-title").textContent = ov.title;

  document.getElementById("demo-subtitle").textContent =
    `Camera: ${ov.camera_id} · ${ov.video.resolution} · ${ov.video.fps} fps · ${ov.video.processed_frames} analyzed frames`;
  document.getElementById("tables-caption").textContent =
    `${ov.summary.total_tables} calibrated table ROIs`;

  // Stream selector
  const select = document.getElementById("video-select");
  const video = document.getElementById("demo-video");
  select.replaceChildren();
  for (const v of ov.videos) {
    const opt = el("option", "", v.label);
    opt.value = v.url;
    select.append(opt);
  }
  if (ov.poster_url) {
    video.poster = ov.poster_url;
  }
  if (ov.videos.length > 0) {
    video.src = ov.videos[0].url;
  }
  select.addEventListener("change", () => {
    const wasPlaying = !video.paused;
    const t = video.currentTime;
    video.src = select.value;
    video.addEventListener(
      "loadedmetadata",
      () => {
        video.currentTime = Math.min(t, video.duration || t);
        if (wasPlaying) video.play().catch(() => {});
      },
      { once: true }
    );
  });

  const syncFromVideo = () => {
    const f = findNearestFrame(video.currentTime || 0);
    if (f) renderFrame(f);
  };
  video.addEventListener("timeupdate", syncFromVideo);
  video.addEventListener("seeked", syncFromVideo);

  // Metrics page
  const evalData = ov.evaluation;
  const featureHost = document.getElementById("feature-cards");
  featureHost.replaceChildren();
  const maeByTable = new Map();
  if (evalData) {
    document.getElementById("metrics-subtitle").textContent =
      `Dataset: ${evalData.dataset} (${evalData.observations} table-frame observations)`;
    for (const f of evalData.features) {
      const card = el("article", "feature-card");
      card.append(
        el("div", "feature-name", f.name),
        el("div", "feature-value", f.primary_metric),
        el("div", "feature-label", f.primary_label),
        el("div", "feature-details", f.details)
      );
      featureHost.append(card);
    }
    for (const row of evalData.per_table_mae) {
      maeByTable.set(row.table_id, row.mae);
    }
  }

  const tbody = document.getElementById("summary-tbody");
  tbody.replaceChildren();
  for (const t of ov.summary.tables) {
    const tr = el("tr");
    const badge = el("span", `state-badge tone-${t.final_state_tone}`, t.final_state_label);
    const tdState = el("td");
    tdState.append(badge);
    const maeVal = maeByTable.has(t.table_id) ? maeByTable.get(t.table_id).toFixed(3) : "—";
    tr.append(
      el("td", "", t.table_id),
      el("td", "muted", t.table_name),
      tdState,
      el("td", "num", t.avg_people_count.toFixed(2)),
      el("td", "num", t.peak_people_count),
      el("td", "num", maeVal),
      el("td", "num", t.turnovers)
    );
    tbody.append(tr);
  }

  const rtHost = document.getElementById("runtime-list");
  rtHost.replaceChildren();
  const rtRows = [
    ["Model", ov.model_label],
    ["Execution Providers", ov.runtime.providers.join(", ") || "—"],
    ["Effective Throughput", `${ov.runtime.effective_fps} FPS`],
    ["Total Wall Time", `${ov.runtime.wall_seconds} s`],
    ["ONNX Median Latency", `${ov.runtime.ort_median_ms} ms`],
    ["ONNX P95 Latency", `${ov.runtime.ort_p95_ms} ms`],
    ["ONNX Inference Calls", `${ov.runtime.ort_calls}`],
    ["Video Resolution", ov.video.resolution],
  ];
  for (const [k, v] of rtRows) {
    const row = el("div", "meta-row");
    row.append(el("dt", "", k), el("dd", "", v));
    rtHost.append(row);
  }
}

async function init() {
  document.querySelectorAll(".nav-link").forEach((a) => {
    a.addEventListener("click", (ev) => {
      ev.preventDefault();
      setActiveRoute(a.dataset.route, true);
    });
  });
  window.addEventListener("popstate", () => setActiveRoute(currentRoute(), false));
  setActiveRoute(currentRoute(), false);

  try {
    const [ovResp, tlResp] = await Promise.all([
      fetch("/api/overview"),
      fetch("/api/timeline"),
    ]);
    if (!ovResp.ok || !tlResp.ok) {
      throw new Error(`Backend API returned HTTP ${ovResp.status} / ${tlResp.status}`);
    }
    hideError();
    state.overview = await ovResp.json();
    const tl = await tlResp.json();
    state.frames = tl.frames || [];
    renderOverview(state.overview);
    if (state.frames.length > 0) {
      renderFrame(state.frames[0]);
    }
  } catch (err) {
    showError(`Failed to load analysis results from backend: ${err.message}`);
  }
}

window.addEventListener("DOMContentLoaded", init);
