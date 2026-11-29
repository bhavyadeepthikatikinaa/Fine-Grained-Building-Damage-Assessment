/* =====================================================================
   Hearthlight front-end (vanilla JS, no build step).

   • uploads an image to /api/analyze
   • replays the *real* analysis result as a step-by-step simulation on a canvas
     (scan → people/objects → tile features → damage → uncertainty)
   • lets you search / reopen every saved analysis from the local SQLite archive
   ===================================================================== */
(() => {
  "use strict";

  // ------------------------------------------------------------------ constants
  const CLASS_NAMES = ["No damage", "Minor", "Major", "Destroyed"];
  const CLASS_RGB = ["110,155,110", "233,180,76", "224,123,57", "178,58,72"];
  const CLASS_HEX = ["#6E9B6E", "#E9B44C", "#E07B39", "#B23A48"];
  const UNC_RGB = "112,58,168";
  const HUMAN_COLOR = "#12A594";
  const RISK_COLOR = "#D6324A";
  const OBJECT_COLOR = "#3B6FD4";
  const FONT = "Nunito, 'Segoe UI', system-ui, sans-serif";

  const STEP_DEFS = [
    { title: "Prepare the image", detail: "Decode, orient and normalise the photo." },
    { title: "Find people & objects", detail: "A deep-learning detector scans for humans and things." },
    { title: "Read tile features", detail: "Edges, cracks, roughness, orientation disorder, contrast, voids." },
    { title: "Score damage", detail: "Weighted cues → severity; k-means steadies neighbouring tiles." },
    { title: "Measure uncertainty", detail: "Monte-Carlo augmentations → spread and entropy per tile." },
    { title: "Compile the report", detail: "Join detections to tiles and summarise the scene." },
  ];
  const PHASE_TEXT = [
    "Normalising the photo…",
    "Detecting people & objects…",
    "Reading edges, cracks & texture in every tile…",
    "Scoring damage tile by tile…",
    "Stress-testing with Monte-Carlo augmentations…",
    "Compiling the report…",
  ];

  // ------------------------------------------------------------------ helpers
  const $ = (s, el = document) => el.querySelector(s);
  const $$ = (s, el = document) => Array.from(el.querySelectorAll(s));
  const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));
  const ease = (t) => t * t * (3 - 2 * t);
  const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
  const pct = (v) => `${Math.round(v * 100)}%`;
  const sevColor = (d) => (d < 0.15 ? CLASS_HEX[0] : d < 0.3 ? CLASS_HEX[1] : d < 0.5 ? CLASS_HEX[2] : CLASS_HEX[3]);

  let toastTimer = null;
  function toast(msg) {
    const el = $("#toast");
    el.textContent = msg;
    el.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => (el.hidden = true), 3600);
  }

  // ------------------------------------------------------------------ state + DOM
  const state = {
    current: null,        // {id?, title, imageUrl, result, ...}
    layer: "damage",      // damage | uncertainty | none
    showDet: true,
    showGrid: false,
    opacity: 0.7,
    playing: false,
    tl: null,
    raf: 0,
    startTs: null,
    phase: -1,
    focusTile: null,
    focusDet: null,
    view: { w: 0, h: 0, dpr: 1 },
  };

  const els = {
    landing: $("#landing"), workspace: $("#workspace"), dropzone: $("#dropzone"), fileInput: $("#fileInput"),
    img: $("#stageImg"), canvas: $("#overlay"), frame: $("#frame"), scan: $("#scanline"),
    badge: $("#phaseBadge"), phaseText: $("#phaseText"), tip: $("#tooltip"),
    title: $("#stageTitle"), meta: $("#stageMeta"), steps: $("#steps"), totalMs: $("#totalMs"),
    report: $("#report"), legend: $("#legend"), detCard: $("#detCard"), detList: $("#detList"), detCount: $("#detCount"),
    btnReplay: $("#btnReplay"), btnExport: $("#btnExport"), btnNew: $("#btnNew"), btnSkip: $("#btnSkip"),
  };
  const ctx = els.canvas.getContext("2d");

  // ------------------------------------------------------------------ views
  function showView(name) {
    $$(".view").forEach((v) => v.classList.toggle("active", v.id === `view-${name}`));
    $$(".nav-btn").forEach((b) => b.classList.toggle("active", b.dataset.view === name));
    if (name === "archive") loadArchive();
    if (name === "analyze" && state.current?.result) requestAnimationFrame(sizeCanvas);
  }
  $$(".nav-btn").forEach((b) => b.addEventListener("click", () => showView(b.dataset.view)));

  // ------------------------------------------------------------------ engine status
  async function refreshStatus() {
    try {
      const s = await (await fetch("/api/status")).json();
      const pill = $("#enginePill");
      pill.classList.toggle("warming", !s.ready);
      pill.classList.toggle("fallback", s.ready && /HOG/.test(s.backend));
      $("#engineText").textContent = s.ready ? s.backend : "Loading detector…";
      $("#archiveCount").textContent = s.stored;
      if (!s.ready) setTimeout(refreshStatus, 1800);
    } catch {
      setTimeout(refreshStatus, 3000);
    }
  }

  // ------------------------------------------------------------------ upload
  els.dropzone.addEventListener("keydown", (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); els.fileInput.click(); } });
  els.fileInput.addEventListener("change", () => { if (els.fileInput.files[0]) handleFile(els.fileInput.files[0]); });
  ["dragenter", "dragover"].forEach((ev) => window.addEventListener(ev, (e) => { e.preventDefault(); els.dropzone.classList.add("drag"); }));
  ["dragleave", "drop"].forEach((ev) => window.addEventListener(ev, (e) => { e.preventDefault(); els.dropzone.classList.remove("drag"); }));
  window.addEventListener("drop", (e) => {
    const f = e.dataTransfer?.files?.[0];
    if (f) { showView("analyze"); handleFile(f); }
  });
  els.btnNew.addEventListener("click", () => { cancelAnim(); stopWaiting(); state.current = null; els.workspace.hidden = true; els.landing.hidden = false; els.fileInput.value = ""; });

  async function handleFile(file) {
    if (!/^image\//.test(file.type) && !/\.(jpe?g|png|webp|bmp|tiff?)$/i.test(file.name)) {
      toast("Please choose an image file (JPG, PNG, WEBP…).");
      return;
    }
    cancelAnim();
    const url = URL.createObjectURL(file);
    state.current = { title: file.name.replace(/\.[^.]+$/, ""), imageUrl: url, result: null };
    state.focusTile = state.focusDet = null;
    showWorkspace(state.current, null);
    await setImage(url);
    startWaiting();

    const body = new FormData();
    body.append("image", file);
    try {
      const minWait = new Promise((r) => setTimeout(r, 1300));
      const [resp] = await Promise.all([fetch("/api/analyze", { method: "POST", body }), minWait]);
      const data = await resp.json();
      if (!resp.ok) throw new Error(data.error || "Analysis failed.");
      stopWaiting();
      state.current = { ...data, imageUrl: url };
      showWorkspace(state.current, data.result);
      renderDetections();
      playSimulation();
      refreshStatus();
    } catch (err) {
      stopWaiting();
      toast(err.message || "Something went wrong.");
      els.btnNew.click();
    }
  }

  function showWorkspace(rec, result) {
    els.landing.hidden = true;
    els.workspace.hidden = false;
    els.title.textContent = rec.title || "Scene";
    els.meta.textContent = result
      ? `${rec.created_at ? "Analysed " + rec.created_at + " · " : ""}${result.meta.width}×${result.meta.height}px · ${result.meta.backend}`
      : "Uploading and analysing…";
    els.report.hidden = true;
    els.detCard.hidden = true;
    els.btnReplay.disabled = els.btnExport.disabled = !result;
    renderSteps(result?.steps);
    setSteps(result ? 6 : 1);
    els.totalMs.textContent = result ? `${(result.meta.total_ms / 1000).toFixed(1)} s total` : "";
    renderLegend();
  }

  async function setImage(url) {
    els.img.src = url;
    try { await els.img.decode(); } catch { await new Promise((r) => (els.img.complete ? r() : (els.img.onload = r))); }
    sizeCanvas();
  }

  function startWaiting() {
    els.scan.hidden = false;
    els.scan.classList.add("looping");
    els.badge.hidden = false;
    els.btnSkip.hidden = true;
    els.phaseText.textContent = "Uploading & analysing…";
    ctx.clearRect(0, 0, state.view.w, state.view.h);
  }
  function stopWaiting() {
    els.scan.classList.remove("looping");
    els.scan.hidden = true;
    els.badge.hidden = true;
    els.btnSkip.hidden = false;
  }

  // ------------------------------------------------------------------ steps panel
  function renderSteps(details) {
    els.steps.innerHTML = STEP_DEFS.map((s, i) => `
      <li class="step pending" data-i="${i}">
        <span class="step-dot"><span class="step-num">${i + 1}</span><svg class="step-check ic"><use href="#i-check"/></svg></span>
        <div class="step-body"><strong>${esc(s.title)}</strong><p>${esc(details?.[i]?.detail || s.detail)}</p><em class="step-ms"></em></div>
      </li>`).join("");
  }
  function setSteps(active) {
    const steps = state.current?.result?.steps;
    $$(".step", els.steps).forEach((li, i) => {
      li.classList.toggle("done", i < active);
      li.classList.toggle("active", i === active);
      li.classList.toggle("pending", i > active);
      $(".step-ms", li).textContent = i < active && steps ? `${steps[i].ms} ms` : "";
    });
  }

  // ------------------------------------------------------------------ canvas sizing
  function sizeCanvas() {
    const r = els.img.getBoundingClientRect();
    if (!r.width) return;
    const dpr = window.devicePixelRatio || 1;
    els.canvas.width = Math.round(r.width * dpr);
    els.canvas.height = Math.round(r.height * dpr);
    state.view = { w: r.width, h: r.height, dpr };
    redraw();
  }
  new ResizeObserver(() => { if (!els.workspace.hidden) sizeCanvas(); }).observe(els.frame);
  window.addEventListener("resize", () => { if (!els.workspace.hidden) sizeCanvas(); });

  function redraw() {
    if (state.playing) return;
    paintOnScreen(Infinity);
  }
  function paintOnScreen(t) {
    const { w, h, dpr } = state.view;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    paint(ctx, w, h, t);
  }

  // ------------------------------------------------------------------ simulation timeline
  function buildTimeline(res) {
    const dets = res.detections
      .map((d) => ({ id: d.id, x: (d.box[0] + d.box[2]) / 2, y: (d.box[1] + d.box[3]) / 2 }))
      .sort((a, b) => a.y - b.y);
    const prep = [0, 800];
    const sweep = clamp(dets.length * 230, 1300, 3200);
    const d0 = prep[1];
    let last = d0 - 200;
    const reveals = dets.map((o) => {
      const t = Math.max(d0 + o.y * sweep, last + 110);
      last = t;
      return { t, x: o.x, y: o.y, id: o.id };
    });
    const detEnd = Math.max(d0 + sweep, last + 450);
    const grid = [detEnd, detEnd + 1200];
    const damage = [grid[1], grid[1] + 1400];
    const unc = [damage[1], damage[1] + 1300];
    const revealById = {};
    reveals.forEach((r) => (revealById[r.id] = r.t));
    return { prep, sweep, detect: [d0, detEnd], reveals, revealById, grid, damage, unc, end: unc[1] + 350 };
  }

  function phaseAt(t) {
    const tl = state.tl;
    if (t < tl.prep[1]) return 0;
    if (t < tl.detect[1]) return 1;
    if (t < tl.grid[1]) return 2;
    if (t < tl.damage[1]) return 3;
    if (t < tl.unc[1]) return 4;
    return 5;
  }

  function playSimulation() {
    const rec = state.current;
    if (!rec?.result) return;
    cancelAnim();
    setLayer("damage", false);
    state.tl = buildTimeline(rec.result);
    state.playing = true;
    state.startTs = null;
    state.phase = -1;
    els.report.hidden = true;
    els.btnReplay.disabled = els.btnExport.disabled = true;
    els.badge.hidden = false;
    els.btnSkip.hidden = false;
    hideTip();
    state.raf = requestAnimationFrame(tick);
  }

  function tick(ts) {
    if (state.startTs === null) state.startTs = ts;
    const t = ts - state.startTs;
    if (t >= state.tl.end) return finishAnimation();
    const ph = phaseAt(t);
    if (ph !== state.phase) {
      state.phase = ph;
      els.phaseText.textContent = PHASE_TEXT[ph];
      setSteps(ph);
    }
    // scanline follows the detection sweep
    const tl = state.tl;
    if (ph === 1) {
      els.scan.hidden = false;
      els.scan.style.top = `${clamp((t - tl.detect[0]) / tl.sweep) * 100}%`;
    } else {
      els.scan.hidden = true;
    }
    paintOnScreen(t);
    state.raf = requestAnimationFrame(tick);
  }

  function cancelAnim() {
    cancelAnimationFrame(state.raf);
    state.playing = false;
    els.scan.hidden = true;
    els.badge.hidden = true;
  }

  function finishAnimation() {
    cancelAnim();
    setSteps(6);
    els.btnReplay.disabled = els.btnExport.disabled = false;
    renderReport(state.current);
    els.report.hidden = false;
    renderLegend();
    redraw();
  }
  els.btnSkip.addEventListener("click", () => { if (state.playing) finishAnimation(); });
  els.btnReplay.addEventListener("click", playSimulation);

  // ------------------------------------------------------------------ painting
  function roundRectPath(c, x, y, w, h, r) {
    c.beginPath();
    if (c.roundRect) c.roundRect(x, y, w, h, r);
    else c.rect(x, y, w, h);
  }

  function paint(c, W, H, t, keepBackground = false) {
    if (!keepBackground) c.clearRect(0, 0, W, H);
    const rec = state.current;
    if (!rec?.result || !W) return;
    const res = rec.result;
    const T = res.tiles;
    const { rows, cols } = res.grid;
    const S = clamp(W / 900, 0.8, 2.6);
    const uncFlag = res.summary.unc_threshold ?? 0.6;
    const anim = t !== Infinity;
    const tl = state.tl;
    const diag = (r, col) => (r / rows + col / cols) / 2;
    const cell = (r, col) => {
      const x0 = Math.floor((col * W) / cols), x1 = Math.ceil(((col + 1) * W) / cols);
      const y0 = Math.floor((r * H) / rows), y1 = Math.ceil(((r + 1) * H) / rows);
      return [x0, y0, x1 - x0, y1 - y0];
    };

    // -- normalise flash (phase 0)
    if (anim && t < tl.prep[1]) {
      c.fillStyle = `rgba(255,244,228,${0.4 * (1 - t / tl.prep[1])})`;
      c.fillRect(0, 0, W, H);
    }

    // -- which tile layers are visible, and how strongly?
    let dmgAlpha = () => 0, uncAlpha = () => 0;
    if (anim) {
      const g0 = tl.damage[0], gd = tl.damage[1] - tl.damage[0];
      let k = 0; // uncertainty crossfade
      if (t >= tl.unc[0] && t <= tl.unc[1]) {
        const u = (t - tl.unc[0]) / (tl.unc[1] - tl.unc[0]);
        k = ease(u < 0.25 ? u / 0.25 : u > 0.8 ? (1 - u) / 0.2 : 1);
      }
      dmgAlpha = (r, col) => clamp((t - (g0 + diag(r, col) * gd * 0.7)) / 350) * state.opacity * (1 - 0.92 * k);
      uncAlpha = () => k * Math.max(state.opacity, 0.75);
    } else if (state.layer === "damage") {
      dmgAlpha = () => state.opacity;
    } else if (state.layer === "uncertainty") {
      uncAlpha = () => state.opacity;
    }

    for (let r = 0; r < rows; r++) {
      for (let col = 0; col < cols; col++) {
        if (!T.built[r][col]) continue;
        const [x, y, w, h] = cell(r, col);
        const da = dmgAlpha(r, col);
        if (da > 0.004) {
          c.fillStyle = `rgba(${CLASS_RGB[T.cls[r][col]]},${da})`;
          roundRectPath(c, x + 0.6, y + 0.6, w - 1.2, h - 1.2, 3 * S);
          c.fill();
        }
        const ua = uncAlpha(r, col);
        if (ua > 0.004) {
          const u = T.unc[r][col];
          c.fillStyle = `rgba(${UNC_RGB},${ua * (0.1 + 0.72 * u)})`;
          c.fillRect(x, y, w, h);
          if (u >= uncFlag) {
            c.save();
            c.beginPath(); c.rect(x, y, w, h); c.clip();
            c.strokeStyle = `rgba(255,255,255,${0.8 * ua})`;
            c.lineWidth = 1.4 * S;
            c.beginPath();
            for (let d = -h; d < w; d += 7 * S) { c.moveTo(x + d, y + h); c.lineTo(x + d + h, y); }
            c.stroke();
            c.restore();
          }
        }
      }
    }

    // -- feature-reading wave (phase 2): outlines + a brief flash per tile
    if (anim && t >= tl.grid[0]) {
      const gd = tl.grid[1] - tl.grid[0];
      c.lineWidth = 1 * S;
      for (let r = 0; r < rows; r++) {
        for (let col = 0; col < cols; col++) {
          const since = t - (tl.grid[0] + diag(r, col) * gd * 0.65);
          if (since <= 0) continue;
          const [x, y, w, h] = cell(r, col);
          const flash = 1 - clamp(since / 520);
          if (flash > 0.01) { c.fillStyle = `rgba(255,236,190,${0.34 * flash})`; c.fillRect(x, y, w, h); }
          c.strokeStyle = `rgba(255,255,255,${0.5 * clamp(since / 250)})`;
          c.strokeRect(x + 0.5, y + 0.5, w - 1, h - 1);
        }
      }
    } else if (!anim && state.showGrid) {
      c.strokeStyle = "rgba(255,255,255,0.5)";
      c.lineWidth = 1 * S;
      c.beginPath();
      for (let col = 1; col < cols; col++) { const x = Math.round((col * W) / cols) + 0.5; c.moveTo(x, 0); c.lineTo(x, H); }
      for (let r = 1; r < rows; r++) { const y = Math.round((r * H) / rows) + 0.5; c.moveTo(0, y); c.lineTo(W, y); }
      c.stroke();
    }

    // -- detections
    const showDet = anim ? true : state.showDet;
    if (showDet) {
      res.detections.forEach((d) => {
        let k = 1;
        if (anim) {
          const rt = tl.revealById[d.id];
          if (rt === undefined || t < rt) return;
          k = ease(clamp((t - rt) / 260));
        }
        drawBox(c, d, W, H, S, k, state.focusDet === d.id);
      });
    }

    // -- the reticle that "points" at each detection while the scan sweeps
    if (anim && tl.reveals.length && t >= tl.detect[0] && t <= tl.detect[1] + 250) {
      let k = -1;
      tl.reveals.forEach((p, i) => { if (p.t <= t) k = i; });
      let px = 0.5, py = clamp((t - tl.detect[0]) / tl.sweep) * 0.15;
      if (k >= 0) {
        const prev = k > 0 ? tl.reveals[k - 1] : { x: 0.5, y: 0 };
        const p = ease(clamp((t - tl.reveals[k].t) / 300));
        px = prev.x + (tl.reveals[k].x - prev.x) * p;
        py = prev.y + (tl.reveals[k].y - prev.y) * p;
      }
      const fade = t > tl.detect[1] ? 1 - (t - tl.detect[1]) / 250 : 1;
      drawReticle(c, px * W, py * H, S, fade, t);
    }

    // -- focused tile (from the "worth a look" list)
    if (state.focusTile && !anim) {
      const [x, y, w, h] = cell(state.focusTile.r, state.focusTile.c);
      c.save();
      c.lineWidth = 4 * S; c.strokeStyle = "rgba(46,33,24,.85)"; c.strokeRect(x + 1, y + 1, w - 2, h - 2);
      c.lineWidth = 2 * S; c.strokeStyle = "#fff"; c.setLineDash([6 * S, 4 * S]); c.strokeRect(x + 1, y + 1, w - 2, h - 2);
      c.restore();
    }
  }

  function drawBox(c, d, W, H, S, k, focus) {
    const x1 = d.box[0] * W, y1 = d.box[1] * H, x2 = d.box[2] * W, y2 = d.box[3] * H;
    const risk = d.at_risk;
    const col = risk ? RISK_COLOR : d.kind === "human" ? HUMAN_COLOR : OBJECT_COLOR;
    const grow = (1 - k) * 10 * S;
    const x = x1 - grow, y = y1 - grow, w = x2 - x1 + grow * 2, h = y2 - y1 + grow * 2;
    const L = Math.max(5, Math.min(14 * S, w / 3, h / 3));

    c.save();
    c.globalAlpha = k;
    c.fillStyle = col + (focus ? "44" : "22");
    c.fillRect(x, y, w, h);
    c.lineJoin = "round"; c.lineCap = "round";
    const brackets = () => {
      c.beginPath();
      c.moveTo(x, y + L); c.lineTo(x, y); c.lineTo(x + L, y);
      c.moveTo(x + w - L, y); c.lineTo(x + w, y); c.lineTo(x + w, y + L);
      c.moveTo(x + w, y + h - L); c.lineTo(x + w, y + h); c.lineTo(x + w - L, y + h);
      c.moveTo(x + L, y + h); c.lineTo(x, y + h); c.lineTo(x, y + h - L);
      c.stroke();
    };
    c.strokeStyle = "rgba(20,12,6,.55)"; c.lineWidth = (focus ? 5.5 : 4.5) * S; brackets();
    c.strokeStyle = col; c.lineWidth = (focus ? 3.4 : 2.4) * S; brackets();
    c.lineWidth = 1 * S; c.strokeStyle = col + "aa"; c.strokeRect(x, y, w, h);

    // label pill
    const label = `${d.label} ${Math.round(d.conf * 100)}%${risk ? " · at risk" : ""}`;
    const fs = Math.round(11 * S);
    c.font = `800 ${fs}px ${FONT}`;
    const tw = c.measureText(label).width;
    const ph = fs + 8 * S, pw = tw + 14 * S;
    let px = x, py = y - ph - 3 * S;
    if (py < 2) py = y + 3 * S;
    if (px + pw > W - 2) px = W - pw - 2;
    c.fillStyle = col;
    roundRectPath(c, px, py, pw, ph, ph / 2);
    c.fill();
    c.fillStyle = "#fff";
    c.textBaseline = "middle";
    c.fillText(label, px + 7 * S, py + ph / 2 + 0.5);
    c.restore();
  }

  function drawReticle(c, x, y, S, fade, t) {
    const r = 15 * S + Math.sin(t / 120) * 1.5 * S;
    c.save();
    c.globalAlpha = clamp(fade);
    const shape = () => {
      c.beginPath(); c.arc(x, y, r, 0, Math.PI * 2);
      c.moveTo(x - r - 7 * S, y); c.lineTo(x - r + 5 * S, y);
      c.moveTo(x + r - 5 * S, y); c.lineTo(x + r + 7 * S, y);
      c.moveTo(x, y - r - 7 * S); c.lineTo(x, y - r + 5 * S);
      c.moveTo(x, y + r - 5 * S); c.lineTo(x, y + r + 7 * S);
      c.stroke();
    };
    c.lineCap = "round";
    c.strokeStyle = "rgba(20,12,6,.6)"; c.lineWidth = 4.4 * S; shape();
    c.strokeStyle = "#fff"; c.lineWidth = 2 * S; shape();
    c.fillStyle = "#FFB259"; c.beginPath(); c.arc(x, y, 3 * S, 0, Math.PI * 2); c.fill();
    c.restore();
  }

  // ------------------------------------------------------------------ controls
  function setLayer(layer, doRedraw = true) {
    state.layer = layer;
    $$("#layerSeg button").forEach((b) => b.classList.toggle("active", b.dataset.layer === layer));
    renderLegend();
    if (doRedraw) redraw();
  }
  $$("#layerSeg button").forEach((b) => b.addEventListener("click", () => setLayer(b.dataset.layer)));
  $("#tglDet").addEventListener("change", (e) => { state.showDet = e.target.checked; renderLegend(); redraw(); });
  $("#tglGrid").addEventListener("change", (e) => { state.showGrid = e.target.checked; redraw(); });
  $("#opacity").addEventListener("input", (e) => { state.opacity = e.target.value / 100; redraw(); });

  function renderLegend() {
    const parts = [];
    if (state.layer === "damage") {
      CLASS_NAMES.forEach((n, i) => parts.push(`<span class="lg"><i style="background:rgb(${CLASS_RGB[i]})"></i>${n}</span>`));
    } else if (state.layer === "uncertainty") {
      parts.push('<span class="lg"><span class="lg-grad"></span>low → high uncertainty</span>');
      parts.push('<span class="lg"><span class="lg-hatch"></span>needs a human look</span>');
    }
    if (state.showDet) {
      if (parts.length) parts.push('<span class="lg-sep"></span>');
      parts.push(`<span class="lg"><i style="background:${HUMAN_COLOR}"></i>Person</span>`);
      parts.push(`<span class="lg"><i style="background:${RISK_COLOR}"></i>Person in damaged zone</span>`);
      parts.push(`<span class="lg"><i style="background:${OBJECT_COLOR}"></i>Object</span>`);
    }
    els.legend.innerHTML = parts.join("");
  }

  // ------------------------------------------------------------------ hover tooltip
  function hideTip() { els.tip.hidden = true; }
  els.canvas.addEventListener("mouseleave", hideTip);
  els.canvas.addEventListener("mousemove", (e) => {
    const res = state.current?.result;
    if (!res || state.playing) return hideTip();
    const r = els.canvas.getBoundingClientRect();
    const nx = (e.clientX - r.left) / r.width, ny = (e.clientY - r.top) / r.height;
    let html = "";

    if (state.showDet) {
      let best = null, area = Infinity;
      res.detections.forEach((d) => {
        const [x1, y1, x2, y2] = d.box;
        const a = (x2 - x1) * (y2 - y1);
        if (nx >= x1 && nx <= x2 && ny >= y1 && ny <= y2 && a < area) { best = d; area = a; }
      });
      if (best) {
        html = `<b>${esc(best.label)} · ${Math.round(best.conf * 100)}% sure</b><br><span>${best.kind === "human" ? "Person" : "Object"} standing on a “${CLASS_NAMES[best.tile_class]}” tile${best.at_risk ? " — flagged as in a damaged zone" : ""}</span>`;
      }
    }
    if (!html) {
      const { rows, cols } = res.grid;
      const c = clamp(Math.floor(nx * cols), 0, cols - 1), rr = clamp(Math.floor(ny * rows), 0, rows - 1);
      const T = res.tiles;
      if (!T.built[rr][c]) {
        html = "<b>Non-built area</b><br><span>Mostly vegetation — skipped by the damage model</span>";
      } else {
        html = `<b>${CLASS_NAMES[T.cls[rr][c]]} · ${pct(T.score[rr][c])} damage</b><br><span>${pct(1 - T.unc[rr][c])} confident · main cue: ${esc(res.feature_names[T.driver[rr][c]])}<br>tile ${rr + 1}·${c + 1}</span>`;
      }
    }
    els.tip.innerHTML = html;
    els.tip.hidden = false;
    const fr = els.frame.getBoundingClientRect();
    let x = e.clientX - fr.left + 16, y = e.clientY - fr.top + 16;
    if (x + els.tip.offsetWidth > fr.width - 6) x = e.clientX - fr.left - els.tip.offsetWidth - 16;
    if (y + els.tip.offsetHeight > fr.height - 6) y = e.clientY - fr.top - els.tip.offsetHeight - 16;
    els.tip.style.left = `${Math.max(6, x)}px`;
    els.tip.style.top = `${Math.max(6, y)}px`;
  });

  // ------------------------------------------------------------------ detections list
  function renderDetections() {
    const res = state.current?.result;
    if (!res) return;
    const dets = res.detections;
    els.detCard.hidden = false;
    els.detCount.textContent = dets.length ? `${dets.length} detected · ${res.meta.backend}` : "";
    if (!dets.length) {
      els.detList.innerHTML = '<span class="muted">No people or objects were detected in this scene.</span>';
      return;
    }
    els.detList.innerHTML = dets.map((d) =>
      `<button class="chip ${d.at_risk ? "risk" : d.kind}" data-id="${d.id}">${esc(d.label)} ${Math.round(d.conf * 100)}%${d.at_risk ? " · at risk" : ""}</button>`).join("");
    $$("#detList .chip").forEach((b) => b.addEventListener("click", () => {
      const id = Number(b.dataset.id);
      state.focusDet = state.focusDet === id ? null : id;
      $$("#detList .chip").forEach((x) => x.classList.toggle("focus", Number(x.dataset.id) === state.focusDet));
      if (!state.showDet) { $("#tglDet").checked = true; state.showDet = true; renderLegend(); }
      redraw();
    }));
  }

  // ------------------------------------------------------------------ report
  function countUp(el, to, suffix = "", ms = 900) {
    const t0 = performance.now();
    const step = (now) => {
      const p = ease(clamp((now - t0) / ms));
      el.textContent = `${Math.round(to * p)}${suffix}`;
      if (p < 1) requestAnimationFrame(step);
    };
    requestAnimationFrame(step);
  }

  function renderReport(rec) {
    const s = rec.result.summary;
    $("#repLabel").textContent = s.overall_label;
    $("#repDot").style.background = sevColor(s.mean_damage);
    $("#repSub").textContent = `${pct(s.mean_damage)} mean damage · ${s.built_tiles} of ${s.total_tiles} tiles are built-up`;
    const fill = $("#repMeter");
    fill.style.width = "100%";
    requestAnimationFrame(() => requestAnimationFrame(() => (fill.style.width = `${(1 - s.mean_damage) * 100}%`)));

    countUp($("#stPeople"), s.people);
    countUp($("#stRisk"), s.people_at_risk);
    countUp($("#stObjects"), s.objects);
    countUp($("#stConf"), Math.round((1 - s.mean_uncertainty) * 100), "%");

    const stack = $("#repStack");
    stack.innerHTML = s.class_pct.map((p, i) => `<i style="background:${CLASS_HEX[i]}" title="${CLASS_NAMES[i]} ${p}%"></i>`).join("");
    requestAnimationFrame(() => requestAnimationFrame(() => $$("i", stack).forEach((el, i) => (el.style.flexBasis = `${s.class_pct[i]}%`))));
    $("#repMix").innerHTML = s.class_pct.map((p, i) =>
      `<li><i style="background:${CLASS_HEX[i]}"></i>${CLASS_NAMES[i]}<span>${p}% · ${s.class_counts[i]}</span></li>`).join("");

    const rv = $("#repReview");
    rv.innerHTML = s.review.length
      ? s.review.map((q) => `<button class="chip" data-r="${q.r}" data-c="${q.c}">Tile ${q.r + 1}·${q.c + 1} — ${pct(q.unc)} unsure</button>`).join("")
      : '<span class="muted">Nothing stands out as uncertain.</span>';
    $$("button", rv).forEach((b) => b.addEventListener("click", () => {
      state.focusTile = { r: Number(b.dataset.r), c: Number(b.dataset.c) };
      if (state.layer === "none") setLayer("uncertainty", false);
      redraw();
      els.frame.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }));
  }

  // ------------------------------------------------------------------ export
  els.btnExport.addEventListener("click", () => {
    const rec = state.current;
    if (!rec?.result || !els.img.naturalWidth) return;
    const W = els.img.naturalWidth, H = els.img.naturalHeight;
    const bar = Math.round(Math.max(56, W * 0.055));
    const cv = document.createElement("canvas");
    cv.width = W; cv.height = H + bar;
    const c = cv.getContext("2d");
    c.drawImage(els.img, 0, 0, W, H);
    paint(c, W, H, Infinity, true);   // draw the overlay on top of the photo we just placed
    const s = rec.result.summary;
    c.fillStyle = "#2E2118"; c.fillRect(0, H, W, bar);
    c.fillStyle = "#FFF8F1"; c.textBaseline = "middle";
    c.font = `800 ${Math.round(bar * 0.34)}px ${FONT}`;
    c.fillText(`Hearthlight · ${rec.title} · ${s.overall_label} · damage ${pct(s.mean_damage)} · uncertainty ${pct(s.mean_uncertainty)}`, 18, H + bar / 2);
    cv.toBlob((blob) => {
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = `hearthlight-${rec.id ?? "scene"}.png`;
      a.click();
      setTimeout(() => URL.revokeObjectURL(a.href), 3000);
    });
  });

  // ------------------------------------------------------------------ archive + search
  const searchInput = $("#searchInput");
  const suggestBox = $("#suggest");
  let suggestTimer = null;
  let archiveQuery = "";

  async function fetchHistory(q, sort = "newest", limit = 60) {
    const url = `/api/history?q=${encodeURIComponent(q)}&sort=${encodeURIComponent(sort)}&limit=${limit}`;
    const resp = await fetch(url);
    if (!resp.ok) throw new Error("Could not read the archive.");
    return resp.json();
  }

  function thumbBadge(item) {
    return `<span class="a-badge" style="background:${sevColor(item.mean_damage)}">${esc(item.severity_label)}</span>`;
  }

  let suggestSeq = 0;
  const inArchive = () => $("#view-archive").classList.contains("active");

  async function showSuggestions(q) {
    const seq = ++suggestSeq;
    try {
      const data = await fetchHistory(q, "newest", 6);
      if (seq !== suggestSeq) return; // a newer keystroke (or Enter / Esc) superseded this request
      let html = `<div class="suggest-head">${q ? "Matching scenes" : "Recent scenes"}</div>`;
      if (!data.items.length) {
        html += `<div class="suggest-empty">${data.total ? "No saved scene matches that." : "Nothing saved yet — analyse an image first."}</div>`;
      } else {
        html += data.items.map((it) => `
          <button class="suggest-item" data-id="${it.id}">
            <img src="${esc(it.image_url)}" alt="">
            <span class="meta"><b>${esc(it.title)}</b><small>#${it.id} · ${esc(it.severity_label)} · ${it.people} people · ${esc(it.created_at)}</small></span>
          </button>`).join("");
        html += `<button class="suggest-all" data-all="1">See ${q ? "all matches" : "everything"} in the archive →</button>`;
      }
      suggestBox.innerHTML = html;
      suggestBox.hidden = false;
      $$(".suggest-item", suggestBox).forEach((b) => b.addEventListener("click", () => { hideSuggest(); openRecord(Number(b.dataset.id)); }));
      const all = $(".suggest-all", suggestBox);
      if (all) all.addEventListener("click", () => { hideSuggest(); goArchive(); });
    } catch (err) {
      toast(err.message);
    }
  }
  function hideSuggest() { suggestSeq++; clearTimeout(suggestTimer); suggestBox.hidden = true; }
  function goArchive() { archiveQuery = searchInput.value.trim(); showView("archive"); }

  searchInput.addEventListener("input", () => {
    clearTimeout(suggestTimer);
    suggestTimer = setTimeout(() => (inArchive() ? loadArchive() : showSuggestions(searchInput.value.trim())), 160);
  });
  searchInput.addEventListener("focus", () => { if (!inArchive()) showSuggestions(searchInput.value.trim()); });
  searchInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") { e.preventDefault(); hideSuggest(); goArchive(); }
    if (e.key === "Escape") { hideSuggest(); searchInput.blur(); }
  });
  document.addEventListener("click", (e) => { if (!e.target.closest("#searchBox")) hideSuggest(); });
  $("#sortSel").addEventListener("change", loadArchive);
  $("#clearSearch").addEventListener("click", () => { searchInput.value = ""; archiveQuery = ""; loadArchive(); });

  async function loadArchive() {
    const q = searchInput.value.trim();
    archiveQuery = q;
    const grid = $("#archiveGrid");
    try {
      const data = await fetchHistory(q, $("#sortSel").value, 120);
      $("#archiveCount").textContent = data.total;
      $("#clearSearch").hidden = !q;
      $("#archiveSub").textContent = q
        ? `${data.items.length} of ${data.total} scenes match “${q}”.`
        : `${data.total} ${data.total === 1 ? "scene" : "scenes"} kept in your local database.`;
      $("#archiveEmpty").hidden = data.items.length > 0;
      $("#emptyText").textContent = data.total ? "No scene matches that search." : "Nothing here yet — analyse an image and it will appear.";
      grid.innerHTML = data.items.map((it) => `
        <article class="card a-card">
          <button class="a-thumb" data-open="${it.id}" aria-label="Open ${esc(it.title)}">
            <img src="${esc(it.image_url)}" alt="" loading="lazy">
            ${thumbBadge(it)}<span class="a-id">#${it.id}</span>
          </button>
          <div class="a-body">
            <h3 title="${esc(it.original_name)}">${esc(it.title)}</h3>
            <p>${esc(it.created_at)} · ${it.width}×${it.height}px</p>
            <div class="a-stats">
              <span class="chip">${pct(it.mean_damage)} damage</span>
              <span class="chip plum" style="background:var(--tertiary-container);color:var(--tertiary)">${pct(it.mean_uncertainty)} unsure</span>
              <span class="chip human">${it.people} people</span>
              <span class="chip object">${it.objects} objects</span>
            </div>
          </div>
          <div class="a-foot">
            <button class="btn btn-tonal btn-sm" data-open="${it.id}">Open</button>
            <button class="btn btn-danger btn-sm" data-del="${it.id}" aria-label="Delete"><svg class="ic"><use href="#i-trash"/></svg>Delete</button>
          </div>
        </article>`).join("");
      $$("[data-open]", grid).forEach((b) => b.addEventListener("click", () => openRecord(Number(b.dataset.open))));
      $$("[data-del]", grid).forEach((b) => b.addEventListener("click", () => deleteRecord(Number(b.dataset.del))));
    } catch (err) {
      toast(err.message);
    }
  }

  async function deleteRecord(id) {
    if (!confirm(`Delete scene #${id} from the archive? This removes the image and its results.`)) return;
    const resp = await fetch(`/api/analysis/${id}`, { method: "DELETE" });
    if (!resp.ok) return toast("Could not delete that scene.");
    if (state.current?.id === id) { state.current = null; els.workspace.hidden = true; els.landing.hidden = false; }
    toast(`Scene #${id} deleted.`);
    loadArchive();
    refreshStatus();
  }

  async function openRecord(id) {
    try {
      const resp = await fetch(`/api/analysis/${id}`);
      if (!resp.ok) throw new Error("That scene is no longer in the archive.");
      const data = await resp.json();
      cancelAnim();
      stopWaiting();
      state.current = { ...data, imageUrl: data.image_url };
      state.focusTile = state.focusDet = null;
      showView("analyze");
      showWorkspace(state.current, data.result);
      setLayer("damage", false);
      await setImage(data.image_url);
      renderDetections();
      renderReport(state.current);
      els.report.hidden = false;
      redraw();
      window.scrollTo({ top: 0, behavior: "smooth" });
    } catch (err) {
      toast(err.message);
    }
  }

  // ------------------------------------------------------------------ boot
  renderLegend();
  refreshStatus();
})();
