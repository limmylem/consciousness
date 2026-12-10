// MIND observatory front end. Read-only: it only GETs views of what the simulation published.
// The few POSTs (bookmark, fork) touch the observatory's own files or create a new run directory.
"use strict";
const SPECT = document.body.dataset.spectator === "1";
const $ = (id) => document.getElementById(id);
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
const DRIVES = ["hunger", "thirst", "fatigue", "temperature", "pain", "social_need", "stress", "mood"];
let CFG = null;
const S = { live: true, idx: null, fidx: 0, playing: false, speed: 1, first: null, last: null, fps: 2,
            overlays: new Set(), heat: "time", tiles: [], active: null, summary: null };

async function getJSON(url, opt) {
  const r = await fetch(url, opt);
  if (!r.ok) throw new Error(`${r.status} ${await r.text()}`);
  return r.json();
}
const fmtT = (s) => { s = Math.max(0, Math.floor(s)); const h = Math.floor(s / 3600), m = Math.floor(s / 60) % 60;
  return (h ? h + "h" : "") + String(m).padStart(h ? 2 : 1, "0") + "m" + String(s % 60).padStart(2, "0") + "s"; };

// ------------------------------------------------------------------ tiles
function makeTile(parent, view, body, opts = {}) {
  const t = { view, body, busy: false, lastAt: 0, url: null, key: "", auto: !!opts.auto,
              cam: { mode: "orbit", yaw: -2.3, pitch: -0.75 } };
  t.el = el("div", "tile");
  if (!opts.bare) {
    const bar = el("div", "bar");
    t.vsel = el("select");
    for (const v of CFG.views) t.vsel.append(new Option(v === "god" ? "god (orbit / fly)" : v === "eyes" ? "agent's eyes" : v === "map" ? "top-down map" : "follow cam", v));
    t.vsel.value = view;
    t.vsel.onchange = () => { t.view = t.vsel.value; t.key = ""; updateHint(t); };
    t.bsel = el("select");
    t.bsel.onchange = () => { t.body = +t.bsel.value; t.key = ""; };
    t.fly = el("button", "", "free-fly");
    t.fly.title = "free-fly camera: click the view, then W/A/S/D to move, R/F up/down, drag to look";
    t.fly.onclick = () => { setFly(t, t.cam.mode !== "free"); };
    t.hint = el("span", "hint");
    bar.append(t.vsel, t.bsel, t.fly, t.hint);
    t.el.append(bar);
  }
  const v = el("div", "view");
  t.img = el("img"); t.img.alt = view + " view"; t.msg = el("div", "msg", "waiting for the first record…");
  v.append(t.img, t.msg);
  t.el.append(v); t.viewEl = v;
  if (!opts.bare) bindCamera(t);
  parent.append(t.el);
  updateHint(t);
  return t;
}
function setFly(t, on) {
  if (on) {
    const c = t.cam, size = 40, dist = c.dist ?? size * 1.1, tx = c.tx ?? size / 2, tz = c.tz ?? size / 2;
    const f = [Math.cos(c.yaw) * Math.cos(c.pitch), Math.sin(c.pitch), Math.sin(c.yaw) * Math.cos(c.pitch)];
    t.cam = { mode: "free", x: tx - dist * f[0], y: Math.max(1, -dist * f[1]), z: tz - dist * f[2], yaw: c.yaw, pitch: c.pitch };
  } else t.cam = { mode: "orbit", yaw: t.cam.yaw, pitch: t.cam.pitch };
  t.key = ""; updateHint(t);
}
function updateHint(t) {
  if (!t.hint) return;
  const god = t.view === "god";
  t.fly.style.display = god ? "" : "none";
  t.fly.classList.toggle("on", t.cam.mode === "free");
  t.hint.textContent = !god ? "" : t.cam.mode === "free" ? "drag: look · WASD: move · R/F: up/down" : "drag: orbit · shift-drag: pan · wheel: zoom";
  t.viewEl.style.cursor = god ? "grab" : "default";
}
function bindCamera(t) {
  let drag = null;
  t.viewEl.addEventListener("mousedown", (e) => {
    S.active = t; S.tiles.forEach((x) => x.el.classList.toggle("active", x === t));
    if (t.view === "god") { drag = { x: e.clientX, y: e.clientY, shift: e.shiftKey }; e.preventDefault(); }
  });
  window.addEventListener("mouseup", () => { drag = null; });
  window.addEventListener("mousemove", (e) => {
    if (!drag) return;
    const dx = e.clientX - drag.x, dy = e.clientY - drag.y; drag.x = e.clientX; drag.y = e.clientY;
    const c = t.cam;
    if (drag.shift && c.mode === "orbit") {
      const k = (c.dist ?? 44) / 400, s = Math.sin(c.yaw), co = Math.cos(c.yaw);
      c.tx = (c.tx ?? 20) - (dx * s - dy * co) * k; c.tz = (c.tz ?? 20) - (-dx * co - dy * s) * k;
    } else {
      c.yaw += dx * 0.008; c.pitch = Math.max(-1.55, Math.min(0.3, c.pitch - dy * 0.006));
    }
    t.key = "";
  });
  t.viewEl.addEventListener("wheel", (e) => {
    if (t.view !== "god") return;
    e.preventDefault();
    const c = t.cam;
    if (c.mode === "orbit") c.dist = Math.max(2, Math.min(150, (c.dist ?? 44) * Math.exp(e.deltaY * 0.001)));
    else { const k = -e.deltaY * 0.01; c.x += Math.cos(c.yaw) * k; c.z += Math.sin(c.yaw) * k; }
    t.key = "";
  }, { passive: false });
}
const held = new Set();
window.addEventListener("keydown", (e) => { if (e.target.tagName !== "INPUT") held.add(e.key.toLowerCase()); });
window.addEventListener("keyup", (e) => held.delete(e.key.toLowerCase()));
setInterval(() => {  // free-fly movement
  const t = S.active;
  if (!t || t.view !== "god" || t.cam.mode !== "free" || !held.size) return;
  const c = t.cam, v = 0.6, f = [Math.cos(c.yaw), Math.sin(c.yaw)], r = [Math.sin(c.yaw), -Math.cos(c.yaw)];
  if (held.has("w")) { c.x += f[0] * v; c.z += f[1] * v; }
  if (held.has("s")) { c.x -= f[0] * v; c.z -= f[1] * v; }
  if (held.has("d")) { c.x += r[0] * v; c.z += r[1] * v; }
  if (held.has("a")) { c.x -= r[0] * v; c.z -= r[1] * v; }
  if (held.has("r")) c.y += v; if (held.has("f")) c.y = Math.max(0.3, c.y - v);
  t.key = "";
}, 50);

function frameURL(t) {
  const r = t.viewEl.getBoundingClientRect(), dpr = Math.min(window.devicePixelRatio || 1, 2);
  const w = Math.round(Math.max(160, r.width) * dpr), h = Math.round(Math.max(100, r.height) * dpr);
  const p = new URLSearchParams({ view: t.view, body: t.body, w, h, heat: S.heat, ov: [...S.overlays].join(","),
                                  cam: JSON.stringify(t.cam) });
  if (SPECT) p.set("spectator", "1");
  else if (!S.live && S.idx != null) p.set("idx", S.idx);
  return "/api/frame?" + p.toString();
}
async function pump(t) {
  if (t.busy) return;
  const now = performance.now(), url = frameURL(t), elapsed = now - t.lastAt;
  // a new frame when the request changed (camera, view, replay position; at most 10/s) or, live, at the chosen fps
  const changed = url !== t.key && elapsed >= 100, tick = (S.live || SPECT) && elapsed >= 1000 / S.fps;
  if (!changed && !tick) return;
  t.busy = true; t.key = url; t.lastAt = now;
  try {
    const r = await fetch(url, { cache: "no-store" });
    if (!r.ok) { t.msg.textContent = r.status === 404 ? (SPECT ? "nothing old enough to show yet (the spectator view is delayed)" : "waiting for the first record…") : "error " + r.status; t.msg.style.display = ""; return; }
    const u = URL.createObjectURL(await r.blob());
    t.img.src = u; if (t.url) URL.revokeObjectURL(t.url); t.url = u; t.msg.style.display = "none";
  } catch (e) { t.msg.textContent = "observatory not reachable"; t.msg.style.display = ""; }
  finally { t.busy = false; }
}
setInterval(() => { for (const t of S.tiles) { if (t.auto) { t.cam.yaw += 0.01; t.key = ""; } pump(t); } }, 60);

function layoutGrid(n) {
  const g = $("grid");
  const keep = S.tiles.map((t) => ({ view: t.view, body: t.body }));
  g.innerHTML = ""; S.tiles = [];
  const defaults = [["god", 0], ["follow", 0], ["map", 0], ["eyes", 0]];
  for (let i = 0; i < n; i++) {
    const d = keep[i] || { view: defaults[i][0], body: defaults[i][1] };
    S.tiles.push(makeTile(g, d.view, d.body));
  }
  g.className = "grid n" + n;
  fillBodies();
  document.querySelectorAll("[data-n]").forEach((b) => b.classList.toggle("on", +b.dataset.n === n));
}
function fillBodies() {
  const B = S.summary?.B || 1;
  for (const t of S.tiles) {
    if (!t.bsel || t.bsel.options.length === B) continue;
    t.bsel.innerHTML = "";
    for (let b = 0; b < B; b++) t.bsel.append(new Option("body " + b, b));
    t.bsel.value = Math.min(t.body, B - 1);
  }
}

// ------------------------------------------------------------------ summary panels
function renderSummary(s) {
  if (!s || s.waiting) { $("clock").textContent = "waiting for the life to publish…"; return; }
  S.summary = s; fillBodies();
  const comp = s.compute || {};
  $("clock").textContent = `${s.run_id} · step ${s.step} · ${s.mode} · ${s.B} bodies` +
    (comp["compute/body_steps_per_s"] ? ` · ${comp["compute/body_steps_per_s"].toFixed(1)} body-steps/s` : "") +
    (SPECT ? ` · shown ${s.delay_s}s late` : "");
  const caps = s.bodies.map((b, i) => b.caption ? (s.B > 1 ? `[${i}] ` : "") + b.caption : null).filter(Boolean);
  $("caption").textContent = caps.join("   ·   ") || "—";
  const box = $("bodies"); box.innerHTML = "";
  s.bodies.forEach((b, i) => {
    const day = b.day_phase != null ? (b.light > 0.3 ? "day" : "night") : "";
    box.append(el("div", "sub", `body ${i} · ${b.alive === false ? "dead" : b.asleep ? "asleep" : "awake"} · ${day}` +
      ` · (${b.pos[0].toFixed(1)}, ${b.pos[1].toFixed(1)})`));
    for (const k of DRIVES) {
      if (b.drives[k] == null) continue;
      const g = el("div", "gauge"), bar = el("div", "gbar"), fill = el("div");
      const v = b.drives[k], frac = k === "mood" ? (v + 1) / 2 : v;
      fill.style.width = Math.max(0, Math.min(1, frac)) * 100 + "%";
      if (k === "pain" || k === "stress") fill.style.background = "var(--status-critical)";
      bar.append(fill); g.append(el("span", "", k.replace("_", " ")), bar, el("span", "num", v.toFixed(2)));
      box.append(g);
    }
  });
}
function renderEvents(evs) {
  const box = $("events"); box.innerHTML = "";
  const want = SPECT ? null : new Set(["first", "concern", "info"].filter((k) => $("f-" + k).checked));
  for (const e of evs) {
    if (want && !want.has(e.kind)) continue;
    const d = el("div", e.kind);
    d.append(el("span", "t", `step ${e.step} `), document.createTextNode(e.text + (S.summary?.B > 1 && e.body != null ? ` [body ${e.body}]` : "")));
    if (!SPECT) d.onclick = () => jumpTo(Math.max(S.first ?? 0, e.idx - Math.round(3 / CFG.record_every_s)), e.body);
    box.append(d);
  }
}
function renderStats(st) {
  const tb = $("stats"); if (!tb || !st) return; tb.innerHTML = "";
  const rows = [["records received", st.received], ["ingest per record", st.ingest_ms.toFixed(1) + " ms"],
    ["render CPU per frame", st.render_cpu_ms.toFixed(1) + " ms"], ["frames from cache", st.frame_cache_hits], ["timeline", `${st.timeline_mb.toFixed(1)} / ${st.storage_cap_mb} MB`],
    ["frames dropped by cap", st.frames_deleted_by_cap], ["notifications", st.notifier.active ? `${st.notifier.sent} sent, ${st.notifier.errors} errors` : "off"]];
  const pub = S.summary?.compute || {};
  if (pub["observatory/dropped"] != null) rows.push(["records dropped (queue full)", pub["observatory/dropped"]]);
  if (st.narrator_plugin_error) rows.push(["narrator plugin", st.narrator_plugin_error]);
  for (const [k, v] of rows) { const tr = el("tr"); tr.append(el("td", "", k), el("td", "", String(v))); tb.append(tr); }
}

// ------------------------------------------------------------------ live / replay
function setLive(on) {
  S.live = on; S.playing = false; $("play").innerHTML = "&#9654;";
  const m = $("mode"); m.textContent = on ? "live" : "replay"; m.className = "badge " + (on ? "live" : "replay");
  $("live").classList.toggle("on", on);
  S.tiles.forEach((t) => (t.key = ""));
}
function jumpTo(idx, body) {
  setLive(false); S.fidx = S.idx = idx; $("scrub").value = idx;
  if (body != null) S.tiles.forEach((t) => { if (t.bsel && t.bsel.options.length > body) { t.body = body; t.bsel.value = body; } });
  refreshReplay();
}
let replayBusy = false;
async function refreshReplay() {
  if (S.live || replayBusy || S.idx == null) return;
  replayBusy = true;
  try { const s = await getJSON("/api/state?idx=" + S.idx); if (!s.waiting) { S.idx = s.idx; renderSummary(s); } }
  catch (e) { /* keep going */ } finally { replayBusy = false; }
  posText();
}
function posText() {
  if (S.first == null) return;
  const n = S.last - S.first + 1, at = S.live ? S.last : S.idx;
  const back = (S.last - at) * CFG.record_every_s;
  $("pos").textContent = S.live ? `live · ${n} records kept` : `${fmtT(back)} before the newest record · record ${at}`;
}
async function pollLive() {
  if (SPECT) {
    try { const s = await getJSON("/api/spectator"); renderSummary(s); renderEvents(s.events || []); } catch (e) { $("clock").textContent = "observatory not reachable"; }
    return;
  }
  try {
    const s = await getJSON("/api/live");
    if (S.live) renderSummary(s); else { S.summary = S.summary || s; }
    renderEvents(s.events || []); renderStats(s.observatory);
    if (s.last_idx != null) { S.first = s.first_idx; S.last = s.last_idx; const sc = $("scrub"); sc.min = S.first; sc.max = S.last; if (S.live) sc.value = S.last; }
    posText();
  } catch (e) { $("clock").textContent = "observatory not reachable (has the life stopped?)"; }
}
async function pollTimeline() {
  try {
    const tl = await getJSON("/api/timeline");
    if (tl.first_idx == null) return;
    S.first = tl.first_idx; S.last = tl.last_idx;
    const tr = $("track"); tr.querySelectorAll(".tick,.mark").forEach((x) => x.remove());
    const span = Math.max(1, S.last - S.first), pct = (i) => ((i - S.first) / span) * 100;
    for (const e of tl.events) {
      if (e.idx < S.first) continue;
      const d = el("div", "tick " + e.kind); d.style.left = pct(e.idx) + "%"; d.title = `step ${e.step}: ${e.text}`;
      d.onclick = () => jumpTo(e.idx, e.body); tr.append(d);
    }
    const bm = $("bookmarks"); bm.innerHTML = "";
    for (const b of tl.bookmarks) {
      const m = el("div", "mark"); m.style.left = pct(Math.max(b.idx_from, S.first)) + "%";
      m.style.width = Math.max(0.5, pct(b.idx_to) - pct(Math.max(b.idx_from, S.first))) + "%"; tr.append(m);
      const d = el("div", "", `${b.label || "bookmark"} (record ${b.idx_from}–${b.idx_to})`); d.onclick = () => jumpTo(b.idx_from); bm.append(d);
    }
    if (!tl.bookmarks.length) bm.append(el("div", "sub", "none yet"));
  } catch (e) { /* ignore */ }
}
async function pollCheckpoints() {
  try {
    const cks = await getJSON("/api/checkpoints"); const box = $("checkpoints"); box.innerHTML = "";
    for (const c of cks.slice().reverse()) {
      const d = el("div", "", `step ${c.step}` + (c.milestone ? ` · milestone: ${c.milestone}` : "") +
        (c.saved_real_t ? ` · ${new Date(c.saved_real_t * 1000).toLocaleString()}` : ""));
      d.onclick = () => forkFrom(c); box.append(d);
    }
    if (!cks.length) box.append(el("div", "sub", "no checkpoints yet"));
  } catch (e) { /* ignore */ }
}
async function forkFrom(c) {
  const name = prompt(`Fork a new life from the checkpoint at step ${c.step}.\nName of the new run:`, `fork-${c.step}`);
  if (!name) return;
  try {
    const r = await getJSON("/api/fork", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ checkpoint: c.name, to: name }) });
    $("forkmsg").textContent = `Created run ${r.run}. Start it with: ${r.start}`;
  } catch (e) { $("forkmsg").textContent = "fork failed: " + e.message; }
}

// ------------------------------------------------------------------ boot
async function boot() {
  CFG = await getJSON("/api/config");
  CFG.overlays.forEach((o) => S.overlays.add(o));
  if (SPECT) {
    S.fps = 1;
    S.tiles.push(makeTile($("grid"), "follow", 0, { bare: true }));
    S.tiles.push(makeTile($("grid2"), "god", 0, { bare: true, auto: true }));
    S.tiles.push(makeTile($("grid2"), "eyes", 0, { bare: true }));
    pollLive(); setInterval(pollLive, 2000);
    return;
  }
  const ovBox = $("overlays");
  for (const o of CFG.overlays) {
    const b = el("button", "on", o); b.onclick = () => { S.overlays.has(o) ? S.overlays.delete(o) : S.overlays.add(o); b.classList.toggle("on"); S.tiles.forEach((t) => (t.key = "")); };
    ovBox.append(b);
  }
  for (const h of CFG.heat) $("heat").append(new Option(h, h));
  $("heat").onchange = (e) => { S.heat = e.target.value; S.tiles.forEach((t) => (t.key = "")); };
  $("fps").onchange = (e) => { S.fps = +e.target.value; };
  document.querySelectorAll("[data-n]").forEach((b) => (b.onclick = () => layoutGrid(+b.dataset.n)));
  ["f-first", "f-concern", "f-info"].forEach((id) => ($(id).onchange = pollLive));
  $("live").onclick = () => { setLive(true); pollLive(); };
  $("play").onclick = () => {
    if (S.live) { jumpTo(Math.max(S.first ?? 0, (S.last ?? 0) - Math.round(60 / CFG.record_every_s))); }
    S.playing = !S.playing; $("play").innerHTML = S.playing ? "&#10074;&#10074;" : "&#9654;";
  };
  $("back").onclick = () => jumpTo(Math.max(S.first ?? 0, (S.live ? S.last : S.idx) - 1));
  $("fwd").onclick = () => { if (!S.live) jumpTo(Math.min(S.last, S.idx + 1)); };
  $("speed").onchange = (e) => { S.speed = +e.target.value; };
  $("scrub").oninput = (e) => { setLive(false); S.fidx = S.idx = +e.target.value; refreshReplay(); };
  $("bookmark").onclick = async () => {
    const at = S.live ? S.last : S.idx; if (at == null) return;
    const label = prompt("Bookmark label (keeps 30 s either side, past the storage cap):", "");
    if (label === null) return;
    const n = Math.round(30 / CFG.record_every_s);
    await getJSON("/api/bookmark", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ idx_from: at - n, idx_to: at + n, label }) });
    pollTimeline();
  };
  layoutGrid(4);
  S.active = S.tiles[0];
  setLive(true);
  pollLive(); pollTimeline(); pollCheckpoints();
  setInterval(pollLive, 1000); setInterval(pollTimeline, 5000); setInterval(pollCheckpoints, 15000);
  setInterval(() => {  // replay playback
    if (S.live || !S.playing) return;
    S.fidx += S.speed * 0.1 / CFG.record_every_s;
    if (S.fidx >= S.last) { setLive(true); return; }
    const i = Math.floor(S.fidx);
    if (i !== S.idx) { S.idx = i; $("scrub").value = i; refreshReplay(); }
  }, 100);
}
boot();
