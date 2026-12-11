// MIND dashboard front end. Plain JS, polling the local API.
const $ = (id) => document.getElementById(id);
const css = (v) => getComputedStyle(document.body).getPropertyValue(v).trim();
const fmt = (x, d = 2) => (x === null || x === undefined || Number.isNaN(x)) ? "–" : Number(x).toFixed(d);
const tip = $("tooltip");

function bodyPanel(b) {
  // the body spec's own labels: touch zones, interoception (heartbeat, breathing ...), stage and posture
  if (!b) { $("body").innerHTML = ""; return; }
  const bars = (names, vals) => '<table>' + names.map((n, i) => `<tr><td>${n}</td><td><div class="bar"><div style="width:${Math.round(Math.max(0, Math.min(1, vals[i] ?? 0)) * 100)}%"></div></div></td><td>${fmt(vals[i])}</td></tr>`).join("") + "</table>";
  $("body").innerHTML = `<div class="sub">body ${b.name} · stage ${b.stage ?? "A"}${b.posture ? " · " + b.posture : ""}${b.views ? " · eyes: " + b.views.join(", ") : ""}</div>` +
    `<div class="row"><div style="flex:1"><div class="sub">touch</div>${bars(b.touch_labels, b.touch)}</div>` +
    `<div style="flex:1"><div class="sub">interoception</div>${bars(b.intero_labels, b.intero)}</div></div>`;
}

async function get(url) { const r = await fetch(url); if (!r.ok) throw new Error(url); return r.json(); }
async function post(url, body) {
  return fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
}

// ---- sparkline with hover readout (one series per chart: small multiples)
function spark(canvas, rows, label) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  canvas.width = w * dpr; canvas.height = h * dpr;
  const g = canvas.getContext("2d"); g.scale(dpr, dpr);
  g.clearRect(0, 0, w, h);
  if (!rows || rows.length < 2) return;
  const ys = rows.map((r) => r[2]);
  let lo = Math.min(...ys), hi = Math.max(...ys);
  if (hi - lo < 1e-9) { hi += 1; lo -= 1; }
  const X = (i) => 2 + (i / (rows.length - 1)) * (w - 4);
  const Y = (v) => h - 4 - ((v - lo) / (hi - lo)) * (h - 8);
  g.strokeStyle = css("--grid"); g.lineWidth = 1;
  g.beginPath(); g.moveTo(0, h - 0.5); g.lineTo(w, h - 0.5); g.stroke();
  g.strokeStyle = css("--series-1"); g.lineWidth = 2; g.lineJoin = "round";
  g.beginPath(); rows.forEach((r, i) => (i ? g.lineTo(X(i), Y(r[2])) : g.moveTo(X(i), Y(r[2])))); g.stroke();
  canvas.onmousemove = (e) => {
    const rect = canvas.getBoundingClientRect();
    const i = Math.max(0, Math.min(rows.length - 1, Math.round(((e.clientX - rect.left - 2) / (w - 4)) * (rows.length - 1))));
    const r = rows[i];
    tip.style.display = "block"; tip.style.left = e.clientX + 12 + "px"; tip.style.top = e.clientY + 12 + "px";
    tip.textContent = `${label}: ${fmt(r[2], 4)}  (step ${r[0]}, world ${fmt(r[1], 0)} s)`;
  };
  canvas.onmouseleave = () => { tip.style.display = "none"; };
}

function sparkGroup(el, names, data) {
  if (!el.dataset.built) {
    el.innerHTML = names.map((n) => `<div class="spark-label"><span>${n}</span><span id="v-${n}"></span></div><canvas class="spark" id="c-${n}"></canvas>`).join("");
    el.dataset.built = "1";
  }
  for (const n of names) {
    const rows = data[n] || [];
    spark(document.getElementById(`c-${n}`), rows, n);
    const last = rows.length ? rows[rows.length - 1][2] : null;
    document.getElementById(`v-${n}`).textContent = fmt(last, 3);
  }
}

// ---- workspace heatmap (sequential single hue)
function mix(a, b, t) {
  const p = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
  const A = p(a), B = p(b);
  return `rgb(${A.map((x, i) => Math.round(x + (B[i] - x) * t)).join(",")})`;
}
function heat(agent) {
  if (!agent || !agent.attention) { $("heat").innerHTML = '<span class="sub">workspace disabled or not running yet</span>'; return; }
  const toks = agent.tokens, A = agent.attention;
  let html = '<table class="heat"><tr><th></th>' + toks.map((t) => `<th style="writing-mode:vertical-rl;font-size:10px">${t}</th>`).join("") + "</tr>";
  A.forEach((row, s) => {
    html += `<tr><th>slot ${s + 1}</th>` + row.map((v, j) => `<td title="slot ${s + 1} → ${toks[j]}: ${fmt(v, 3)}" style="background:${mix(css("--seq-0"), css("--seq-1"), Math.min(1, v * 2))}"></td>`).join("") + "</tr>";
  });
  html += '<tr><th>salience</th>' + agent.salience.map((v, j) => `<td title="${toks[j]} salience ${fmt(v, 2)}" style="background:${mix(css("--seq-0"), css("--seq-1"), v)}"></td>`).join("") + "</tr></table>";
  $("heat").innerHTML = html;
  $("wsinfo").textContent = `slot similarity ${fmt(agent.slot_sim, 3)} (1 = all slots identical) · recall similarity ${fmt(agent.recall_sim)} · concept #${agent.concept} · memories indexed ${agent.memories_indexed} · ${agent.idle ? "idle (daydreams allowed)" : "engaged"} · daydreams/dreams ${agent.daydreams}`;
}

function gauges(d) {
  $("gauges").innerHTML = Object.entries(d).map(([k, v]) =>
    `<div class="gauge"><span>${k}</span><div class="bar"><div style="width:${Math.round(v * 100)}%"></div></div><span class="num">${fmt(v)}</span></div>`).join("");
}

function table(el, rows, cols) {
  if (!rows.length) { el.innerHTML = '<span class="sub">none yet</span>'; return; }
  el.innerHTML = "<table><tr>" + cols.map((c) => `<th>${c[1]}</th>`).join("") + "</tr>" +
    rows.map((r) => "<tr>" + cols.map((c) => `<td>${typeof r[c[0]] === "number" ? fmt(r[c[0]], c[2] ?? 1) : (r[c[0]] ?? "–")}</td>`).join("") + "</tr>").join("") + "</table>";
}

const DRIVES = ["hunger", "thirst", "fatigue", "temperature", "pain", "social_need", "curiosity", "arousal", "stress", "mood"];
const LEARN = ["wm/loss", "reward/total", "brainstem/blend", "ac/return", "lang/contrast", "self/body_err"];
const SURPRISE = ["agent/surprise", "wm/kl", "wm/err_vision", "wm/err_vision_lit", "wm/progress"];
const VISION = ["vision/brightness", "vision/dark_frac_sleep", "vision/dark_frac_night", "vision/blank_error_frac"];
const SLOTS = ["ws/slot_sim", "ws/slot_sim_train"];
const COMPUTE = ["compute/steps_per_s", "compute/gpu_reserved_mb", "compute/ram_rss_mb", "ckpt/seconds"];

function hms(sec) {
  if (sec == null || sec < 0 || !isFinite(sec)) return "–";
  const h = Math.floor(sec / 3600), m = Math.floor((sec % 3600) / 60);
  return h > 0 ? `${h} h ${m} min` : `${m} min ${Math.round(sec % 60)} s`;
}

function computePanel(s) {
  const a = s.agent || {}, c = s.compute || {};
  const n = (k, d = 0) => fmt(c[k], d);
  const tm = s.time_multiplier > 0 ? `×${s.time_multiplier}` : "unlimited";
  const lines = [
    `parameters ${a.params ?? 0} · gradient updates ${a.updates ?? 0} · replay ${a.replay ?? 0} steps · env steps ${a.env_steps ?? 0}`,
    `speed <b>${n("compute/steps_per_s", 1)}</b> steps/s · ${n("compute/body_steps_per_s", 1)} body-steps/s · ${c.n_worlds ?? 1} world(s), ${c.parallel ?? "serial"} · world time ×${n("compute/world_speed", 1)} wall time (target ${tm})`,
  ];
  if (c.target_steps) {
    const pct = 100 * (c.step ?? s.step) / c.target_steps;
    lines.push(`progress step ${c.step ?? s.step} / ${c.target_steps} (${fmt(pct, 1)} %) · ETA ${hms(c["compute/eta_s"])}`);
  }
  lines.push(c["compute/gpu_total_mb"] != null
    ? `GPU ${c.gpu ?? ""}: ${n("compute/gpu_alloc_mb")} MB in tensors · ${n("compute/gpu_reserved_mb")} MB reserved · peak ${n("compute/gpu_peak_mb")} of ${n("compute/gpu_total_mb")} MB`
    : "GPU: none (running on CPU)");
  lines.push(`RAM ${n("compute/ram_rss_mb")} MB used by the brain${c.parallel === "process" ? " and world workers" : ""} · ${n("compute/ram_avail_mb")} MB available of ${n("compute/ram_total_mb")} MB · ${n("compute/cpus")} CPU cores`);
  const mir = c.mirror;
  lines.push(`checkpoint ${c.last_checkpoint ?? "none yet"} · took ${n("ckpt/last_seconds", 1)} s · ${hms(c["ckpt/age_s"])} ago` +
    (c.resumed_from ? ` · resumed from ${c.resumed_from} after a blackout of ${hms(c.blackout_gap_s)}` : ""));
  lines.push(mir ? `mirror ${mir.dir}: last copied ${mir.last_ok ?? "–"}${mir.busy ? " (copying…)" : ""}${mir.error ? ` · <span class="status-dead">error: ${mir.error}</span>` : ""}` : "mirror: off (checkpoints are only on this machine)");
  $("compute").innerHTML = lines.map((l) => `<div class="sub">${l}</div>`).join("");
}

async function tickFast() {
  try {
    const s = await get("/api/state");
    $("cam").src = "/api/camera.png?" + Date.now();
    $("pred").src = "/api/prediction.png?" + Date.now();
    gauges(s.drives || {});
    heat(s.agent);
    const dbg = s.debug || {};
    $("clock").textContent = `run ${s.run_id} · step ${s.step} · world ${fmt(s.world_t?.[0], 0)} s · day phase ${fmt(dbg.day_phase)} · ${s.paused ? "PAUSED" : s.mode}`;
    const comp = s.competence || {}, nev = s.competence_evals || {};
    $("reflexes").innerHTML = `<div class="sub">mean inhibition weight β = ${fmt(s.blend, 3)} (1 = reflexes fully in charge). Bar = current activation. Competence = how reliably the learned policy matches or beats this reflex where it fires; β = 1 − competence (with floors).</div>` +
      '<table><tr><th>reflex</th><th>activation</th><th>competence</th><th>evals</th><th>β</th></tr>' +
      Object.entries(s.beta || {}).map(([k, b]) => `<tr><td>${k}</td><td><div class="bar"><div style="width:${Math.round((s.reflexes?.[k] ?? 0) * 100)}%"></div></div></td><td>${k in comp ? fmt(comp[k]) : "–"}</td><td>${nev[k] ?? "–"}</td><td>${fmt(b)}</td></tr>`).join("") + "</table>";
    bodyPanel(s.body_view);
    const vq = s.vision_quality || {};
    $("visq").textContent = vq.reason ? `frame brightness ${fmt(vq.brightness, 0)} / 255 · ${vq.dark ? "dark" : "lit"} · label: ${vq.reason}` : "";
    $("timeinfo").textContent = `time multiplier ${s.time_multiplier} · felt-time rate ${fmt(s.felt_rate)} · circadian sin/cos ${fmt(s.time_features?.[5])}/${fmt(s.time_features?.[6])} · blackout ${fmt(s.time_features?.[7])}`;
    computePanel(s);
    $("cginfo").textContent = dbg.caregiver ? `caregiver ${dbg.caregiver.human ? "(human)" : "(NPC)"} mode ${dbg.caregiver.mode} at ${dbg.caregiver.pos.map((x) => fmt(x, 1)).join(", ")}` : "no caregiver";
    const lives = (s.deaths || []);
    $("deaths").innerHTML = `<div class="sub">body ${dbg.alive === false ? '<span class="status-dead">dead</span>' : "alive"} · life #${dbg.lives ?? 1} · deaths so far ${lives.length}</div>`;
    table($("deaths"), lives.slice(-8).reverse(), [["body", "body", 0], ["cause", "cause"], ["world_t", "world t", 0], ["lifespan_world_s", "lifespan (world s)", 0]]);
    table($("events"), (s.events || []).slice(-12).reverse(), [["step", "step", 0], ["body", "body", 0], ["type", "event"]]);
  } catch (e) { $("clock").textContent = "waiting for the life process…"; }
}

async function tickSlow() {
  try {
    const m = await get("/api/metrics?names=" + encodeURIComponent([...DRIVES.map((d) => "drives/" + d), ...LEARN, ...SURPRISE, ...VISION, ...SLOTS, ...COMPUTE, "vision/awake_day_bright_frac", "vision/blank_error_count", "governor/pressure"].join(",")));
    sparkGroup($("vision-sparks"), VISION, m);
    sparkGroup($("slot-sparks"), SLOTS, m);
    const last = (n) => { const r = m[n] || []; return r.length ? r[r.length - 1][2] : null; };
    $("visstats").textContent = `awake daytime frames above the threshold: ${fmt(100 * (last("vision/awake_day_bright_frac") ?? NaN), 1)} % · blank-error frames so far: ${fmt(last("vision/blank_error_count"), 0)}`;
    const dm = {}; DRIVES.forEach((d) => (dm[d] = m["drives/" + d]));
    sparkGroup($("drive-sparks"), DRIVES, dm);
    sparkGroup($("learn-sparks"), LEARN, m);
    sparkGroup($("surprise-sparks"), SURPRISE, m);
    const p = m["governor/pressure"] || [];
    $("compute-gov").textContent = `governor pressure ${fmt(p.length ? p[p.length - 1][2] : 0)} (share of update requests denied by the budget)`;
    sparkGroup($("compute-sparks"), COMPUTE, m);
    table($("sleeps"), await get("/api/table/sleeps?limit=8"), [["body", "body", 0], ["start_world_t", "start", 0], ["end_world_t", "end", 0], ["updates", "updates", 0], ["wm_loss_before", "WM loss before", 2], ["wm_loss_after", "after", 2], ["dreams", "dreams", 0]]);
    table($("bench"), await get("/api/table/benchmarks?limit=12"), [["name", "benchmark"], ["variant", "variant"], ["score", "score", 3], ["passed", "pass", 0]]);
    drawConcepts(await get("/api/concepts"));
    const sm = await get("/api/self");
    const tr = sm.temperament || {};
    $("selfm").innerHTML = `<div class="sub">curriculum stage <b>${sm.curriculum?.stage ?? "–"}</b>${sm.curriculum?.enabled ? "" : " (curriculum off)"} · lives per body ${(sm.lives || []).join(", ")}</div>` +
      `<div class="sub">body-model error ${fmt(sm.body_err, 4)} · interoceptive self-prediction error ${fmt(sm.intero_err, 4)} (prior vs. what the body then sensed)</div>` +
      Object.entries(tr).map(([k, v]) => `<div class="gauge"><span>${k.replace("_", " ")}</span><div class="bar"><div style="width:${Math.round(Math.min(1, Math.max(0, v ?? 0)) * 100)}%"></div></div><span class="num">${fmt(v, 3)}</span></div>`).join("");
    $("adapterwarn").textContent = sm.adapter ? "⚠ " + sm.adapter : "Adapter off: only raw syllables are shown.";
    const sp = sm.adapter ? [["step", "step", 0], ["syllable", "syllable"], ["gloss", "gloss"]] : [["step", "step", 0], ["body", "body", 0], ["syllable", "syllable"]];
    table($("outward"), sm.outward || [], sp);
    table($("innerv"), sm.inner || [], sp);
    const eps = await get("/api/table/episodes?limit=8");
    eps.forEach((e) => { const d = JSON.parse(e.data || "{}"); e.what = Object.entries(d.events || {}).map(([k, n]) => `${k}×${n}`).join(" ") || "–"; e.hunger = d.mean_drives?.hunger; e.mood = d.mean_drives?.mood; });
    table($("episodes"), eps, [["body", "body", 0], ["life", "life", 0], ["kind", "kind"], ["start_world_t", "from (world s)", 0], ["end_world_t", "to", 0], ["ended_by", "ended by"], ["hunger", "mean hunger", 2], ["mood", "mean mood", 2], ["what", "what happened"]]);
  } catch (e) { /* life not ready */ }
}

function drawConcepts(c) {
  const cv = $("concepts"), dpr = window.devicePixelRatio || 1, w = cv.clientWidth, h = cv.clientHeight;
  cv.width = w * dpr; cv.height = h * dpr; const g = cv.getContext("2d"); g.scale(dpr, dpr); g.clearRect(0, 0, w, h);
  if (!c.ready) { g.fillStyle = css("--text-secondary"); g.fillText("concepts form after the first sleep", 8, 20); return; }
  const xs = c.xy.map((p) => p[0]), ys = c.xy.map((p) => p[1]);
  const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)];
  const maxc = Math.max(...c.counts, 1);
  const pts = c.xy.map((p, i) => [12 + ((p[0] - x0) / (x1 - x0 || 1)) * (w - 24), 12 + ((p[1] - y0) / (y1 - y0 || 1)) * (h - 24), i]);
  pts.forEach(([x, y, i]) => {
    g.beginPath(); g.arc(x, y, 4 + 10 * Math.sqrt(c.counts[i] / maxc), 0, 2 * Math.PI);
    g.fillStyle = css("--series-1"); g.fill(); g.lineWidth = 2; g.strokeStyle = css("--surface-1"); g.stroke();
  });
  cv.onmousemove = (e) => {
    const r = cv.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top;
    const near = pts.find(([x, y]) => Math.hypot(x - mx, y - my) < 12);
    if (!near) { tip.style.display = "none"; return; }
    tip.style.display = "block"; tip.style.left = e.clientX + 12 + "px"; tip.style.top = e.clientY + 12 + "px";
    tip.textContent = `concept #${near[2]} · visited ${c.counts[near[2]]}×`;
  };
  cv.onmouseleave = () => { tip.style.display = "none"; };
}

async function loadMemories() {
  const order = $("memorder").value;
  const q = new URLSearchParams({ limit: 30 });
  if (["priority", "recent"].includes(order)) q.set("order", order); else q.set("drive", order);
  if ($("memfrom").value) q.set("min_world_t", $("memfrom").value);
  if ($("memto").value) q.set("max_world_t", $("memto").value);
  const rows = await get("/api/memories?" + q);
  $("mems").innerHTML = rows.length ? rows.map((r) => `<div title="reward ${fmt(r.reward)} · surprise ${fmt(r.surprise)} · priority ${fmt(r.priority)}${r.terminal ? " · DEATH" : ""}"><img src="/api/memory/0/${r.t}.png"><div>t=${fmt(r.world_t, 0)}</div></div>`).join("") : '<span class="sub">no memories yet</span>';
}

document.querySelectorAll("[data-ctl]").forEach((b) => (b.onclick = () => {
  if (b.dataset.ctl === "kill" && !confirm("Checkpoint and stop this life?")) return;
  post("/api/control", { action: b.dataset.ctl });
}));
$("setspeed").onclick = () => post("/api/control", { action: "speed", value: Number($("speed").value) });
document.querySelectorAll("[data-cg]").forEach((b) => (b.onclick = () => post("/api/caregiver", { action: b.dataset.cg })));
$("goto").onclick = () => post("/api/caregiver", { action: "goto", args: { pos: [Number($("gx").value), Number($("gz").value)] } });
$("say").onclick = () => post("/api/caregiver", { action: "say", args: { tokens: $("word").value } });
$("memgo").onclick = loadMemories;

setInterval(tickFast, 500);
setInterval(tickSlow, 3000);
tickFast(); tickSlow(); loadMemories();

// Link to the observatory (its own process and port, by default 8766). Behind Colab's proxy the port is part
// of the host name, so swap it there; otherwise use the same host with the other port.
(function () {
  const a = document.getElementById("obs-link");
  if (!a) return;
  const port = "8766", here = location.port || "8765";
  a.href = location.hostname.includes(here) ? location.href.replace(here, port).split("#")[0]
    : `${location.protocol}//${location.hostname}:${port}/`;
})();
