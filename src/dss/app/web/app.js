// Sixth Sense: CCTV app (vanilla JS, no build step, works offline).
import { t, cls, periodName, num, getLang, setLang } from "./i18n.js";
import { lineChart, sparkline, gauge, donut } from "./charts.js";

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const pref = {
  get(k, d) { try { const v = localStorage.getItem("dss." + k); return v == null ? d : JSON.parse(v); } catch { return d; } },
  set(k, v) { try { localStorage.setItem("dss." + k, JSON.stringify(v)); } catch {} },
};

async function req(method, url, body) {
  const opt = { method, cache: "no-store", headers: {} };
  if (method !== "GET") opt.headers["X-DSS"] = "1";
  if (body !== undefined) { opt.headers["Content-Type"] = "application/json"; opt.body = JSON.stringify(body); }
  const r = await fetch(url, opt);
  const j = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(j.error || r.statusText);
  return j;
}
const api = { get: (u) => req("GET", u), post: (u, b) => req("POST", u, b ?? {}), patch: (u, b) => req("PATCH", u, b), del: (u) => req("DELETE", u) };

// ---------- icons (24px, stroke) ----------
const P = {
  overview: '<rect x="3" y="3" width="7" height="7" rx="1.5"/><rect x="14" y="3" width="7" height="7" rx="1.5"/><rect x="3" y="14" width="7" height="7" rx="1.5"/><rect x="14" y="14" width="7" height="7" rx="1.5"/>',
  live: '<path d="M16 10l5-3v10l-5-3"/><rect x="2" y="6" width="14" height="12" rx="2"/>',
  analyze: '<path d="M12 16V4M7 9l5-5 5 5"/><path d="M4 16v3a2 2 0 002 2h12a2 2 0 002-2v-3"/>',
  cameras: '<path d="M3 7h3l2-3h8l2 3h3v12H3z"/><circle cx="12" cy="13" r="3.5"/>',
  events: '<path d="M18 8a6 6 0 10-12 0c0 7-3 9-3 9h18s-3-2-3-9"/><path d="M13.7 21a2 2 0 01-3.4 0"/>',
  settings: '<path d="M4 21v-7M4 10V3M12 21v-9M12 8V3M20 21v-5M20 12V3M1 14h6M9 8h6M17 16h6"/>',
  about: '<circle cx="12" cy="12" r="9"/><path d="M12 16v-4M12 8h.01"/>',
  plus: '<path d="M12 5v14M5 12h14"/>', trash: '<path d="M3 6h18M8 6V4h8v2M6 6l1 14h10l1-14"/>',
  play: '<path d="M7 4l13 8-13 8z"/>', pause: '<path d="M7 4h4v16H7zM13 4h4v16h-4z"/>',
  back: '<path d="M15 18l-6-6 6-6"/>', up: '<path d="M7 17L17 7M9 7h8v8"/>', down: '<path d="M7 7l10 10M17 9v8H9"/>', flat: '<path d="M4 12h16M14 6l6 6-6 6"/>',
  pulse: '<path d="M3 12h4l3-8 4 16 3-8h4"/>', chart: '<path d="M3 3v18h18"/><path d="M7 15l4-4 3 3 5-6"/>',
  clock: '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>', type: '<path d="M4 7V4h16v3M9 20h6M12 4v16"/>',
  shield: '<path d="M12 3l8 3v6c0 5-3.5 8-8 9-4.5-1-8-4-8-9V6z"/>', grid: '<path d="M3 9h18M3 15h18M9 3v18M15 3v18"/>',
  download: '<path d="M12 4v12M7 11l5 5 5-5M4 20h16"/>', check: '<path d="M5 12l5 5 9-10"/>', webcam: '<circle cx="12" cy="10" r="7"/><circle cx="12" cy="10" r="3"/><path d="M8 21h8M12 17v4"/>',
  donut: '<circle cx="12" cy="12" r="9"/><circle cx="12" cy="12" r="4"/>', list: '<path d="M8 6h13M8 12h13M8 18h13M3 6h.01M3 12h.01M3 18h.01"/>',
};
const icon = (n, s = 18) => `<svg width="${s}" height="${s}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${P[n] || ""}</svg>`;

// ---------- global state ----------
const S = { status: null, tracks: [], events: [], eventsLoaded: false, lastEnd: 0, prevAlarm: {}, now: Date.now() / 1000 };
const PAGES = ["overview", "live", "analyze", "cameras", "events", "settings", "about"];
let page = null;

const fmtTime = (ts, sec = true) => new Date(ts * 1000).toLocaleTimeString(getLang() === "pt" ? "pt-PT" : "en-GB", { hour: "2-digit", minute: "2-digit", ...(sec ? { second: "2-digit" } : {}) });
const fmtDate = (ts) => new Date(ts * 1000).toLocaleString(getLang() === "pt" ? "pt-PT" : "en-GB", { day: "2-digit", month: "short", hour: "2-digit", minute: "2-digit" });
const fmtDur = (s) => { s = Math.max(0, s); const m = Math.floor(s / 60), r = Math.floor(s % 60); return `${m}:${String(r).padStart(2, "0")}`; };
const trendWord = (x) => (x > 0.05 ? ["up", t("rising")] : x < -0.05 ? ["down", t("falling")] : ["", t("steady")]);

function toast(msg, red = false) {
  const d = document.createElement("div"); d.textContent = msg; if (red) d.className = "red";
  $("#toast").appendChild(d); setTimeout(() => d.remove(), 5000);
}

// ---------- alarm feedback (sound, notification, screen reader) ----------
let audio;
function beep() {
  if (!pref.get("sound", true)) return;
  try {
    audio = audio || new AudioContext();
    [0, 0.22].forEach((d) => {
      const o = audio.createOscillator(), g = audio.createGain();
      o.frequency.value = 880; o.type = "square"; g.gain.value = 0.04;
      o.connect(g).connect(audio.destination); o.start(audio.currentTime + d); o.stop(audio.currentTime + d + 0.12);
    });
  } catch {}
}
function onAlarm(tr) {
  const msg = `${t("alarm")} · ${tr.name}`;      // no type here: at the first snippet of an alarm it is still noise
  $("#announce").textContent = msg; toast(msg, true); beep();
  if (pref.get("notify", false) && "Notification" in window && Notification.permission === "granted" && document.hidden) {
    try { new Notification("Sixth Sense", { body: msg, tag: "dss-" + tr.id }); } catch {}
  }
}

// ---------- webcam (this device) ----------
const cam = {
  video: Object.assign(document.createElement("video"), { muted: true, playsInline: true, autoplay: true }),
  canvas: document.createElement("canvas"), stream: null, running: false, state: null, deviceId: pref.get("webcam", null),
  sid: Math.random().toString(36).slice(2, 12),
  async start(deviceId) {
    this.stop();
    const v = { width: { ideal: 1280 }, height: { ideal: 720 } };
    if (deviceId) v.deviceId = { exact: deviceId };
    this.stream = await navigator.mediaDevices.getUserMedia({ video: v, audio: false });
    this.deviceId = deviceId || this.stream.getVideoTracks()[0].getSettings().deviceId; pref.set("webcam", this.deviceId);
    this.video.srcObject = this.stream; await this.video.play().catch(() => {});
    this.running = true; this.loop();
  },
  stop() {
    this.running = false; this.state = null;
    if (this.stream) this.stream.getTracks().forEach((x) => x.stop());
    this.stream = null; this.video.srcObject = null;
  },
  async loop() {
    const step = (S.status?.snippet_s || 0.5333) * 1000;
    this.canvas.width = 512; this.canvas.height = 384;
    const ctx = this.canvas.getContext("2d");
    while (this.running) {
      const t0 = performance.now();
      if (this.video.readyState >= 2) {
        ctx.drawImage(this.video, 0, 0, 512, 384);
        const blob = await new Promise((r) => this.canvas.toBlob(r, "image/jpeg", 0.9));
        try {
          const r = await fetch(`/api/webcam/${this.sid}/frame`, { method: "POST", headers: { "X-DSS": "1", "Content-Type": "image/jpeg" }, body: blob });
          if (r.ok) this.state = await r.json();
        } catch {}
      }
      await sleep(Math.max(0, step - (performance.now() - t0)));
    }
  },
};
window.addEventListener("pagehide", () => cam.stop());

// ---------- polling ----------
async function poll() {
  for (;;) {
    try {
      const s = await api.get(`/api/state?since=${S.lastEnd}`);
      S.tracks = s.tracks; S.now = s.now;
      if (S.status) { S.status.thresholds = s.thresholds; S.status.period_now = s.period; }
      for (const e of s.events) {
        if (!S.events.some((x) => x.id === e.id)) S.events.push(e);
        S.lastEnd = Math.max(S.lastEnd, e.end);
      }
      for (const tr of s.tracks) {
        if (tr.alarm && S.prevAlarm[tr.id] === false) onAlarm(tr);   // only real transitions, not alarms already on at load
        S.prevAlarm[tr.id] = tr.alarm;
      }
      $("#live-badge")?.toggleAttribute("hidden", !s.tracks.some((x) => x.alarm));
      chrome();
      page?.update?.();
    } catch {}
    await sleep(document.hidden ? 2000 : 650);
  }
}
async function loadStatus() {
  for (;;) {
    try {
      S.status = await api.get("/api/status");
      chrome();
      if (S.status.ready) return;
      if (S.status.error) return;
    } catch {}
    await sleep(1000);
  }
}

// ---------- chrome (rail, top bar) ----------
function renderNav() {
  $("#nav").innerHTML = PAGES.map((p, i) => `${i === 5 ? '<div class="sep"></div>' : ""}<a class="nav" href="#/${p}" data-page="${p}" aria-label="${t("nav_" + p)}">${icon(p, 20)}<span class="tip">${t("nav_" + p)} <kbd>${i + 1}</kbd></span>${p === "live" ? '<span class="badge" id="live-badge" hidden></span>' : ""}</a>`).join("");
  $("#lang").textContent = getLang().toUpperCase();
  document.documentElement.lang = getLang();
}
function chrome() {
  const s = S.status, dot = $("#model-dot");
  if (!s) return;
  dot.className = "dot " + (s.ready ? "ok" : s.error ? "bad" : "warn pulse");
  dot.title = s.ready ? `${t("model_ready")} · ${s.device}` : s.error ? `${t("model_error")}: ${s.error}` : t("loading_model");
  const chip = $("#period-chip");
  if (s.ready) {
    const pn = s.period_now, q = s.thresholds?.[pn];
    const forced = s.settings?.override ? ` · ${t("force_period").toLowerCase()}` : "";
    chip.innerHTML = `${icon("clock", 15)} ${t("period")} <b>${esc(periodName(pn))}</b> · ${t("threshold").toLowerCase()} <b>${q != null ? num(q, 3) : "–"}</b>${forced}`;
    chip.classList.toggle("alarm", S.tracks.some((x) => x.alarm));
  } else chip.innerHTML = `<span class="dot warn pulse"></span> ${s.error ? esc(t("model_error")) : t("loading_model")}`;
}
setInterval(() => { $("#clock").textContent = fmtTime(Date.now() / 1000); }, 1000);

// ---------- router ----------
function route() {
  const [name, arg] = (location.hash.replace(/^#\/?/, "") || "overview").split("/");
  const p = PAGES.includes(name) ? name : "overview";
  page?.unmount?.();
  $$("#nav a.nav").forEach((a) => { if (a.dataset.page !== p) a.removeAttribute("aria-current"); else a.setAttribute("aria-current", "page"); });
  $("#title").innerHTML = `${icon(p, 18)} ${t("nav_" + p)}`;
  document.title = `${t("nav_" + p)} · Sixth Sense`;
  const view = $("#view"); view.innerHTML = "";
  page = VIEWS[p](view, arg ? decodeURIComponent(arg) : null) || {};
  page.update?.();
}
window.addEventListener("hashchange", route);

// =====================================================================
// Views
// =====================================================================
const VIEWS = {};

// ---------- Overview ----------
VIEWS.overview = (root) => {
  root.innerHTML = `
  <div class="grid">
    <section class="panel flush"><div class="kpis">
      <div class="kpi"><div class="ph">${icon("live", 16)} ${t("cameras_online")}</div><div class="big num" id="k-cams">–</div><div class="sub" id="k-cams-s"></div></div>
      <div class="kpi"><div class="ph">${icon("events", 16)} ${t("alarms_today")}</div><div class="big num" id="k-alarms">–</div><div class="sub" id="k-alarms-s"></div></div>
      <div class="kpi"><div class="ph">${icon("clock", 16)} ${t("current_period")}</div><div class="big" id="k-period">–</div><div class="sub" id="k-period-s"></div></div>
      <div class="kpi"><div class="ph">${icon("pulse", 16)} ${t("max_risk")}</div><div class="big num" id="k-risk">–</div><div class="sub" id="k-risk-s"></div></div>
    </div></section>
    <div class="grid cols-2-1" style="grid-template-columns:minmax(0,2fr) minmax(0,1fr)">
      <section class="panel"><div class="ph">${icon("chart", 16)} ${t("activity")}<span class="meta">${t("last_2min")}</span></div><div id="o-act"></div></section>
      <section class="panel"><div class="ph">${icon("donut", 16)} ${t("event_types")}<span class="meta">${t("last_7d")}</span></div><div id="o-donut"></div></section>
    </div>
    <div class="grid cols-1-2" style="grid-template-columns:minmax(0,3fr) minmax(0,2fr)">
      <section class="panel"><div class="ph">${icon("grid", 16)} ${t("alarms_by_hour")}<span class="meta">${t("last_7d")}</span></div><div id="o-heat"></div></section>
      <section class="panel"><div class="ph">${icon("list", 16)} ${t("recent_events")}<span class="meta"><a href="#/events">${t("see_all")}</a></span></div><div id="o-recent" class="list"></div></section>
    </div>
  </div>`;
  let eventsKey = "";
  const drawEvents = () => {
    const key = S.events.length + ":" + getLang();
    if (key === eventsKey) return; eventsKey = key;
    const now = Date.now() / 1000, week = S.events.filter((e) => e.start > now - 7 * 86400);
    // donut of types
    const counts = {};
    week.forEach((e) => { const c = e.classes?.[0]?.[0] || "?"; counts[c] = (counts[c] || 0) + 1; });
    const items = Object.entries(counts).sort((a, b) => b[1] - a[1]).slice(0, 6);
    $("#o-donut").innerHTML = items.length ? `${donut(items)}<div class="bars" style="margin-top:16px">${items.map(([c, n], i) => `<div class="bar"><div class="row"><span>${esc(cls(c))}</span><span>${n}</span></div><div class="dots"><i style="width:${(100 * n) / items[0][1]}%"></i></div></div>`).join("")}</div>` : `<div class="empty">${t("no_events")}</div>`;
    // heatmap (weekday x hour), Monday first
    const m = Array.from({ length: 7 }, () => Array(24).fill(0));
    week.forEach((e) => { const d = new Date(e.start * 1000); m[(d.getDay() + 6) % 7][d.getHours()]++; });
    const mx = Math.max(1, ...m.flat());
    const days = getLang() === "pt" ? ["Seg", "Ter", "Qua", "Qui", "Sex", "Sáb", "Dom"] : ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
    const shade = (v) => (v === 0 ? "var(--panel-2)" : v === mx && mx > 1 ? "var(--red)" : `rgba(236,236,240,${(0.15 + 0.75 * (v / mx)).toFixed(2)})`);
    let h = "";
    m.forEach((row, i) => { h += `<div class="lab">${days[i]}</div>` + row.map((v, hr) => `<div class="c" style="background:${shade(v)}" title="${days[i]} ${hr}h: ${v}"></div>`).join(""); });
    h += `<div></div>` + Array.from({ length: 24 }, (_, i) => `<div class="hl" style="text-align:center">${i % 6 === 0 ? i + "h" : ""}</div>`).join("");
    $("#o-heat").innerHTML = `<div class="heat">${h}</div><div class="scale">${t("none")} <i style="background:var(--panel-2)"></i><i style="background:rgba(236,236,240,.3)"></i><i style="background:rgba(236,236,240,.6)"></i><i style="background:rgba(236,236,240,.9)"></i><i style="background:var(--red)"></i> max</div>`;
    // recent
    const rec = S.events.slice(-6).reverse();
    $("#o-recent").innerHTML = rec.length ? rec.map(eventItem).join("") : `<div class="empty">${t("no_events")}</div>`;
    // alarms today vs yesterday
    const d0 = new Date(); d0.setHours(0, 0, 0, 0); const s0 = d0 / 1000;
    const today = S.events.filter((e) => e.start >= s0).length, yest = S.events.filter((e) => e.start >= s0 - 86400 && e.start < s0).length;
    $("#k-alarms").textContent = today;
    const dlt = today - yest;
    $("#k-alarms-s").innerHTML = `<span class="delta ${dlt > 0 ? "up" : dlt < 0 ? "down" : ""}">${dlt > 0 ? "+" : ""}${dlt}</span> ${t("vs_yesterday")}`;
  };
  const update = () => {
    if (!S.status?.ready) return;
    const trs = S.tracks, live = trs.filter((x) => x.status === "live").length;
    $("#k-cams").textContent = `${live}/${trs.length}`;
    $("#k-cams-s").textContent = trs.length ? trs.map((x) => x.name).slice(0, 3).join(" · ") : t("no_cameras");
    const pn = S.status.period_now, per = S.status.settings.schedule.find((p) => p.name === pn);
    $("#k-period").textContent = periodName(pn);
    $("#k-period-s").textContent = per ? `${per.start}h–${per.end}h · ${t("threshold").toLowerCase()} ${num(S.status.thresholds[pn], 3)}` : "";
    const top = [...trs].sort((a, b) => b.p - a.p)[0];
    $("#k-risk").innerHTML = top ? `<span style="color:${top.alarm ? "var(--red)" : "inherit"}">${num(top.p, 2)}</span>` : "–";
    $("#k-risk-s").textContent = top ? `${top.name}${top.alarm ? " · " + t("alarm") : ""}` : t("none");
    const act = $("#o-act");
    const ids = trs.map((x) => x.id).join();
    if (act.dataset.ids !== ids) {
      act.dataset.ids = ids;
      act.innerHTML = trs.length ? trs.map((x) => `<a class="spark" href="#/live/${esc(x.id)}" style="text-decoration:none"><div><div style="font-weight:600;font-size:13px">${esc(x.name)}</div><div class="sub" data-s="${esc(x.id)}"></div></div><canvas data-c="${esc(x.id)}"></canvas><div class="num" data-v="${esc(x.id)}" style="text-align:right;font-weight:600"></div></a>`).join("")
        : `<div class="empty">${t("no_cameras")} <a href="#/cameras">${t("add_camera")}</a> · <a href="#/live">${t("use_device_camera")}</a></div>`;
    }
    trs.forEach((x) => {
      const c = act.querySelector(`[data-c="${CSS.escape(x.id)}"]`); if (!c) return;
      sparkline(c, x.history.map((h) => h[1]), x.q);
      const v = act.querySelector(`[data-v="${CSS.escape(x.id)}"]`); v.textContent = num(x.p, 2); v.style.color = x.alarm ? "var(--red)" : "";
      act.querySelector(`[data-s="${CSS.escape(x.id)}"]`).innerHTML = `<span class="dot ${x.status === "live" ? "ok" : x.status === "error" ? "bad" : "warn"}"></span> ${t(x.status)}${x.alarm ? ` · <span style="color:var(--red)">${t("alarm")}</span>` : ""}`;
    });
    drawEvents();
  };
  ensureEvents().then(() => { eventsKey = ""; update(); });
  return { update };
};

function eventItem(e) {
  const c = e.classes?.[0];
  return `<a class="li" href="#/events/${esc(e.id)}">${e.snapshot ? `<img src="/api/events/${esc(e.id)}.jpg" alt="" loading="lazy">` : '<div class="noimg"></div>'}
    <div><div class="t1">${esc(c ? cls(c[0]) : "—")}</div><div class="t2">${esc(e.source)} · ${fmtDate(e.start)}</div></div>
    <span class="pill red">${num(e.peak, 2)}</span></a>`;
}
async function ensureEvents() {
  if (S.eventsLoaded) return;
  try {
    const r = await api.get("/api/events");
    const have = new Set(S.events.map((e) => e.id));
    r.events.forEach((e) => { if (!have.has(e.id)) S.events.push(e); S.lastEnd = Math.max(S.lastEnd, e.end); });
    S.events.sort((a, b) => a.start - b.start);
    S.eventsLoaded = true;
  } catch {}
}

// ---------- shared pieces ----------
function hud(name, extra = "") {
  return `<div class="hud"><span class="corner a"></span><span class="corner b"></span><span class="corner c"></span><span class="corner d"></span>
    <div class="tl"><span class="tag"><span class="rec"></span>${esc(name)}</span>${extra}</div>
    <div class="tr"><span class="tag" data-hud="clock"></span></div>
    <div class="bl"><span class="tag" data-hud="period"></span></div>
    <div class="br"><span class="tag" data-hud="alarm" hidden></span></div></div>`;
}
function setHud(root, tr, clock) {
  const q = (k) => root.querySelector(`[data-hud="${k}"]`);
  if (q("clock")) q("clock").textContent = clock;
  if (q("period")) q("period").textContent = `${periodName(tr.period)} · q ${num(tr.q, 3)} · p ${num(tr.p, 3)}`;
  const a = q("alarm");
  if (a) { a.hidden = !tr.alarm; a.className = "tag red"; a.textContent = t("alarm"); }
  root.querySelector(".screen")?.classList.toggle("alarm", !!tr.alarm);
}
function liveImage(img, id) {
  let alive = true;
  const next = () => { if (alive) img.src = `/api/cameras/${encodeURIComponent(id)}/snapshot.jpg?_=${Date.now()}`; };
  img.onload = () => setTimeout(next, 120);
  img.onerror = () => setTimeout(next, 1200);
  next();
  return () => { alive = false; img.onload = img.onerror = null; img.removeAttribute("src"); };
}
function classBars(el, classes, active) {
  el.classList.toggle("faded", !active);
  el.innerHTML = (classes || []).slice(0, 4).map(([c, p], i) => `<div class="bar"><div class="row"><span>${esc(cls(c))}</span><span>${Math.round(p * 100)}%</span></div><div class="dots ${active && i === 0 ? "hot" : ""}"><i style="width:${Math.min(100, p * 100)}%"></i></div></div>`).join("");
}
function sidePanels(prefix) {
  return `
  <section class="panel"><div class="ph">${icon("pulse", 16)} ${t("risk")} <span class="meta" id="${prefix}-state"></span></div>
    <div class="gauge"><div id="${prefix}-gauge"></div><div class="center"><div class="big num" id="${prefix}-p">–</div><div class="sub">${t("score")} · ${t("now")}</div></div></div>
    <div class="state-line"><span>${t("threshold")} <b class="num" id="${prefix}-q">–</b></span><span>${t("period")} <b id="${prefix}-per">–</b></span></div></section>
  <section class="panel"><div class="ph">${icon("type", 16)} ${t("prediction")}<span class="meta"><span class="trend" id="${prefix}-trend"></span></span></div>
    <div class="sub" style="margin:-6px 0 12px">${t("likely_type")} · 5 s</div>
    <div class="bars" id="${prefix}-cls"></div><p class="sub" style="margin:12px 0 0">${t("types_hint")}</p></section>`;
}
function updateSide(prefix, { p, q, period, alarm, classes, trend }) {
  $(`#${prefix}-gauge`).innerHTML = gauge(p, q, alarm);
  const pe = $(`#${prefix}-p`); pe.textContent = num(p, 2); pe.style.color = alarm ? "var(--red)" : "";
  $(`#${prefix}-q`).textContent = num(q, 3);
  $(`#${prefix}-per`).textContent = periodName(period);
  $(`#${prefix}-state`).innerHTML = alarm ? `<span class="pill red">${t("alarm")}</span>` : `<span class="pill">${t("calm")}</span>`;
  const [k, w] = trendWord(trend ?? 0);
  const tr = $(`#${prefix}-trend`); if (tr) { tr.className = "trend " + k; tr.innerHTML = `${icon(k || "flat", 15)} ${w}`; }
  classBars($(`#${prefix}-cls`), classes, alarm);
}

// ---------- Live ----------
VIEWS.live = (root, id) => (id ? liveFocus(root, id) : liveGrid(root));

function liveGrid(root) {
  root.innerHTML = `<div class="grid">
    <div style="display:flex;gap:10px;flex-wrap:wrap;align-items:center">
      <button class="btn" id="wc-toggle" type="button">${icon("webcam", 16)} <span></span></button>
      <select class="in" id="wc-dev" style="width:auto;min-width:180px" aria-label="${t("choose_camera")}" hidden></select>
      <span style="flex:1"></span><a class="btn ghost" href="#/cameras">${icon("plus", 16)} ${t("add_camera")}</a>
    </div><div class="tiles" id="tiles"></div></div>`;
  const stops = [];
  const wcBtn = $("#wc-toggle"), dev = $("#wc-dev");
  const label = () => { wcBtn.querySelector("span").textContent = cam.running ? `${t("stop")} · ${t("device_camera")}` : t("use_device_camera"); };
  label();
  const listDevices = async () => {
    try {
      const ds = (await navigator.mediaDevices.enumerateDevices()).filter((d) => d.kind === "videoinput");
      dev.hidden = ds.length < 2;
      dev.innerHTML = ds.map((d, i) => `<option value="${esc(d.deviceId)}" ${d.deviceId === cam.deviceId ? "selected" : ""}>${esc(d.label || "Camera " + (i + 1))}</option>`).join("");
    } catch {}
  };
  wcBtn.onclick = async () => {
    if (cam.running) cam.stop();
    else {
      try { await cam.start(cam.deviceId); } catch (e) { try { await cam.start(null); } catch { toast(t("camera_denied"), true); } }
      listDevices();
    }
    label(); build();
  };
  dev.onchange = async () => { try { await cam.start(dev.value); } catch { toast(t("camera_denied"), true); } build(); };
  if (cam.running) listDevices();
  let ids = null;
  const build = () => {
    stops.splice(0).forEach((f) => f());
    const trs = S.tracks.filter((x) => x.kind === "camera");
    ids = trs.map((x) => x.id).join() + "|" + cam.running;
    const tiles = $("#tiles");
    const items = [];
    if (cam.running) items.push(`<button class="tile" type="button" data-id="webcam" data-href="#/live/webcam"><div class="screen" data-screen="webcam">${hud(t("device_camera"))}</div><div class="foot"><span class="dot ok"></span><span class="name">${t("device_camera")}</span><div class="meter"><i></i><b></b></div><span class="val num">–</span></div></button>`);
    trs.forEach((x) => items.push(`<button class="tile" type="button" data-id="${esc(x.id)}" data-href="#/live/${esc(x.id)}"><div class="screen"><img alt="${esc(x.name)}"><div class="ph-empty" data-empty>${t("connecting")}…</div>${hud(x.name)}</div><div class="foot"><span class="dot"></span><span class="name">${esc(x.name)}</span><div class="meter"><i></i><b></b></div><span class="val num">–</span></div></button>`));
    tiles.innerHTML = items.length ? items.join("") : `<div class="panel empty" style="grid-column:1/-1">${t("no_cameras")}<br><br><a class="btn" href="#/cameras">${icon("plus", 16)} ${t("add_camera")}</a></div>`;
    $$(".tile", tiles).forEach((el) => { el.onclick = () => (location.hash = el.dataset.href); });
    trs.forEach((x) => { const img = tiles.querySelector(`[data-id="${CSS.escape(x.id)}"] img`); stops.push(liveImage(img, x.id)); img.addEventListener("load", () => img.nextElementSibling?.remove(), { once: true }); });
    if (cam.running) { const s = tiles.querySelector('[data-screen="webcam"]'); s.prepend(cam.video); cam.video.play().catch(() => {}); }
  };
  const fill = (el, tr) => {
    if (!el || !tr) return;
    el.classList.toggle("alarm", tr.alarm);
    setHud(el, tr, fmtTime(Date.now() / 1000));
    const m = el.querySelector(".meter i"); m.style.width = `${tr.p * 100}%`; m.classList.toggle("hot", tr.alarm);
    el.querySelector(".meter b").style.left = `calc(${tr.q * 100}% - 1px)`;
    const v = el.querySelector(".val"); v.textContent = num(tr.p, 2); v.classList.toggle("hot", tr.alarm);
    const d = el.querySelector(".foot .dot"); d.className = "dot " + (tr.status === "live" ? "ok" : tr.status === "error" ? "bad" : "warn");
    d.title = tr.error || t(tr.status);
    if (tr.status === "error") { const e = el.querySelector("[data-empty]"); if (e) e.textContent = `${t("error")}: ${tr.error || ""}`; }
  };
  const update = () => {
    const trs = S.tracks.filter((x) => x.kind === "camera");
    if (trs.map((x) => x.id).join() + "|" + cam.running !== ids) build();
    trs.forEach((x) => fill($(`#tiles [data-id="${CSS.escape(x.id)}"]`), x));
    if (cam.running && cam.state) fill($('#tiles [data-id="webcam"]'), cam.state);
  };
  const tick = setInterval(() => cam.running && update(), 300);
  build();
  return { update, unmount: () => { clearInterval(tick); stops.forEach((f) => f()); } };
}

function liveFocus(root, id) {
  const isWeb = id === "webcam";
  root.innerHTML = `<div class="grid">
    <div><a class="btn ghost sm" href="#/live">${icon("back", 15)} ${t("back")}</a></div>
    <div class="focus">
      <div class="grid" style="align-content:start">
        <div class="panel flush"><div class="screen" id="f-screen">${isWeb ? "" : '<img id="f-img" alt="">'}${hud(isWeb ? t("device_camera") : "…")}</div></div>
        <section class="panel"><div class="ph">${icon("chart", 16)} ${t("timeline")}<span class="meta">${t("last_2min")}</span></div><canvas class="chart" id="f-chart"></canvas>
          <div class="legend"><span><i></i>${t("score")}</span><span><i class="dash"></i>${t("threshold")}</span><span><i class="red"></i>${t("alarm")}</span></div></section>
      </div>
      <div class="side">${sidePanels("f")}
        <section class="panel"><div class="ph">${icon("events", 16)} ${t("events_here")}</div><div class="list" id="f-events"></div></section>
      </div>
    </div></div>`;
  let stop = () => {};
  if (isWeb) {
    if (!cam.running) { location.hash = "#/live"; return {}; }
    $("#f-screen").prepend(cam.video); cam.video.play().catch(() => {});
  } else {
    const img = $("#f-img");
    img.src = `/api/cameras/${encodeURIComponent(id)}/mjpeg`;
    stop = () => img.removeAttribute("src");
  }
  let named = false, evKey = "";
  const update = () => {
    const tr = isWeb ? cam.state : S.tracks.find((x) => x.id === id);
    if (!tr) return;
    if (!named) { $("#f-screen .tl .tag").lastChild.textContent = tr.name; $("#title").innerHTML = `${icon("live", 18)} ${esc(tr.name)}`; named = true; }
    setHud($("#f-screen").parentElement, tr, fmtTime(Date.now() / 1000));
    updateSide("f", tr);
    const now = Date.now() / 1000;
    lineChart($("#f-chart"), { points: tr.history, t0: now - 120, t1: now, labels: (x) => `${Math.round(x - now)} s` });
    const evs = S.events.filter((e) => e.source_id === tr.id).slice(-5).reverse();
    const k = evs.map((e) => e.id).join() + getLang();
    if (k !== evKey) { evKey = k; $("#f-events").innerHTML = evs.length ? evs.map(eventItem).join("") : `<div class="empty">${t("no_events")}</div>`; }
  };
  const tick = isWeb ? setInterval(update, 300) : null;
  return { update, unmount: () => { stop(); clearInterval(tick); } };
}

// ---------- Analyse ----------
VIEWS.analyze = (root, id) => (id ? analysis(root, id) : uploads(root));

function uploads(root) {
  root.innerHTML = `<div class="grid cols-2-1" style="grid-template-columns:minmax(0,3fr) minmax(0,2fr)">
    <section class="panel"><label class="drop" id="drop" tabindex="0">${icon("analyze", 34)}<h2>${t("drop_title")}</h2><div class="sub">${t("drop_sub")}</div>
      <input type="file" id="file" accept="video/*,.mkv,.avi,.ts,.flv,.wmv,.3gp" hidden></label>
      <div id="up-progress" hidden><div class="ph" style="margin:16px 0 4px"><span id="up-name"></span><span class="meta" id="up-pct"></span></div><div class="progress"><i id="up-bar" style="width:0"></i></div></div></section>
    <section class="panel"><div class="ph">${icon("list", 16)} ${t("analyses")}</div><div id="jobs"></div></section></div>`;
  const drop = $("#drop"), file = $("#file");
  drop.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); file.click(); } };
  ["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
  ["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
  drop.addEventListener("drop", (e) => e.dataTransfer.files[0] && send(e.dataTransfer.files[0]));
  file.onchange = () => file.files[0] && send(file.files[0]);
  function send(f) {
    $("#up-progress").hidden = false; $("#up-name").textContent = f.name;
    const x = new XMLHttpRequest();
    x.open("POST", "/api/upload"); x.setRequestHeader("X-DSS", "1"); x.setRequestHeader("X-Filename", encodeURIComponent(f.name));
    x.upload.onprogress = (e) => { const p = e.loaded / e.total; $("#up-bar").style.width = `${p * 100}%`; $("#up-pct").textContent = `${t("uploading")} ${Math.round(p * 100)}%`; };
    x.onload = () => {
      let j = {}; try { j = JSON.parse(x.responseText); } catch {}
      if (x.status !== 200) { toast(j.error || "upload failed", true); $("#up-progress").hidden = true; return; }
      location.hash = `#/analyze/${j.job.id}`;
    };
    x.onerror = () => toast("upload failed", true);
    x.send(f);
  }
  const list = async () => {
    try {
      const { jobs } = await api.get("/api/jobs");
      $("#jobs").innerHTML = jobs.length ? jobs.map((j) => `<div class="job"><div><a href="#/analyze/${esc(j.id)}">${esc(j.name)}</a>
        <div class="sub">${fmtDate(j.created)}${j.duration ? " · " + fmtDur(j.duration) : ""} · ${j.status === "error" ? `<span style="color:var(--red)">${esc(j.error)}</span>` : t(j.status)}</div>
        ${j.status !== "done" && j.status !== "error" ? `<div class="progress"><i style="width:${(j.progress || 0) * 100}%"></i></div>` : ""}</div>
        <button class="btn sm ghost danger" data-rm="${esc(j.id)}" aria-label="${t("remove")}">${icon("trash", 15)}</button></div>`).join("") : `<div class="empty">—</div>`;
      $$("[data-rm]").forEach((b) => (b.onclick = async () => { if (confirm(t("confirm_remove"))) { await api.del(`/api/jobs/${b.dataset.rm}`); list(); } }));
    } catch {}
  };
  list();
  const iv = setInterval(list, 1500);
  return { unmount: () => clearInterval(iv) };
}

function analysis(root, id) {
  root.innerHTML = `<div class="grid"><div><a class="btn ghost sm" href="#/analyze">${icon("back", 15)} ${t("back")}</a></div><div id="an"><section class="panel"><div class="ph" id="an-status"></div><div class="progress"><i id="an-bar" style="width:0"></i></div></section></div></div>`;
  let alive = true, cleanup = () => {};
  (async () => {
    let r;
    for (;;) {
      if (!alive) return;
      try { r = await api.get(`/api/jobs/${id}`); } catch (e) { $("#an-status").textContent = e.message; return; }
      const j = r.job;
      $("#title").innerHTML = `${icon("analyze", 18)} ${esc(j.name)}`;
      if (j.status === "done") break;
      if (j.status === "error") { $("#an-status").innerHTML = `<span style="color:var(--red)">${t("error")}: ${esc(j.error)}</span>`; return; }
      $("#an-status").innerHTML = `<span class="dot warn pulse"></span> ${t(j.status)} · ${Math.round((j.progress || 0) * 100)}%`;
      $("#an-bar").style.width = `${(j.progress || 0) * 100}%`;
      await sleep(700);
    }
    if (alive) cleanup = player($("#an"), r.job, r.result);
  })();
  return { unmount: () => { alive = false; cleanup(); } };
}

function player(root, job, res) {
  const st = S.status, snip = res.snippet_s, P = res.p, n = P.length;
  let hour = pref.get("hour", st?.hour_now ?? 12);
  root.innerHTML = `<div class="focus">
    <div class="grid" style="align-content:start">
      <div class="panel flush"><div class="screen" id="a-screen"><video id="a-video" src="/media/jobs/${encodeURIComponent(job.id)}/video.mp4" preload="auto" playsinline></video>${hud(job.name)}</div></div>
      <section class="panel"><div class="ph">${icon("chart", 16)} ${t("timeline")}<span class="meta" id="a-time"></span></div>
        <canvas class="chart" id="a-chart" style="cursor:pointer;height:200px"></canvas>
        <div class="legend"><span><i></i>${t("score")}</span><span><i class="dash"></i>${t("threshold")}</span><span><i class="red"></i>${t("alarm")}</span></div>
        <div class="player-bar"><button class="btn icon" id="a-play" aria-label="play">${icon("play", 16)}</button>
          <span class="time" id="a-clock">0:00 / ${fmtDur(job.duration)}</span><span style="flex:1"></span>
          <button class="btn sm" id="a-next">${t("s_alarm")} <kbd>a</kbd></button>
          <button class="btn sm" id="a-export">${icon("download", 15)} ${t("export")}</button></div></section>
      <section class="panel"><div class="ph">${icon("events", 16)} ${t("alarms_in_video")}<span class="meta" id="a-share"></span></div><div class="scroll-x"><table><thead><tr><th>${t("start_time")}</th><th>${t("duration")}</th><th>${t("peak")}</th><th>${t("type")}</th></tr></thead><tbody id="a-spans"></tbody></table></div></section>
    </div>
    <div class="side">
      <section class="panel"><div class="ph">${icon("clock", 16)} ${t("simulated_hour")}<span class="meta"><b class="num" id="a-hour" style="color:var(--text);font-size:15px"></b></span></div>
        <input type="range" min="0" max="23" step="1" id="a-hr" aria-label="${t("simulated_hour")}"><div class="hours" id="a-hours"></div>
        <p class="sub" style="margin:12px 0 0">${t("hour_hint")} <kbd>,</kbd> <kbd>.</kbd></p></section>
      ${sidePanels("a")}
    </div></div>`;
  const v = $("#a-video"), hr = $("#a-hr");
  const thr = () => {
    const per = st.settings.schedule.find((p) => (p.start < p.end ? hour >= p.start && hour < p.end : hour >= p.start || hour < p.end));
    return { per, q: st.thresholds[per.name] };
  };
  let spans = [];
  const computeSpans = () => {
    const { q } = thr(), hold = st.settings.hold_s ?? 3;
    spans = [];
    let cur = null;
    for (let i = 0; i < n; i++) {
      const tt = i * snip;
      if (P[i] > q) {
        if (cur && tt - cur.end <= hold + 1e-6) { cur.end = tt; cur.peak = Math.max(cur.peak, P[i]); cur.idx.push(i); }
        else { cur = { start: tt, end: tt, peak: P[i], idx: [i] }; spans.push(cur); }
      }
    }
    spans.forEach((s) => {
      s.end += snip;
      const m = new Array(res.cls[0].length).fill(0);
      s.idx.forEach((i) => res.cls[i].forEach((x, k) => (m[k] += x / s.idx.length)));
      const k = m.indexOf(Math.max(...m)); s.type = st.classes[k]; s.typeP = m[k];
    });
    const inAlarm = P.filter((x) => x > q).length / n;
    $("#a-share").textContent = `${Math.round(inAlarm * 100)}% ${t("time_in_alarm")}`;
    $("#a-spans").innerHTML = spans.length ? spans.map((s, i) => `<tr data-i="${i}"><td class="num">${fmtDur(s.start)}</td><td class="num">${(s.end - s.start).toFixed(1)} s</td><td><span class="pill red">${num(s.peak, 2)}</span></td><td>${esc(cls(s.type))} <span class="muted">${Math.round(s.typeP * 100)}%</span></td></tr>`).join("") : `<tr><td colspan="4" class="empty">${t("no_events")}</td></tr>`;
    $$("#a-spans tr[data-i]").forEach((tr) => (tr.onclick = () => { v.currentTime = spans[+tr.dataset.i].start; v.play(); }));
  };
  const setHour = (h) => {
    hour = (h + 24) % 24; pref.set("hour", hour); hr.value = hour;
    const { per, q } = thr();
    $("#a-hour").textContent = `${String(hour).padStart(2, "0")}:00 · ${periodName(per.name)}`;
    $("#a-hours").innerHTML = Array.from({ length: 24 }, (_, i) => `<i class="${per.start < per.end ? (i >= per.start && i < per.end ? "on" : "") : i >= per.start || i < per.end ? "on" : ""}" title="${i}h"></i>`).join("");
    computeSpans(); draw();
  };
  hr.oninput = () => setHour(+hr.value);
  let geo;
  const draw = () => {
    const cur = v.currentTime || 0, i = Math.min(n - 1, Math.floor(cur / snip));
    const { per, q } = thr();
    const pts = P.map((p, k) => [k * snip, p]);
    geo = lineChart($("#a-chart"), { points: pts, thr: q, t0: 0, t1: Math.max(job.duration, n * snip), cursor: cur, spans: spans.map((s) => [s.start, s.end]), labels: fmtDur });
    // causal: the score of snippet i exists from t = i * snip (its frame), never earlier
    const p = i >= 0 ? P[i] : 0, alarm = p > q;
    const k = Math.max(1, Math.round(5 / snip)), lo = Math.max(0, i - k + 1);
    const m = new Array(st.classes.length).fill(0);
    for (let j = lo; j <= i; j++) res.cls[j].forEach((x, c) => (m[c] += x / (i - lo + 1)));
    const classes = m.map((x, c) => [st.classes[c], x]).sort((a, b) => b[1] - a[1]);
    const tk = Math.max(3, Math.round(10 / snip)), ys = P.slice(Math.max(0, i - tk + 1), i + 1);
    let trend = 0;
    if (ys.length >= 3) { const mx = (ys.length - 1) / 2, my = ys.reduce((a, b) => a + b) / ys.length; let a = 0, b = 0; ys.forEach((y, j) => { a += (j - mx) * (y - my); b += (j - mx) ** 2; }); trend = (a / b / snip) * 10; }
    updateSide("a", { p, q, period: per.name, alarm, classes, trend });
    setHud($("#a-screen").parentElement, { p, q, period: per.name, alarm }, `${fmtDur(cur)} / ${fmtDur(job.duration)}`);
    $("#a-clock").textContent = `${fmtDur(cur)} / ${fmtDur(job.duration)}`;
    $("#a-play").innerHTML = icon(v.paused ? "play" : "pause", 16);
    $("#a-time").textContent = `${n} × ${snip.toFixed(3)} s`;
  };
  $("#a-chart").onclick = (e) => { const r = e.target.getBoundingClientRect(); v.currentTime = Math.max(0, geo.invert(e.clientX - r.left)); draw(); };
  $("#a-play").onclick = () => (v.paused ? v.play() : v.pause());
  const nextAlarm = () => { const s = spans.find((x) => x.start > v.currentTime + 0.3) || spans[0]; if (s) { v.currentTime = s.start; v.play(); } };
  $("#a-next").onclick = nextAlarm;
  $("#a-export").onclick = () => {
    const { per, q } = thr();
    const blob = new Blob([JSON.stringify({ video: job.name, duration_s: job.duration, snippet_s: snip, hour, period: per.name, threshold: q,
      alarms: spans.map((s) => ({ start_s: +s.start.toFixed(2), end_s: +s.end.toFixed(2), peak: s.peak, type: s.type, type_p: +s.typeP.toFixed(3) })),
      scores: P, classes: st.classes, class_probs: res.cls }, null, 1)], { type: "application/json" });
    const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(blob), download: job.name.replace(/\.[^.]+$/, "") + "_analysis.json" });
    a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  };
  v.addEventListener("click", () => (v.paused ? v.play() : v.pause()));
  let raf; const loop = () => { draw(); raf = requestAnimationFrame(loop); };
  v.addEventListener("play", () => { cancelAnimationFrame(raf); loop(); });
  v.addEventListener("pause", () => { cancelAnimationFrame(raf); draw(); });
  v.addEventListener("seeked", draw); v.addEventListener("loadeddata", draw);
  page.keys = (e) => {
    if (e.key === " ") { e.preventDefault(); v.paused ? v.play() : v.pause(); }
    else if (e.key === "h") v.currentTime = Math.max(0, v.currentTime - 5);
    else if (e.key === "l") v.currentTime = Math.min(job.duration, v.currentTime + 5);
    else if (e.key === "a") nextAlarm();
    else if (e.key === ",") setHour(hour - 1);
    else if (e.key === ".") setHour(hour + 1);
    else return false;
    draw(); return true;
  };
  const ro = new ResizeObserver(() => draw()); ro.observe($("#a-chart"));
  setHour(hour);
  return () => { cancelAnimationFrame(raf); ro.disconnect(); v.pause(); v.removeAttribute("src"); v.load(); };
}

// ---------- Cameras ----------
const BRANDS = {
  hikvision: { label: "Hikvision / HiLook", port: 554, path: (c) => `/Streaming/Channels/${c}01` },
  dahua: { label: "Dahua / Amcrest / Imou", port: 554, path: (c) => `/cam/realmonitor?channel=${c}&subtype=0` },
  reolink: { label: "Reolink", port: 554, path: (c) => `/h264Preview_${String(c).padStart(2, "0")}_main` },
  tapo: { label: "TP-Link Tapo / Vigi", port: 554, path: () => "/stream1" },
  axis: { label: "Axis", port: 554, path: () => "/axis-media/media.amp" },
  uniview: { label: "Uniview", port: 554, path: () => "/unicast/c1/s0/live" },
  ezviz: { label: "EZVIZ", port: 554, path: () => "/H.264" },
  generic: { label: "ONVIF / RTSP", port: 554, path: () => "/" },
};
VIEWS.cameras = (root) => {
  const allowFiles = S.status?.allow_files;
  root.innerHTML = `<div class="grid cols-2" style="grid-template-columns:minmax(0,1fr) minmax(0,1fr)">
    <section class="panel"><div class="ph">${icon("live", 16)} ${t("cam_list")}</div><div id="cam-list"></div></section>
    <section class="panel"><div class="ph">${icon("plus", 16)} ${t("add_camera")}</div>
      <div class="seg" id="kind" role="group">${["ip", "phone", "usb", "url", ...(allowFiles ? ["demo"] : [])].map((k, i) => `<button type="button" data-k="${k}" aria-pressed="${i === 0}">${t("kind_" + k)}</button>`).join("")}</div>
      <div class="grid" style="margin-top:16px;gap:12px">
        <label class="f">${t("name")}<input class="in" id="c-name" placeholder="${getLang() === "pt" ? "Entrada, Caixa, Armazém…" : "Entrance, Till, Storage…"}" maxlength="60"></label>
        <div id="c-fields" class="grid" style="gap:12px"></div>
        <div class="sub" id="c-help"></div>
        <div style="display:flex;gap:10px;flex-wrap:wrap"><button class="btn" id="c-test" type="button">${icon("check", 15)} ${t("test")}</button><button class="btn primary" id="c-add" type="button">${icon("plus", 15)} ${t("add")}</button></div>
        <div id="c-result" class="sub" aria-live="polite"></div>
      </div></section></div>`;
  let kind = "ip", demo = [];
  const F = (id) => $("#" + id)?.value?.trim() ?? "";
  const fields = () => {
    const box = $("#c-fields"), help = $("#c-help");
    if (kind === "ip") {
      box.innerHTML = `<label class="f">${t("brand")}<select class="in" id="c-brand">${Object.entries(BRANDS).map(([k, b]) => `<option value="${k}">${b.label}</option>`).join("")}</select></label>
        <div class="grid" style="grid-template-columns:2fr 1fr 1fr;gap:12px"><label class="f">${t("ip")}<input class="in" id="c-ip" placeholder="192.168.1.64" inputmode="decimal"></label>
        <label class="f">${t("port")}<input class="in" id="c-port" value="554" inputmode="numeric"></label><label class="f">${t("channel")}<input class="in" id="c-ch" value="1" inputmode="numeric"></label></div>
        <div class="grid" style="grid-template-columns:1fr 1fr;gap:12px"><label class="f">${t("user")}<input class="in" id="c-user" value="admin" autocomplete="off"></label>
        <label class="f">${t("password")}<input class="in" id="c-pass" type="password" autocomplete="new-password"></label></div>
        <label class="f">${t("url_preview")}<input class="in mono" id="c-preview" readonly></label>`;
      help.textContent = t("password_note");
      $$("#c-fields input, #c-fields select").forEach((el) => el.addEventListener("input", preview));
      $("#c-brand").onchange = () => { $("#c-port").value = BRANDS[$("#c-brand").value].port; preview(); };
      preview();
    } else if (kind === "phone") { box.innerHTML = `<label class="f">${t("address")}<input class="in mono" id="c-url" placeholder="http://192.168.1.20:8080/video"></label>`; help.textContent = t("phone_help"); }
    else if (kind === "usb") { box.innerHTML = `<label class="f">${t("address")}<input class="in mono" id="c-url" value="/dev/video0"></label>`; help.textContent = t("usb_help"); }
    else if (kind === "url") { box.innerHTML = `<label class="f">${t("address")}<input class="in mono" id="c-url" placeholder="rtsp://user:password@192.168.1.10:554/stream"></label>`; help.textContent = t("url_help"); }
    else {
      box.innerHTML = `<label class="f">${t("kind_demo")}<select class="in" id="c-url">${demo.map((d) => `<option value="${esc(d.path)}">${esc(d.name)}</option>`).join("")}</select></label>`;
      help.textContent = t("demo_help");
      $("#c-url").onchange = () => { if (!F("c-name")) $("#c-name").placeholder = $("#c-url").selectedOptions[0]?.text || ""; };
    }
    $("#c-result").textContent = "";
  };
  const build = (mask) => {
    if (kind !== "ip") return F("c-url");
    const b = BRANDS[F("c-brand")], ip = F("c-ip"), user = F("c-user"), pass = $("#c-pass").value;
    if (!ip) return "";
    const cred = user ? `${encodeURIComponent(user)}${pass ? ":" + (mask ? "•••" : encodeURIComponent(pass)) : ""}@` : "";
    return `rtsp://${cred}${ip}:${F("c-port") || b.port}${b.path(F("c-ch") || 1)}`;
  };
  const preview = () => { const p = $("#c-preview"); if (p) p.value = build(true); };
  $$("#kind button").forEach((b) => (b.onclick = () => { kind = b.dataset.k; $$("#kind button").forEach((x) => x.setAttribute("aria-pressed", x === b)); fields(); }));
  const result = (html, bad) => { const r = $("#c-result"); r.innerHTML = html; r.style.color = bad ? "var(--red)" : ""; };
  $("#c-test").onclick = async () => {
    const url = build(false); if (!url) return result(t("address") + "?", true);
    result(`<span class="dot warn pulse"></span> ${t("connecting")}…`);
    try { const r = await api.post("/api/cameras/test", { url }); result(`<span class="dot ok"></span> ${t("test_ok")}: ${r.width}×${r.height}, ${r.codec}${r.fps ? ", " + r.fps + " fps" : ""}`); }
    catch (e) { result(esc(e.message), true); }
  };
  $("#c-add").onclick = async () => {
    const url = build(false); if (!url) return result(t("address") + "?", true);
    const name = F("c-name") || (kind === "demo" ? $("#c-url").selectedOptions[0]?.text : "") || (kind === "ip" ? F("c-ip") : "Camera");
    result(`<span class="dot warn pulse"></span> ${t("connecting")}…`);
    try { await api.post("/api/cameras", { name, url }); result(`<span class="dot ok"></span> ${t("saved")}`); $("#c-name").value = ""; if ($("#c-pass")) $("#c-pass").value = ""; list(); }
    catch (e) { result(esc(e.message), true); }
  };
  const list = async () => {
    const r = await api.get("/api/cameras"); demo = r.demo_videos || [];
    if (kind === "demo") fields();
    $("#cam-list").innerHTML = r.cameras.length ? `<div class="scroll-x"><table><thead><tr><th>${t("name")}</th><th>${t("address")}</th><th>${t("enabled")}</th><th></th></tr></thead><tbody>${r.cameras.map((c) => {
      const tr = S.tracks.find((x) => x.id === c.id);
      return `<tr data-id="${esc(c.id)}"><td><span class="dot ${tr?.status === "live" ? "ok" : tr?.status === "error" ? "bad" : c.enabled ? "warn" : ""}" title="${esc(tr?.error || "")}"></span> <b>${esc(c.name)}</b>${tr?.error ? `<div class="sub" style="color:var(--red)">${esc(tr.error)}</div>` : ""}</td>
        <td class="mono muted" style="max-width:260px;overflow-wrap:anywhere">${esc(c.url)}</td>
        <td><input type="checkbox" class="toggle" data-en ${c.enabled ? "checked" : ""} aria-label="${t("enabled")}"></td>
        <td style="white-space:nowrap"><a class="btn sm ghost" href="#/live/${esc(c.id)}">${t("open")}</a> <button class="btn sm ghost danger" data-del aria-label="${t("delete_cam")}">${icon("trash", 15)}</button></td></tr>`;
    }).join("")}</tbody></table></div>` : `<div class="empty">${t("no_cameras")}</div>`;
    $$("#cam-list tr[data-id]").forEach((row) => {
      const id = row.dataset.id;
      row.style.cursor = "default";
      row.querySelector("[data-en]").onchange = async (e) => { await api.patch(`/api/cameras/${id}`, { enabled: e.target.checked }); list(); };
      row.querySelector("[data-del]").onclick = async () => { if (confirm(t("confirm_delete_cam"))) { await api.del(`/api/cameras/${id}`); list(); } };
    });
  };
  fields(); list();
  const iv = setInterval(list, 4000);
  return { unmount: () => clearInterval(iv) };
};

// ---------- Events ----------
VIEWS.events = (root, id) => {
  root.innerHTML = `<section class="panel"><div class="ph">${icon("list", 16)} ${t("events_table")}<span class="meta">
      <select class="in" id="e-src" style="height:32px;width:auto"><option value="">${t("all_sources")}</option></select>
      <a class="btn sm" href="/api/events/export.csv" download>${icon("download", 15)} ${t("export_csv")}</a></span></div>
    <div class="scroll-x"><table><thead><tr><th>${t("snapshot")}</th><th>${t("start_time")}</th><th>${t("source")}</th><th>${t("type")}</th><th>${t("peak")}</th><th>${t("duration")}</th><th>${t("period")}</th></tr></thead><tbody id="e-rows"></tbody></table></div></section>`;
  let key = "";
  const render = () => {
    const src = $("#e-src").value;
    const sources = [...new Set(S.events.map((e) => e.source))];
    const sel = $("#e-src");
    if (sel.options.length - 1 !== sources.length) sel.innerHTML = `<option value="">${t("all_sources")}</option>` + sources.map((s) => `<option ${s === src ? "selected" : ""}>${esc(s)}</option>`).join("");
    const rows = S.events.filter((e) => !src || e.source === src).slice().reverse();
    const k = rows.length + src + getLang(); if (k === key) return; key = k;
    $("#e-rows").innerHTML = rows.length ? rows.map((e) => `<tr data-id="${esc(e.id)}"><td>${e.snapshot ? `<img src="/api/events/${esc(e.id)}.jpg" alt="" loading="lazy">` : ""}</td><td class="num">${fmtDate(e.start)}</td><td>${esc(e.source)}</td>
      <td>${e.classes?.[0] ? `${esc(cls(e.classes[0][0]))} <span class="muted">${Math.round(e.classes[0][1] * 100)}%</span>` : "—"}</td><td><span class="pill red">${num(e.peak, 2)}</span></td><td class="num">${e.duration} s</td><td>${esc(periodName(e.period))}</td></tr>`).join("")
      : `<tr><td colspan="7" class="empty">${t("no_events")}</td></tr>`;
    $$("#e-rows tr[data-id]").forEach((r) => (r.onclick = () => openEvent(r.dataset.id)));
  };
  $("#e-src").onchange = () => { key = ""; render(); };
  ensureEvents().then(() => { render(); if (id) openEvent(id); });
  return { update: render };
};
function openEvent(id) {
  const e = S.events.find((x) => x.id === id); if (!e) return;
  $("#modal-title").textContent = `${e.source} · ${fmtDate(e.start)}`;
  $("#modal-body").innerHTML = `${e.snapshot ? `<img src="/api/events/${esc(e.id)}.jpg" alt="">` : ""}
    <div class="grid" style="grid-template-columns:repeat(auto-fit,minmax(140px,1fr));margin-top:16px;gap:16px">
      <div><div class="sub">${t("peak")}</div><div class="big num" style="color:var(--red)">${num(e.peak, 2)}</div></div>
      <div><div class="sub">${t("duration")}</div><div class="big num">${e.duration} s</div></div>
      <div><div class="sub">${t("period")}</div><div class="big">${esc(periodName(e.period))}</div></div></div>
    <div class="bars" style="margin-top:18px">${(e.classes || []).map(([c, p], i) => `<div class="bar"><div class="row"><span>${esc(cls(c))}</span><span>${Math.round(p * 100)}%</span></div><div class="dots ${i ? "" : "hot"}"><i style="width:${p * 100}%"></i></div></div>`).join("")}</div>`;
  $("#modal").showModal();
}
$("#modal-close").onclick = () => $("#modal").close();
$("#modal").addEventListener("click", (e) => { if (e.target === $("#modal")) $("#modal").close(); });

// ---------- Settings ----------
const A_MIN = Math.log10(0.005), A_MAX = Math.log10(0.3);
const toAlpha = (s) => 10 ** (A_MIN + (s / 100) * (A_MAX - A_MIN));
const toSlider = (a) => Math.round(((Math.log10(a) - A_MIN) / (A_MAX - A_MIN)) * 100);
VIEWS.settings = (root) => {
  const st = S.status;
  if (!st?.ready) { root.innerHTML = `<div class="panel empty">${t("loading_model")}</div>`; return { update: () => S.status?.ready && route() }; }
  let sched = st.settings.schedule.map((p) => ({ ...p }));
  root.innerHTML = `<div class="grid cols-2-1" style="grid-template-columns:minmax(0,2fr) minmax(0,1fr)">
    <section class="panel"><div class="ph">${icon("clock", 16)} ${t("schedule")}</div><p class="sub" style="margin-top:-6px">${t("schedule_hint")}</p>
      <div class="day" id="s-day"></div><div class="ticks">${[0, 3, 6, 9, 12, 15, 18, 21, 24].map((h) => `<span>${h}h</span>`).join("")}</div>
      <div id="s-rows" style="margin-top:10px"></div>
      <div style="display:flex;gap:10px;margin-top:14px;flex-wrap:wrap;align-items:center"><button class="btn" id="s-addp">${icon("plus", 15)} ${t("add_period")}</button><span style="flex:1"></span><span class="sub" id="s-msg"></span><button class="btn primary" id="s-save">${t("save")}</button></div></section>
    <div class="grid" style="align-content:start">
      <section class="panel"><div class="ph">${icon("shield", 16)} ${t("override")}</div><select class="in" id="s-over"></select></section>
      <section class="panel"><div class="ph">${icon("events", 16)} ${t("nav_events")}</div>
        <label class="switch"><span>${t("snapshots")}</span><input type="checkbox" class="toggle" id="s-snap" ${st.settings.snapshots ? "checked" : ""}></label>
        <label class="switch"><span>${t("hold")}</span><input class="in num" id="s-hold" type="number" min="0" max="30" step="0.5" value="${st.settings.hold_s ?? 3}" style="width:80px"></label>
        <label class="switch"><span>${t("sound")}</span><input type="checkbox" class="toggle" id="s-sound" ${pref.get("sound", true) ? "checked" : ""}></label>
        <label class="switch"><span>${t("notifications")}</span><input type="checkbox" class="toggle" id="s-notify" ${pref.get("notify", false) ? "checked" : ""}></label>
        <label class="switch"><span>${t("language")}</span><span class="seg"><button type="button" data-l="pt" aria-pressed="${getLang() === "pt"}">PT</button><button type="button" data-l="en" aria-pressed="${getLang() === "en"}">EN</button></span></label></section>
      <section class="panel"><div class="ph">${icon("about", 16)} ${t("model")}</div>
        <div class="sub">${t("device")}</div><div style="margin-bottom:10px">${esc(st.device)}</div>
        <div class="sub">${t("model")}</div><div style="margin-bottom:10px">${esc(st.model?.model)}</div>
        <div class="sub">${t("calibration")}</div><div>${esc(st.model?.calibration)}</div></section>
    </div></div>`;
  const shades = ["rgba(236,236,240,.85)", "rgba(236,236,240,.45)", "rgba(236,236,240,.2)", "rgba(236,236,240,.65)", "rgba(236,236,240,.3)"];
  const qcache = {};
  const thrFor = async (a) => { const k = a.toFixed(5); if (!(k in qcache)) qcache[k] = (await api.get(`/api/threshold?alpha=${k}`)).threshold; return qcache[k]; };
  const drawDay = () => {
    const owner = Array.from({ length: 24 }, (_, h) => sched.findIndex((p) => (p.start < p.end ? h >= p.start && h < p.end : h >= p.start || h < p.end)));
    let html = "", h = 0;
    while (h < 24) { let e = h; while (e < 24 && owner[e] === owner[h]) e++; const i = owner[h];
      html += `<div style="width:${((e - h) / 24) * 100}%;background:${i < 0 ? "repeating-linear-gradient(135deg,var(--red-soft) 0 6px,transparent 6px 12px)" : shades[i % shades.length]};color:${i >= 0 && i % shades.length === 0 ? "var(--bg)" : "var(--text)"}">${i >= 0 ? esc(periodName(sched[i].name)) : "?"}</div>`; h = e; }
    $("#s-day").innerHTML = html;
  };
  const rows = () => {
    $("#s-rows").innerHTML = sched.map((p, i) => `<div class="period-row" data-i="${i}">
      <label class="f">${t("name")}<input class="in" data-k="name" value="${esc(p.name)}"></label>
      <label class="f">${t("from")}<input class="in num" data-k="start" type="number" min="0" max="23" value="${p.start}"></label>
      <label class="f">${t("to")}<input class="in num" data-k="end" type="number" min="0" max="24" value="${p.end}"></label>
      <label class="f">${t("sensitivity")} <input type="range" min="0" max="100" data-k="alpha" value="${toSlider(p.alpha)}"><span class="meta" data-m></span></label>
      <button class="btn sm ghost danger" data-rm aria-label="${t("remove")}" ${sched.length < 2 ? "disabled" : ""}>${icon("trash", 15)}</button></div>`).join("");
    $$("#s-rows .period-row").forEach((row) => {
      const i = +row.dataset.i;
      const meta = async () => { const a = sched[i].alpha; const q = await thrFor(a); row.querySelector("[data-m]").textContent = `α ${num(a, 3)} · ≈ ${num(a * 60, 1)} ${t("per_hour")} · ${t("threshold").toLowerCase()} ${num(q, 3)}`; };
      row.querySelectorAll("input").forEach((inp) => (inp.oninput = () => {
        const k = inp.dataset.k;
        sched[i][k] = k === "name" ? inp.value : k === "alpha" ? toAlpha(+inp.value) : (+inp.value) % 24;
        drawDay(); if (k === "alpha") meta();
      }));
      row.querySelector("[data-rm]").onclick = () => { sched.splice(i, 1); rows(); drawDay(); };
      meta();
    });
  };
  const over = () => { $("#s-over").innerHTML = `<option value="">${t("use_clock")}</option>` + sched.map((p) => `<option value="${esc(p.name)}" ${st.settings.override === p.name ? "selected" : ""}>${t("force_period")}: ${esc(periodName(p.name))}</option>`).join(""); };
  $("#s-addp").onclick = () => { sched.push({ name: `p${sched.length + 1}`, start: 0, end: 1, alpha: 0.05 }); rows(); drawDay(); };
  const save = async (patch) => {
    try { const r = await api.post("/api/settings", patch); st.settings = r.settings; st.thresholds = r.thresholds; $("#s-msg").textContent = t("saved"); $("#s-msg").style.color = ""; S.status = await api.get("/api/status"); chrome(); }
    catch (e) { $("#s-msg").textContent = e.message; $("#s-msg").style.color = "var(--red)"; }
  };
  $("#s-save").onclick = () => save({ schedule: sched.map((p) => ({ ...p, alpha: +p.alpha.toFixed(5) })) }).then(over);
  $("#s-over").onchange = (e) => save({ override: e.target.value || null });
  $("#s-snap").onchange = (e) => save({ snapshots: e.target.checked });
  $("#s-hold").onchange = (e) => save({ hold_s: +e.target.value });
  $("#s-sound").onchange = (e) => { pref.set("sound", e.target.checked); if (e.target.checked) beep(); };
  $("#s-notify").onchange = async (e) => {
    if (e.target.checked && "Notification" in window && Notification.permission !== "granted") e.target.checked = (await Notification.requestPermission()) === "granted";
    pref.set("notify", e.target.checked);
  };
  $$("[data-l]").forEach((b) => (b.onclick = () => { setLang(b.dataset.l); renderNav(); route(); chrome(); }));
  rows(); drawDay(); over();
  return {};
};

// ---------- About ----------
VIEWS.about = (root) => {
  const pt = getLang() === "pt";
  const steps = pt ? [
    ["Imagem", "De 0,53 em 0,53 s (1 imagem em cada 16, a 30 fps) a aplicação tira uma imagem da câmara ou do vídeo."],
    ["Descrição", "Um modelo de visão (CLIP ViT-B/16) transforma a imagem em 512 números que descrevem a cena."],
    ["Anomalia", "Uma rede causal (TCN) olha para os últimos ~34 s e dá um score de 0 a 1. Só usa o passado: funciona ao vivo."],
    ["Alarme", "Se o score passa o limiar do período atual (aberto, a fechar, fechado), há alarme e fica registado."]]
    : [["Frame", "Every 0.53 s (1 frame in 16 at 30 fps) the app takes one frame from the camera or video."],
      ["Description", "A vision model (CLIP ViT-B/16) turns the frame into 512 numbers that describe the scene."],
      ["Anomaly", "A causal network (TCN) looks at the last ~34 s and gives a score from 0 to 1. It only uses the past, so it works live."],
      ["Alarm", "If the score passes the threshold of the current period (open, closing, closed), an alarm is raised and logged."]];
  root.innerHTML = `<div class="grid">
    <section class="panel"><div class="steps">${steps.map(([h, p], i) => `<div class="step"><div class="n">0${i + 1}</div><h4>${h}</h4><p>${p}</p></div>`).join("")}</div></section>
    <section class="panel prose">${pt ? `
      <h3 style="margin-top:0">O que a «previsão» quer dizer</h3>
      <p>O modelo deteta o que está a acontecer <b>agora</b>, com base nos últimos segundos. Às vezes o score sobe antes do evento (por exemplo, quando alguém se aproxima de uma caixa), mas isto não é uma previsão garantida do futuro. A <b>tendência</b> diz se o risco está a subir ou a descer nos últimos 10 s. O <b>tipo provável</b> só tem sentido durante um alarme.</p>
      <h3>Quão bom é</h3>
      <ul><li>Testado em 290 vídeos de câmaras reais que o modelo nunca viu (UCF-Crime): AUC 0,84 em todas as anomalias e 0,92 em furtos e roubos.</li>
      <li>Num horário de loja fechada, 38 de 44 vídeos de furto dão alarme durante o evento, com ~5% do tempo em alarme em vídeos normais.</li>
      <li>A aplicação calcula as mesmas descrições a partir do vídeo bruto (semelhança 0,99 com as originais) e os mesmos alarmes nesses vídeos.</li></ul>
      <h3>Limites conhecidos</h3>
      <ul><li><b>Viés de cena:</b> o modelo também reage ao tipo de sítio (por exemplo, uma loja à noite), não só ao momento do furto.</li>
      <li>Furtos pequenos e rápidos podem passar sem alarme.</li>
      <li>Foi treinado com vídeo de CCTV de baixa resolução, a maioria de lojas e ruas. Noutros sítios, confirme antes de confiar.</li></ul>
      <h3>Privacidade</h3>
      <p>Tudo corre neste computador: nenhum vídeo, imagem ou palavra-passe sai daqui. O modelo não identifica pessoas nem rostos. Use câmaras apenas onde tem autorização e cumpra a lei de proteção de dados e de videovigilância (aviso visível, tempo de conservação).</p>`
      : `
      <h3 style="margin-top:0">What the “prediction” means</h3>
      <p>The model detects what is happening <b>now</b>, from the last few seconds. Sometimes the score rises before the event (for example, when someone approaches a till), but it is not a guaranteed forecast. The <b>trend</b> says whether the risk is rising or falling over the last 10 s. The <b>likely type</b> only makes sense during an alarm.</p>
      <h3>How good it is</h3>
      <ul><li>Tested on 290 real CCTV videos the model never saw (UCF-Crime): AUC 0.84 on all anomalies and 0.92 on theft and robbery.</li>
      <li>With the closed-store schedule, 38 of 44 theft videos raise an alarm during the event, with ~5% of the time in alarm on normal videos.</li>
      <li>The app computes the same descriptions from raw video (0.99 similarity with the originals) and the same alarms on those videos.</li></ul>
      <h3>Known limits</h3>
      <ul><li><b>Scene bias:</b> the model also reacts to the kind of place (e.g. a shop at night), not only to the moment of the theft.</li>
      <li>Small, quick thefts can pass without an alarm.</li>
      <li>It was trained on low-resolution CCTV, mostly shops and streets. Elsewhere, check before you trust it.</li></ul>
      <h3>Privacy</h3>
      <p>Everything runs on this computer: no video, image or password leaves it. The model does not identify people or faces. Only use cameras where you are allowed to, and follow data-protection and CCTV law (visible notice, retention time).</p>`}</section>
    <section class="panel"><div class="ph">${icon("about", 16)} ${t("shortcuts")}</div>
      <div class="grid" style="grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:10px;font-size:13px">
        <div><kbd>1</kbd>–<kbd>7</kbd> ${t("s_pages")}</div><div><kbd>Esc</kbd> ${t("s_back")}</div><div><kbd>?</kbd> ${t("s_help")}</div>
        <div><kbd>Espaço</kbd> ${t("s_play")}</div><div><kbd>h</kbd> <kbd>l</kbd> ${t("s_seek")}</div><div><kbd>a</kbd> ${t("s_alarm")}</div><div><kbd>,</kbd> <kbd>.</kbd> ${t("s_hour")}</div></div></section></div>`;
  return {};
};

// ---------- keyboard ----------
document.addEventListener("keydown", (e) => {
  if (e.target.closest("input, select, textarea") || e.ctrlKey || e.metaKey || e.altKey) return;
  if ($("#modal").open) return;
  if (page?.keys?.(e)) return;
  if (/^[1-7]$/.test(e.key)) { location.hash = "#/" + PAGES[+e.key - 1]; return; }
  if (e.key === "Escape" && location.hash.split("/").length > 2) { location.hash = location.hash.split("/").slice(0, 2).join("/"); return; }
  if (e.key === "?") location.hash = "#/about";
});
$("#lang").onclick = () => { setLang(getLang() === "pt" ? "en" : "pt"); renderNav(); route(); chrome(); };
document.addEventListener("click", () => { try { audio?.resume(); } catch {} }, { once: true });

// ---------- start ----------
renderNav();
route();
loadStatus().then(() => { route(); poll(); });
