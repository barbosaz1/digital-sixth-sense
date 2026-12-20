// Small hand-drawn charts (canvas + SVG), no libraries, so the app works offline.
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();

function setup(canvas) {
  const r = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (canvas.width !== Math.round(w * r) || canvas.height !== Math.round(h * r)) {
    canvas.width = Math.round(w * r); canvas.height = Math.round(h * r);
  }
  const ctx = canvas.getContext("2d");
  ctx.setTransform(r, 0, 0, r, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}

/**
 * Score over time.
 * opts: points [[t, p, q?]], t0, t1, thr (number, used when a point has no q), cursor (t), spans [[a,b]] alarm,
 *       gt [[a,b]] annotated truth, labels (fn t -> string)
 */
export function lineChart(canvas, o) {
  const { ctx, w, h } = setup(canvas);
  const L = 34, R = 8, T = 10, B = 22;
  const W = w - L - R, H = h - T - B;
  const t0 = o.t0, t1 = Math.max(o.t1, o.t0 + 1e-6);
  const X = (t) => L + ((t - t0) / (t1 - t0)) * W, Y = (p) => T + (1 - p) * H;
  const line = css("--line"), muted = css("--muted"), red = css("--red"), text = css("--text"), text2 = css("--text-2");
  ctx.font = `10px ${css("--mono")}`; ctx.fillStyle = muted; ctx.textAlign = "right"; ctx.textBaseline = "middle";
  for (const p of [0, 0.5, 1]) {
    ctx.strokeStyle = line; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(L, Y(p) + .5); ctx.lineTo(L + W, Y(p) + .5); ctx.stroke();
    ctx.fillText(p.toFixed(1), L - 6, Y(p));
  }
  for (const [a, b] of o.gt || []) {
    ctx.fillStyle = "rgba(255,255,255,.05)"; ctx.fillRect(X(Math.max(a, t0)), T, Math.max(1, X(Math.min(b, t1)) - X(Math.max(a, t0))), H);
    ctx.fillStyle = muted; ctx.fillRect(X(Math.max(a, t0)), T + H + 2, Math.max(1, X(Math.min(b, t1)) - X(Math.max(a, t0))), 2);
  }
  for (const [a, b] of o.spans || []) {
    ctx.fillStyle = "rgba(255,75,62,.12)"; ctx.fillRect(X(Math.max(a, t0)), T, Math.max(1, X(Math.min(b, t1)) - X(Math.max(a, t0))), H);
  }
  const pts = (o.points || []).filter((d) => d[0] >= t0 - 1 && d[0] <= t1 + 1);
  if (pts.length > 1) {
    // area: gray below threshold, red above (clip per segment)
    ctx.beginPath(); ctx.moveTo(X(pts[0][0]), Y(0));
    for (const d of pts) ctx.lineTo(X(d[0]), Y(d[1]));
    ctx.lineTo(X(pts[pts.length - 1][0]), Y(0)); ctx.closePath();
    const g = ctx.createLinearGradient(0, T, 0, T + H); g.addColorStop(0, "rgba(236,236,240,.16)"); g.addColorStop(1, "rgba(236,236,240,0)");
    ctx.fillStyle = g; ctx.fill();
    ctx.lineWidth = 1.6; ctx.lineJoin = "round";
    for (let i = 1; i < pts.length; i++) {
      const a = pts[i - 1], b = pts[i];
      const q = b[2] ?? o.thr ?? 2;
      ctx.strokeStyle = b[1] > q ? red : text2;
      ctx.beginPath(); ctx.moveTo(X(a[0]), Y(a[1])); ctx.lineTo(X(b[0]), Y(b[1])); ctx.stroke();
    }
    // threshold (may change with the period)
    ctx.setLineDash([4, 3]); ctx.strokeStyle = text; ctx.lineWidth = 1; ctx.beginPath();
    pts.forEach((d, i) => { const q = d[2] ?? o.thr; if (q == null) return; i ? ctx.lineTo(X(d[0]), Y(q)) : ctx.moveTo(X(d[0]), Y(q)); });
    if (pts[0][2] == null && o.thr != null) { ctx.moveTo(L, Y(o.thr)); ctx.lineTo(L + W, Y(o.thr)); }
    ctx.stroke(); ctx.setLineDash([]);
  } else if (o.thr != null) {
    ctx.setLineDash([4, 3]); ctx.strokeStyle = text; ctx.beginPath(); ctx.moveTo(L, Y(o.thr)); ctx.lineTo(L + W, Y(o.thr)); ctx.stroke(); ctx.setLineDash([]);
  }
  if (o.cursor != null && o.cursor >= t0 && o.cursor <= t1) {
    ctx.strokeStyle = text; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(X(o.cursor), T - 4); ctx.lineTo(X(o.cursor), T + H); ctx.stroke();
    ctx.fillStyle = text; ctx.beginPath(); ctx.arc(X(o.cursor), T - 4, 3, 0, 7); ctx.fill();
  }
  ctx.fillStyle = muted; ctx.textAlign = "center"; ctx.textBaseline = "top";
  const n = Math.max(2, Math.min(7, Math.floor(W / 90)));
  for (let i = 0; i <= n; i++) {
    const t = t0 + (i / n) * (t1 - t0);
    ctx.textAlign = i === 0 ? "left" : i === n ? "right" : "center";
    ctx.fillText(o.labels ? o.labels(t) : t.toFixed(0), X(t), T + H + 7);
  }
  return { X, invert: (px) => t0 + ((px - L) / W) * (t1 - t0) };
}

export function sparkline(canvas, values, thr) {
  const { ctx, w, h } = setup(canvas);
  if (!values.length) return;
  const X = (i) => (i / Math.max(1, values.length - 1)) * w, Y = (p) => 2 + (1 - p) * (h - 4);
  if (thr != null) { ctx.setLineDash([2, 3]); ctx.strokeStyle = css("--dim"); ctx.beginPath(); ctx.moveTo(0, Y(thr)); ctx.lineTo(w, Y(thr)); ctx.stroke(); ctx.setLineDash([]); }
  ctx.lineWidth = 1.4;
  for (let i = 1; i < values.length; i++) {
    ctx.strokeStyle = thr != null && values[i] > thr ? css("--red") : css("--text-2");
    ctx.beginPath(); ctx.moveTo(X(i - 1), Y(values[i - 1])); ctx.lineTo(X(i), Y(values[i])); ctx.stroke();
  }
}

// 270° ring with tick marks; the threshold is a white notch.
export function gauge(p, q, alarm) {
  const R = 84, C = 100, a0 = 135, span = 270;
  const pt = (deg, r) => { const a = (deg * Math.PI) / 180; return [C + r * Math.cos(a), C + r * Math.sin(a)]; };
  const arc = (from, to, r) => {
    const [x0, y0] = pt(from, r), [x1, y1] = pt(to, r);
    return `M${x0.toFixed(2)} ${y0.toFixed(2)} A${r} ${r} 0 ${to - from > 180 ? 1 : 0} 1 ${x1.toFixed(2)} ${y1.toFixed(2)}`;
  };
  const v = Math.max(0, Math.min(1, p)), th = Math.max(0, Math.min(1, q ?? 1));
  let ticks = "";
  for (let i = 0; i <= 40; i++) {
    const d = a0 + (i / 40) * span, [x0, y0] = pt(d, R + 9), [x1, y1] = pt(d, R + (i % 5 ? 12 : 15));
    const on = i / 40 <= v;
    ticks += `<line x1="${x0.toFixed(1)}" y1="${y0.toFixed(1)}" x2="${x1.toFixed(1)}" y2="${y1.toFixed(1)}" stroke="${on ? (alarm ? "var(--red)" : "var(--text-2)") : "var(--line-2)"}" stroke-width="1.4"/>`;
  }
  const [qx0, qy0] = pt(a0 + th * span, R - 10), [qx1, qy1] = pt(a0 + th * span, R + 17);
  return `<svg viewBox="0 0 200 200" role="img" aria-label="score ${v.toFixed(2)}, threshold ${th.toFixed(2)}">
    <path d="${arc(a0, a0 + span, R)}" fill="none" stroke="var(--panel-3)" stroke-width="10" stroke-linecap="round"/>
    ${v > 0.002 ? `<path d="${arc(a0, a0 + Math.max(1, v * span), R)}" fill="none" stroke="${alarm ? "var(--red)" : "var(--text)"}" stroke-width="10" stroke-linecap="round"/>` : ""}
    ${ticks}
    <line x1="${qx0.toFixed(1)}" y1="${qy0.toFixed(1)}" x2="${qx1.toFixed(1)}" y2="${qy1.toFixed(1)}" stroke="var(--text)" stroke-width="2.5" stroke-linecap="round"/>
  </svg>`;
}

// Donut with hatched slices (like a printed chart): items [[label, value]]
export function donut(items) {
  const total = items.reduce((s, d) => s + d[1], 0) || 1;
  const pats = [[45, 3], [-45, 3], [0, 3], [90, 4], [45, 5], [-45, 6], [0, 6]];
  let a = -90, defs = "", paths = "";
  items.forEach(([, v], i) => {
    const [ang, gap] = pats[i % pats.length];
    defs += `<pattern id="h${i}" width="${gap}" height="${gap}" patternUnits="userSpaceOnUse" patternTransform="rotate(${ang})"><line x1="0" y1="0" x2="0" y2="${gap}" stroke="${i === 0 ? "var(--text)" : "var(--text-2)"}" stroke-width="1"/></pattern>`;
    const s = (v / total) * 360, e = a + s;
    const p = (deg, r) => [100 + r * Math.cos((deg * Math.PI) / 180), 100 + r * Math.sin((deg * Math.PI) / 180)];
    const [x0, y0] = p(a, 90), [x1, y1] = p(e - 0.01, 90), [x2, y2] = p(e - 0.01, 46), [x3, y3] = p(a, 46);
    const big = s > 180 ? 1 : 0;
    paths += `<path d="M${x0} ${y0} A90 90 0 ${big} 1 ${x1} ${y1} L${x2} ${y2} A46 46 0 ${big} 0 ${x3} ${y3}Z" fill="url(#h${i})" stroke="var(--bg)" stroke-width="2"/>`;
    a = e;
  });
  return `<svg viewBox="0 0 200 200" style="width:100%;max-width:220px;display:block;margin:auto" role="img"><defs>${defs}</defs>${paths}</svg>`;
}
