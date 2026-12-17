// Gráficos em Canvas 2D com eixos lineares ou logarítmicos, legenda e dica ao passar o mouse.

export const INK = "#1d1b17";
export const MUTED = "#6f6a60";
export const GRID = "rgba(29,27,23,0.08)";
export const FONT_SANS = '"Inter", system-ui, sans-serif';
export const FONT_MONO = '"JetBrains Mono", ui-monospace, monospace';

const SUP = { "-": "⁻", 0: "⁰", 1: "¹", 2: "²", 3: "³", 4: "⁴", 5: "⁵", 6: "⁶", 7: "⁷", 8: "⁸", 9: "⁹" };
export const sup = (n) => String(n).split("").map((c) => SUP[c] ?? c).join("");
export const pow10 = (e) => `10${sup(e)}`;

const nf = (d) => new Intl.NumberFormat("pt-BR", { maximumFractionDigits: d });
export function fmt(v, d = 2) { return Number.isFinite(v) ? nf(d).format(v) : "—"; }

/** 3,2 × 10¹⁶ ou 4,1 mi / 820 mil para números grandes. */
export function sci(v, digits = 2) {
  if (!Number.isFinite(v)) return "—";
  if (v === 0) return "0";
  const e = Math.floor(Math.log10(Math.abs(v)));
  const m = v / 10 ** e;
  if (Math.abs(m - 1) < 1e-9) return pow10(e);
  return `${nf(digits - 1).format(Number(m.toFixed(digits - 1)))} × ${pow10(e)}`;
}

export function human(v) {
  if (!Number.isFinite(v)) return "—";
  const a = Math.abs(v);
  if (a >= 1e12) return `${fmt(v / 1e12, 1)} tri`;
  if (a >= 1e9) return `${fmt(v / 1e9, 1)} bi`;
  if (a >= 1e6) return `${fmt(v / 1e6, a >= 1e8 ? 0 : 1)} mi`;
  if (a >= 1e3) return `${fmt(v / 1e3, 0)} mil`;
  return fmt(v, 0);
}

function niceLinearTicks(min, max, count = 5) {
  const span = max - min || 1;
  const raw = span / count;
  const p = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map((m) => m * p).find((s) => s >= raw) || 10 * p;
  const ticks = [];
  for (let v = Math.ceil(min / step) * step; v <= max + 1e-12; v += step) ticks.push(Number(v.toPrecision(12)));
  return ticks;
}

function logTicks(min, max) {
  const out = [];
  for (let e = Math.ceil(Math.log10(min)); e <= Math.floor(Math.log10(max)); e++) out.push(10 ** e);
  return out;
}

/**
 * Cria um gráfico. spec = {
 *   x: {log, label, min, max, format}, y: {...},
 *   series: [{label, color, points:[{x,y,...}], line, marker, dash, width, alpha}],
 *   tooltip: (point, series) => html,
 *   overlay: (ctx, X, Y, box) => void   // desenhos extras
 * }
 */
export function chart(canvas, getSpec) {
  const ctx = canvas.getContext("2d");
  const wrap = canvas.parentElement;
  let tip = wrap.querySelector(".tip");
  if (!tip) { tip = document.createElement("div"); tip.className = "tip"; wrap.appendChild(tip); }
  let w = 0, h = 0, cache = null, hover = null;

  function scale(axis, lo, hi) {
    if (axis.log) {
      const a = Math.log10(axis.min), b = Math.log10(axis.max);
      return (v) => lo + ((Math.log10(v) - a) / (b - a)) * (hi - lo);
    }
    return (v) => lo + ((v - axis.min) / (axis.max - axis.min)) * (hi - lo);
  }

  function autoRange(spec) {
    for (const k of ["x", "y"]) {
      const ax = spec[k];
      if (ax.min != null && ax.max != null) continue;
      const vals = spec.series.flatMap((s) => s.points.map((p) => p[k])).filter((v) => Number.isFinite(v) && (!ax.log || v > 0));
      let lo = Math.min(...vals), hi = Math.max(...vals);
      if (ax.log) { lo = lo / 1.4; hi = hi * 1.4; } else { const pad = (hi - lo) * 0.08 || 0.1; lo -= pad; hi += pad; }
      ax.min ??= lo; ax.max ??= hi;
    }
  }

  function draw() {
    const spec = getSpec();
    autoRange(spec);
    const dpr = Math.min(devicePixelRatio || 1, 2);
    const r = canvas.getBoundingClientRect();
    w = r.width; h = r.height;
    canvas.width = Math.round(w * dpr); canvas.height = Math.round(h * dpr);
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);
    const box = { l: 62, r: 26, t: 14, b: 46 };
    const X = scale(spec.x, box.l, w - box.r);
    const Y = scale(spec.y, h - box.b, box.t);

    // grade e rótulos
    ctx.font = `11px ${FONT_MONO}`;
    ctx.lineWidth = 1;
    const xt = spec.x.ticks || (spec.x.log ? logTicks(spec.x.min, spec.x.max) : niceLinearTicks(spec.x.min, spec.x.max, w < 480 ? 4 : 6));
    const yt = spec.y.ticks || (spec.y.log ? logTicks(spec.y.min, spec.y.max) : niceLinearTicks(spec.y.min, spec.y.max, 5));
    const fx = spec.x.format || ((v) => (spec.x.log ? pow10(Math.round(Math.log10(v))) : fmt(v, 2)));
    const fy = spec.y.format || ((v) => (spec.y.log ? pow10(Math.round(Math.log10(v))) : fmt(v, 2)));
    ctx.fillStyle = MUTED;
    ctx.textAlign = "center";
    for (const v of xt) {
      const x = X(v);
      ctx.strokeStyle = GRID; ctx.beginPath(); ctx.moveTo(x, box.t); ctx.lineTo(x, h - box.b); ctx.stroke();
      ctx.fillText(fx(v), x, h - box.b + 16);
    }
    ctx.textAlign = "right";
    for (const v of yt) {
      const y = Y(v);
      ctx.strokeStyle = GRID; ctx.beginPath(); ctx.moveTo(box.l, y); ctx.lineTo(w - box.r, y); ctx.stroke();
      ctx.fillText(fy(v), box.l - 8, y + 4);
    }
    ctx.strokeStyle = "rgba(29,27,23,0.45)";
    ctx.beginPath(); ctx.moveTo(box.l, box.t); ctx.lineTo(box.l, h - box.b); ctx.lineTo(w - box.r, h - box.b); ctx.stroke();
    ctx.font = `12px ${FONT_SANS}`;
    ctx.fillStyle = INK;
    ctx.textAlign = "center";
    ctx.fillText(spec.x.label || "", (box.l + w - box.r) / 2, h - 8);
    ctx.save(); ctx.translate(14, (box.t + h - box.b) / 2); ctx.rotate(-Math.PI / 2);
    ctx.fillText(spec.y.label || "", 0, 0); ctx.restore();

    ctx.save();
    ctx.beginPath(); ctx.rect(box.l, box.t, w - box.l - box.r, h - box.t - box.b); ctx.clip();
    const placed = [];
    for (const s of spec.series) {
      const pts = s.points.filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y) && (!spec.x.log || p.x > 0) && (!spec.y.log || p.y > 0));
      ctx.globalAlpha = hover && hover.series !== s && s.dimOnHover !== false ? 0.25 : (s.alpha ?? 1);
      if (s.line !== false && pts.length > 1) {
        ctx.strokeStyle = s.color; ctx.lineWidth = s.width || 2; ctx.setLineDash(s.dash || []);
        ctx.beginPath();
        pts.forEach((p, i) => (i ? ctx.lineTo(X(p.x), Y(p.y)) : ctx.moveTo(X(p.x), Y(p.y))));
        ctx.stroke(); ctx.setLineDash([]);
      }
      if (s.marker) {
        for (const p of pts) {
          const x = X(p.x), y = Y(p.y), r = p.r || s.radius || 4;
          ctx.fillStyle = s.color;
          if (s.marker === "star") star(ctx, x, y, r + 3);
          else if (s.marker === "ring") { ctx.strokeStyle = s.color; ctx.lineWidth = 2; ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.stroke(); }
          else { ctx.beginPath(); ctx.arc(x, y, r, 0, Math.PI * 2); ctx.fill(); ctx.strokeStyle = "#fbf8f1"; ctx.lineWidth = 1.2; ctx.stroke(); }
          placed.push({ x, y, p, s });
        }
      } else if (s.hoverable !== false) {
        for (const p of pts) placed.push({ x: X(p.x), y: Y(p.y), p, s });
      }
    }
    ctx.globalAlpha = 1;
    if (spec.overlay) spec.overlay(ctx, X, Y, { ...box, w, h });
    ctx.restore();
    cache = { placed, spec };
  }

  function star(c, x, y, r) {
    c.beginPath();
    for (let i = 0; i < 10; i++) {
      const a = (i * Math.PI) / 5 - Math.PI / 2;
      const rr = i % 2 ? r * 0.45 : r;
      i ? c.lineTo(x + Math.cos(a) * rr, y + Math.sin(a) * rr) : c.moveTo(x + Math.cos(a) * rr, y + Math.sin(a) * rr);
    }
    c.closePath(); c.fill();
    c.strokeStyle = "#fbf8f1"; c.lineWidth = 1; c.stroke();
  }

  function onMove(ev) {
    if (!cache) return;
    const r = canvas.getBoundingClientRect();
    const mx = ev.clientX - r.left, my = ev.clientY - r.top;
    let best = null, bd = 18 * 18;
    for (const q of cache.placed) {
      const d = (q.x - mx) ** 2 + (q.y - my) ** 2;
      if (d < bd) { bd = d; best = q; }
    }
    const prev = hover;
    hover = best ? { series: best.s } : null;
    if ((prev?.series) !== (hover?.series)) draw();
    if (best && cache.spec.tooltip) {
      tip.innerHTML = cache.spec.tooltip(best.p, best.s);
      tip.style.display = "block";
      const tx = Math.min(best.x + 14, w - tip.offsetWidth - 6);
      const ty = Math.max(6, best.y - tip.offsetHeight - 10);
      tip.style.transform = `translate(${tx}px, ${ty}px)`;
    } else tip.style.display = "none";
  }
  canvas.addEventListener("mousemove", onMove);
  canvas.addEventListener("mouseleave", () => { hover = null; tip.style.display = "none"; draw(); });
  new ResizeObserver(() => draw()).observe(canvas);
  draw();
  return { redraw: draw };
}

/** Paleta sequencial (do menor ao maior modelo): amarelo → laranja → vermelho → roxo → azul-escuro. */
const SEQ = ["#e9b949", "#e8973a", "#de6f31", "#c94a3a", "#a83a5a", "#7d3a78", "#55408a", "#2e4a8f", "#173f6e"];
export function sizeColor(i, n) {
  if (n <= 1) return SEQ[4];
  const t = i / (n - 1);
  return SEQ[Math.round(t * (SEQ.length - 1))];
}
export const BUDGET_COLORS = ["#e9b949", "#de6f31", "#a83a5a", "#55408a", "#173f6e", "#2f7d6d"];
