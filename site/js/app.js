import { BUDGET_COLORS, FONT_MONO, INK, MUTED, chart, fmt, human, pow10, sci, sizeColor } from "./chart.js";

const $ = (s) => document.querySelector(s);
const data = await fetch("data/results.json").then((r) => r.json());

const runs = data.runs;
const P = (r) => r.params_total ?? r.params; // total de parâmetros (com embeddings)
const shapes = [...new Map(runs.map((r) => [r.shape.name, r])).values()].sort((a, b) => P(a) - P(b));
const shapeIndex = new Map(shapes.map((r, i) => [r.shape.name, i]));
const colorOf = (r) => sizeColor(shapeIndex.get(r.shape.name), shapes.length);
const budgets = [...new Set(runs.map((r) => r.compute))].sort((a, b) => a - b);
const budgetColor = (c) => BUDGET_COLORS[budgets.indexOf(c) % BUDGET_COLORS.length];
const lossTicks = (lo, hi) => [2, 2.5, 3, 3.5, 4, 4.5, 5, 6, 7, 8, 10].filter((v) => v >= lo && v <= hi);

// ------------------------------------------------------------------ cabeçalho
$("#simBanner").hidden = !data.simulated;
const longNum = (v) => (v >= 1e6 ? `${fmt(v / 1e6, 0)} milhões` : `${fmt(v / 1e3, 0)} mil`);
$("#hRuns").textContent = String(runs.length);
$("#hSmall").textContent = longNum(P(shapes[0])).replace(/^1 milhões/, "1 milhão");
$("#hBig").textContent = longNum(P(shapes.at(-1)));
$("#genDate").textContent = data.simulated ? "prévia com dados simulados" : `resultados de ${data.generated_at}`;
const a2 = data.approach2, a3 = data.approach3;
const kpis = [
  [String(runs.length), "modelos treinados do zero"],
  [sci(data.summary.total_flops, 2), "FLOPs no total"],
  [data.summary.gpu_hours ? `${fmt(data.summary.gpu_hours, 1)} h` : "—", "de GPU (Kaggle T4)"],
  [a2.n_opt_law ? fmt(a2.n_opt_law.exponent, 2) : "—", "expoente do tamanho ótimo (Chinchilla 0,49 · Kaplan 0,73)"],
];
$("#kpis").innerHTML = kpis.map(([v, l]) => `<div class="kpi"><b>${v}</b><span>${l}</span></div>`).join("");

// ------------------------------------------------------------------ Figura 1: curvas de treino
{
  const allLoss = runs.flatMap((r) => r.evals.map((e) => e.loss));
  const ymin = Math.max(1, Math.min(...allLoss) * 0.95);
  const ymax = Math.min(12, Math.max(...allLoss) * 1.02);
  chart($("#cv1"), () => ({
    x: { log: true, label: "computação gasta (FLOPs)" },
    y: { log: true, min: ymin, max: ymax, ticks: lossTicks(ymin, ymax), format: (v) => fmt(v, 1), label: "perda de validação (nats/token)" },
    series: [
      ...runs.map((r) => ({
        label: r.run_id, color: colorOf(r), width: 1.6, alpha: 0.85,
        points: r.evals.map((e) => ({ x: e.flops, y: e.loss, run: r })),
      })),
      { label: "fronteira", color: INK, width: 2.4, dash: [6, 4], hoverable: false, dimOnHover: false,
        points: data.envelope.map((e) => ({ x: e.flops, y: e.val_loss })) },
    ],
    tooltip: (p) => p.run ? `<b>${p.run.shape.name}</b> · ${human(P(p.run))} parâmetros<br>orçamento ${sci(p.run.compute)} FLOPs<br>perda ${fmt(p.y, 3)} em ${sci(p.x)} FLOPs` : "",
  }));
  $("#lg1").innerHTML = shapes.map((r) => `<span><i style="background:${colorOf(r)}"></i>${r.shape.name} · ${human(P(r))}</span>`).join("")
    + `<span><i class="line" style="background:${INK}"></i>fronteira eficiente</span>`;
}

// ------------------------------------------------------------------ Figura 2: IsoFLOP
{
  const fits = a2.isoflops || [];
  const losses = runs.map((r) => r.final_val_loss);
  chart($("#cv2"), () => ({
    x: { log: true, label: "parâmetros do modelo (N, total)", format: (v) => human(v) },
    y: { min: Math.min(...losses) - 0.15, max: Math.max(...losses) + 0.15, label: "perda final de validação", format: (v) => fmt(v, 1) },
    series: [
      ...fits.map((f) => {
        const xs = runs.filter((r) => r.compute === f.compute).map((r) => Math.log10(P(r)));
        const lo = Math.min(...xs) - 0.15, hi = Math.max(...xs) + 0.15;
        const pts = [];
        for (let i = 0; i <= 60; i++) {
          const x = lo + ((hi - lo) * i) / 60;
          pts.push({ x: 10 ** x, y: f.coeffs[0] * x * x + f.coeffs[1] * x + f.coeffs[2] });
        }
        return { label: `fit ${f.compute}`, color: budgetColor(f.compute), width: 1.8, alpha: 0.7, points: pts, hoverable: false };
      }),
      ...budgets.map((c) => ({
        label: `C ${c}`, color: budgetColor(c), line: false, marker: "dot", radius: 5,
        points: runs.filter((r) => r.compute === c).map((r) => ({ x: P(r), y: r.final_val_loss, run: r })),
      })),
      { label: "ótimos", color: INK, line: false, marker: "star", radius: 5,
        points: fits.map((f) => ({ x: f.n_opt, y: f.loss_opt, fit: f })) },
    ],
    tooltip: (p) => p.run
      ? `<b>${p.run.shape.name}</b> · ${human(P(p.run))} parâmetros<br>${human(p.run.tokens)} tokens (${fmt(p.run.tokens / P(p.run), 0)} por parâmetro)<br>perda final <b>${fmt(p.y, 3)}</b>`
      : p.fit ? `ótimo para ${sci(p.fit.compute)} FLOPs<br><b>${human(p.fit.n_opt)}</b> parâmetros e <b>${human(p.fit.d_opt)}</b> tokens${p.fit.at_edge ? "<br>(fora da faixa medida)" : ""}` : "",
  }));
  $("#lg2").innerHTML = budgets.map((c) => `<span><i style="background:${budgetColor(c)}"></i>${sci(c)} FLOPs</span>`).join("")
    + `<span>★ tamanho ótimo</span>`;
}

// ------------------------------------------------------------------ Figura 3: N e D ótimos
{
  const fits = (a2.isoflops || []).filter((f) => !f.at_edge);
  const cs = fits.map((f) => f.compute);
  const range = [Math.min(...cs) / 2, Math.max(...cs) * 2];
  const lawLine = (law) => [range[0], range[1]].map((c) => ({ x: c, y: law.coef * c ** law.exponent }));
  const refLine = (pts, slope) => {
    if (!pts.length) return [];
    const mx = Math.exp(pts.reduce((s, p) => s + Math.log(p.x), 0) / pts.length);
    const my = Math.exp(pts.reduce((s, p) => s + Math.log(p.y), 0) / pts.length);
    return range.map((c) => ({ x: c, y: my * (c / mx) ** slope }));
  };
  const panel = (canvas, key, law, label, color) => {
    const pts = fits.map((f) => ({ x: f.compute, y: f[key], fit: f }));
    chart(canvas, () => ({
      x: { log: true, min: range[0], max: range[1], label: "computação (FLOPs)" },
      y: { log: true, label, format: (v) => human(v) },
      series: [
        { label: "Chinchilla", color: MUTED, dash: [5, 5], width: 1.5, points: refLine(pts, 0.5), hoverable: false },
        ...(law ? [{ label: "ajuste", color, width: 2.2, points: lawLine(law), hoverable: false }] : []),
        { label: "ótimos", color, line: false, marker: "dot", radius: 6, points: pts },
      ],
      tooltip: (p) => p.fit ? `${sci(p.x)} FLOPs → <b>${human(p.y)}</b>` : "",
    }));
  };
  panel($("#cv3a"), "n_opt", a2.n_opt_law, "parâmetros ótimos (N)", "#c94a3a");
  panel($("#cv3b"), "d_opt", a2.d_opt_law, "tokens ótimos (D)", "#2e4a8f");
  const ci = (law) => (law?.ci95 ? `IC 95%: ${fmt(law.ci95[0], 2)} a ${fmt(law.ci95[1], 2)}` : "");
  const ratio = a2.tokens_per_param?.length ? a2.tokens_per_param[Math.floor(a2.tokens_per_param.length / 2)] : null;
  $("#laws").innerHTML = a2.n_opt_law ? `
    <div><span>N ótimo (total) ∝ C^a</span><b>a = ${fmt(a2.n_opt_law.exponent, 2)}</b><small>${ci(a2.n_opt_law)} · Chinchilla 0,49</small></div>
    <div><span>D ótimo ∝ C^b</span><b>b = ${fmt(a2.d_opt_law.exponent, 2)}</b><small>${ci(a2.d_opt_law)} · Chinchilla 0,51</small></div>
    <div><span>Tokens por parâmetro no ótimo</span><b>≈ ${fmt(ratio, 0)}</b><small>mediana dos orçamentos · Chinchilla ≈ 20</small></div>` : "";
}

// ------------------------------------------------------------------ Kaplan × Chinchilla
{
  const ne = data.approach2_non_embedding;
  if (ne?.n_opt_law && a2.n_opt_law) {
    const tot = (a2.isoflops || []).filter((f) => !f.at_edge);
    const non = (ne.isoflops || []).filter((f) => !f.at_edge);
    const cs = tot.map((f) => f.compute);
    const range = [Math.min(...cs) / 2, Math.max(...cs) * 2];
    const line = (law) => range.map((c) => ({ x: c, y: law.coef * c ** law.exponent }));
    const anchor = (fits, slope) => {
      const mx = Math.exp(fits.reduce((s, f) => s + Math.log(f.compute), 0) / fits.length);
      const my = Math.exp(fits.reduce((s, f) => s + Math.log(f.n_opt), 0) / fits.length);
      return range.map((c) => ({ x: c, y: my * (c / mx) ** slope }));
    };
    chart($("#cvK"), () => ({
      x: { log: true, min: range[0], max: range[1], label: "computação (FLOPs)" },
      y: { log: true, label: "parâmetros ótimos (N)", format: (v) => human(v) },
      series: [
        { label: "Kaplan", color: "#9a948a", dash: [2, 4], width: 1.5, points: anchor(tot, data.references.kaplan_a), hoverable: false },
        { label: "Chinchilla", color: "#9a948a", dash: [8, 5], width: 1.5, points: anchor(tot, data.references.chinchilla_a), hoverable: false },
        { label: "sem embeddings", color: "#8c867b", width: 2, points: line(ne.n_opt_law), hoverable: false },
        { label: "total", color: "#c94a3a", width: 2.4, points: line(a2.n_opt_law), hoverable: false },
        { label: "ótimos sem embeddings", color: "#8c867b", line: false, marker: "dot", radius: 5, points: non.map((f) => ({ x: f.compute, y: f.n_opt, f, kind: "sem embeddings" })) },
        { label: "ótimos total", color: "#c94a3a", line: false, marker: "dot", radius: 6, points: tot.map((f) => ({ x: f.compute, y: f.n_opt, f, kind: "total" })) },
      ],
      tooltip: (p) => p.f ? `${sci(p.x)} FLOPs · contagem ${p.kind}<br>tamanho ótimo <b>${human(p.y)}</b>` : "",
    }));
    const ci = (law) => (law?.ci95 ? `IC 95%: ${fmt(law.ci95[0], 2)} a ${fmt(law.ci95[1], 2)}` : "");
    const ratios = (a2.tokens_per_param || []).map((v) => fmt(v, 0));
    $("#kap").innerHTML = `
      <div><span>Sem embeddings (como Kaplan)</span><b>a = ${fmt(ne.n_opt_law.exponent, 2)}</b><small>${ci(ne.n_opt_law)} · Kaplan: 0,73</small></div>
      <div><span>Total de parâmetros (como Chinchilla)</span><b>a = ${fmt(a2.n_opt_law.exponent, 2)}</b><small>${ci(a2.n_opt_law)} · Chinchilla: 0,49</small></div>
      <div><span>Tokens por parâmetro no ótimo</span><b>${ratios.join(" → ")}</b><small>do menor ao maior orçamento · Chinchilla ≈ 20</small></div>`;
    $("#kapNote").innerHTML = `Com os mesmos ${runs.length} treinos, só trocar a forma de contar os parâmetros muda o expoente de <b>${fmt(ne.n_opt_law.exponent, 2)}</b> (perto de Kaplan) para <b>${fmt(a2.n_opt_law.exponent, 2)}</b>, e os intervalos de confiança quase não se sobrepõem. Isso reproduz, em português e em miniatura, a explicação de Pearce &amp; Song (2024). O que sobra de diferença para 0,49 é compatível com Porian et al. (2024): corrigindo a contagem de FLOPs e o aquecimento, eles chegaram a 0,60, e só o ajuste do otimizador em cada escala os levou ao Chinchilla.`;
  }
}

// ------------------------------------------------------------------ Figura 4: L(N, D) e calculadora
{
  $("#eq3").innerHTML = `L(N, D) = ${fmt(a3.E, 2)} + ${fmt(a3.A, 0)} / N<sup>${fmt(a3.alpha, 2)}</sup> + ${fmt(a3.B, 0)} / D<sup>${fmt(a3.beta, 2)}</sup>
    <small>ajustada em ${runs.length} treinos, com N = total de parâmetros · erro médio de ${fmt(100 * a3.mean_rel_error, 1)}% · Chinchilla: α = 0,34, β = 0,28.<br>O β alto indica que o termo dos dados ainda está pouco determinado com estes treinos.</small>`;
  const predict = (N, D) => a3.E + a3.A / N ** a3.alpha + a3.B / D ** a3.beta;
  const alloc = (C) => {
    const n = a3.G * (C / 6) ** a3.a;
    const d = (C / 6) ** a3.b / a3.G;
    return { n, d, loss: predict(n, d) };
  };
  const st = { C: 1e18 };
  const xr = [1e5, 1e11], yr = [1e7, 1e13];
  const lMin = predict(xr[1], yr[1]), lMax = predict(xr[0], yr[0]);
  const ramp = (t) => {
    const stops = [[23, 63, 110], [85, 64, 138], [201, 74, 58], [233, 185, 73], [251, 245, 225]];
    const x = Math.min(0.9999, Math.max(0, t)) * (stops.length - 1);
    const i = Math.floor(x), f = x - i;
    return stops[i].map((c, k) => Math.round(c + (stops[i + 1][k] - c) * f));
  };
  const plot = chart($("#cv4"), () => {
    const path = [];
    for (let e = 13; e <= 24; e += 0.25) { const a = alloc(10 ** e); path.push({ x: a.n, y: a.d }); }
    const cur = alloc(st.C);
    return {
      x: { log: true, min: xr[0], max: xr[1], label: "parâmetros (N)", format: (v) => human(v) },
      y: { log: true, min: yr[0], max: yr[1], label: "tokens de treino (D)", format: (v) => human(v) },
      series: [
        { label: "ótimo", color: "#d99a2b", width: 3, points: path, hoverable: false, dimOnHover: false },
        { label: "você", color: INK, line: false, marker: "star", radius: 6, points: [{ x: cur.n, y: cur.d, cur }] },
        { label: "treinos", color: "#fff", line: false, marker: "ring", radius: 3.5, points: runs.map((r) => ({ x: P(r), y: r.tokens, run: r })) },
      ],
      tooltip: (p) => p.cur ? `<b>${human(p.x)}</b> parâmetros<br><b>${human(p.y)}</b> tokens<br>perda prevista ${fmt(p.cur.loss, 3)}`
        : p.run ? `${p.run.run_id}<br>perda medida ${fmt(p.run.final_val_loss, 3)} · prevista ${fmt(predict(p.x, p.y), 3)}` : "",
      overlay: (ctx, X, Y, box) => {
        // mapa de calor da perda prevista, desenhado por trás (destination-over)
        ctx.save();
        ctx.globalCompositeOperation = "destination-over";
        const cols = 70, rows = 60;
        const lx = [Math.log10(xr[0]), Math.log10(xr[1])], ly = [Math.log10(yr[0]), Math.log10(yr[1])];
        for (let i = 0; i < cols; i++) {
          for (let j = 0; j < rows; j++) {
            const n = 10 ** (lx[0] + ((i + 0.5) / cols) * (lx[1] - lx[0]));
            const d = 10 ** (ly[0] + ((j + 0.5) / rows) * (ly[1] - ly[0]));
            const t = (Math.log(predict(n, d)) - Math.log(lMin)) / (Math.log(lMax) - Math.log(lMin));
            const [r, g, b] = ramp(t);
            ctx.fillStyle = `rgb(${r},${g},${b})`;
            const x0 = X(10 ** (lx[0] + (i / cols) * (lx[1] - lx[0]))), x1 = X(10 ** (lx[0] + ((i + 1) / cols) * (lx[1] - lx[0])));
            const y0 = Y(10 ** (ly[0] + (j / rows) * (ly[1] - ly[0]))), y1 = Y(10 ** (ly[0] + ((j + 1) / rows) * (ly[1] - ly[0])));
            ctx.fillRect(x0, y1, x1 - x0 + 0.6, y0 - y1 + 0.6);
          }
        }
        ctx.restore();
        // linhas de computação constante: D = C / (6N)
        ctx.save();
        ctx.font = `10px ${FONT_MONO}`;
        for (let e = 15; e <= 23; e += 2) {
          const C = 10 ** e;
          ctx.strokeStyle = "rgba(255,255,255,0.55)"; ctx.lineWidth = 1; ctx.setLineDash([3, 4]);
          ctx.beginPath(); ctx.moveTo(X(xr[0]), Y(C / 6 / xr[0])); ctx.lineTo(X(xr[1]), Y(C / 6 / xr[1])); ctx.stroke();
          const nLab = C / 6 / (yr[1] / 3);
          if (nLab > xr[0] && nLab < xr[1]) {
            ctx.fillStyle = "rgba(255,255,255,0.85)";
            ctx.fillText(`${pow10(e)}`, X(nLab) + 4, Y(yr[1] / 3) + 12);
          }
        }
        ctx.setLineDash([]);
        ctx.restore();
      },
    };
  });
  const out = $("#budgetOut");
  const upd = () => {
    const e = Number($("#budget").value);
    st.C = 10 ** e;
    const a = alloc(st.C);
    out.textContent = `${sci(st.C, 2)} FLOPs`;
    $("#cN").textContent = `${human(a.n)} parâmetros`;
    $("#cD").textContent = `${human(a.d)} tokens`;
    $("#cR").textContent = fmt(a.d / a.n, 0);
    $("#cL").textContent = `${fmt(a.loss, 3)} nats`;
    const hours = st.C / (data.summary.median_tflops * 1e12) / 3600;
    const t4 = hours < 48 ? `${fmt(hours, 1)} horas` : hours < 24 * 365 * 2 ? `${fmt(hours / 24, 0)} dias` : `${fmt(hours / 24 / 365, 0)} anos`;
    const chin = st.C / 5.76e23;
    $("#cT").innerHTML = `Numa única T4 (${fmt(data.summary.median_tflops, 1)} TFLOPS efetivos), isso levaria <b>${t4}</b>. É ${chin < 0.001 ? sci(chin, 2) : fmt(chin * 100, 2) + "%"} da computação usada para treinar o Chinchilla (5,8 × 10²³ FLOPs). Os treinos cobriram de 10¹⁵ a 3 × 10¹⁶ FLOPs; fora disso é extrapolação.`;
    plot.redraw();
  };
  $("#budget").addEventListener("input", upd);
  upd();
}

// ------------------------------------------------------------------ Figura 5: tokenizador
{
  const tk = data.tokenizer;
  if (!tk) {
    $("#tok").innerHTML = `<div class="empty">A comparação dos tokenizadores aparece aqui depois de rodar <code>python -m escala.tokstats</code>.</div>`;
  } else {
    const palette = ["#fde7c2", "#d9e4f5", "#f6d5cf", "#dcefe1", "#eadcf2"];
    const row = (label, toks) => `<div class="tokrow"><div class="label"><span>${label}</span><span>${toks.length} tokens</span></div>
      <div class="toks">${toks.map((t, i) => `<span style="background:${palette[i % palette.length]}">${t.replace(/</g, "&lt;")}</span>`).join("")}</div></div>`;
    $("#tok").innerHTML = `<div class="tokbars">
        <div><b>${fmt(tk.pt_bpe.tokens_per_word, 2)}</b><span>tokens por palavra · ${tk.pt_bpe.name}</span></div>
        <div><b>${fmt(tk.gpt2.tokens_per_word, 2)}</b><span>tokens por palavra · ${tk.gpt2.name}</span></div>
      </div>
      ${tk.examples.map((ex) => row("Português 8k", ex.pt_bpe) + row("GPT-2", ex.gpt2)).join('<hr style="border:0;border-top:1px dashed var(--line);margin:6px 0 16px">')}
      <p class="note">Com ${fmt((tk.gpt2.tokens_per_word / tk.pt_bpe.tokens_per_word - 1) * 100, 0)}% a mais de tokens por palavra, o GPT-2 “gastaria” mais contexto e mais computação para o mesmo texto, mesmo tendo 6 vezes mais tokens no vocabulário.</p>`;
  }
}

// ------------------------------------------------------------------ Figura 6: amostras
{
  const top = Math.max(...budgets);
  const models = runs.filter((r) => r.compute === top && r.samples?.length).sort((a, b) => P(a) - P(b));
  if (!models.length) {
    $("#samples").innerHTML = `<div class="empty">Os textos gerados pelos modelos aparecem aqui depois dos treinos reais.</div>`;
  } else {
    const prompts = models[0].samples.map((s) => s.prompt);
    $("#prompts").innerHTML = prompts.map((p, i) => `<button class="chip ${i ? "" : "on"}" data-i="${i}">${p}…</button>`).join("");
    const show = (i) => {
      $("#samples").innerHTML = models.map((r) => {
        const s = r.samples[i];
        const esc = (t) => t.replace(/&/g, "&amp;").replace(/</g, "&lt;");
        return `<div class="sample"><div class="who"><b>${human(P(r))}</b>parâmetros · perda ${fmt(r.final_val_loss, 2)}</div>
          <div class="txt"><em>${esc(s.prompt)}</em> ${esc(s.text)}</div></div>`;
      }).join("");
      document.querySelectorAll("#prompts .chip").forEach((b) => b.classList.toggle("on", Number(b.dataset.i) === i));
    };
    $("#prompts").addEventListener("click", (e) => { const b = e.target.closest(".chip"); if (b) show(Number(b.dataset.i)); });
    show(0);
  }
}
