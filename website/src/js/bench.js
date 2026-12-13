/* Benchmark figures, drawn from window.SCORCH_BENCH (website/figures/benchmarks.py).
   The build writes each figure's heading, counts, machine note and table as HTML; this
   script draws the chart into its .bx-chart, at the container's width, and again when
   that width changes. Three forms:
     A  every implementation in every cell, as markers on one speedup axis per workload
     B  Scorch (drop-in) against the fastest other implementation, as bars from 1x
     S  Scorch against PyTorch on many inputs: a scatter panel per group, each input a
        dot placed by its size and Scorch's speedup
   Marks use CSS classes, so the theme switch needs no redraw. */
(function () {
  "use strict";
  const DATA = window.SCORCH_BENCH;
  if (!DATA) return;
  // a run per workload and machine; a figure names both (data-bench-workload, -machine)
  const RUNS = {};
  const key = (workload, cpu) => `${workload}\n${cpu}`;
  for (const r of DATA) RUNS[key(r.workload, r.env.cpu)] = r;
  const NS = "http://www.w3.org/2000/svg";

  const fx = (v) => (v >= 100 ? v.toFixed(0) : v >= 10 ? v.toFixed(1) : v.toFixed(2)) + "×";
  const ftick = (t) => `${+t.toPrecision(2)}×`;
  function ft(s) {
    if (s < 1e-3) return (s * 1e6).toFixed(0) + " µs";
    if (s < 1) { const ms = s * 1e3; return (ms >= 100 ? ms.toFixed(0) : ms >= 10 ? ms.toFixed(1) : ms.toFixed(2)) + " ms"; }
    return s.toFixed(2) + " s";
  }
  function verdictText(run, c) {
    if (!c.best) return "";
    const o = run.arms.find((a) => a.id === c.best).short;
    if (c.verdict === "win") return `${fx(c.ratio)} faster than ${o}`;
    if (c.verdict === "loss") return `${fx(1 / c.ratio)} slower than ${o}`;
    return `${c.ratio >= 1 ? fx(c.ratio) + " faster" : fx(1 / c.ratio) + " slower"} than ${o}, within noise`;
  }

  // ---- svg ----
  function svg(w, h) {
    const s = document.createElementNS(NS, "svg");
    s.setAttribute("width", w); s.setAttribute("height", h); s.setAttribute("viewBox", `0 0 ${w} ${h}`);
    return s;
  }
  function el(parent, tag, attrs, text) {
    const e = document.createElementNS(NS, tag);
    for (const k in attrs) e.setAttribute(k, attrs[k]);
    if (text != null) e.textContent = text;
    parent.appendChild(e);
    return e;
  }
  function h(tag, cls, text) {
    const e = document.createElement(tag);
    if (cls) e.className = cls;
    if (text != null) e.textContent = text;
    return e;
  }
  function shape(g, kind, x, y, cls, r = 5) {
    if (kind === "circle") return el(g, "circle", { cx: x, cy: y, r, class: cls });
    if (kind === "square") return el(g, "rect", { x: x - r + 0.5, y: y - r + 0.5, width: 2 * r - 1, height: 2 * r - 1, rx: 1.5, class: cls });
    if (kind === "diamond") return el(g, "path", { d: `M${x},${y - r - 1}L${x + r + 1},${y}L${x},${y + r + 1}L${x - r - 1},${y}Z`, class: cls });
    if (kind === "triangle") return el(g, "path", { d: `M${x},${y - r - 0.5}L${x + r + 0.5},${y + r - 1}L${x - r - 0.5},${y + r - 1}Z`, class: cls });
    if (kind === "plus") return el(g, "path", { d: `M${x - 1.5},${y - r}h3v${r - 1.5}h${r - 1.5}v3h${-(r - 1.5)}v${r - 1.5}h-3v${-(r - 1.5)}h${-(r - 1.5)}v-3h${r - 1.5}Z`, class: cls });
    return el(g, "line", { x1: x, x2: x, y1: y - r - 2, y2: y + r + 2, class: "bx-one" });
  }
  const markClass = (a) => (a.kind === "scorch" ? "bx-m-scorch" : "bx-m-other");
  const logScale = (d0, d1, r0, r1) => (v) => r0 + ((Math.log(v) - Math.log(d0)) / (Math.log(d1) - Math.log(d0))) * (r1 - r0);
  function ticks(d0, d1, room) {
    const all = [0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000];
    const pow10 = (v) => Math.abs(Math.log10(v) - Math.round(Math.log10(v))) < 1e-9;
    let t = all.filter((v) => v >= d0 * 0.999 && v <= d1 * 1.001);
    if (t.length > room) t = t.filter((v) => pow10(v) || v === 2);
    if (t.length > room) t = t.filter(pow10);
    return t;
  }
  function legend(run) {
    const L = h("div", "bx-legend");
    for (const a of run.arms) {
      const s = h("span");
      const k = svg(14, 14);
      if (a.kind === "base") el(k, "line", { x1: 7, x2: 7, y1: 1, y2: 13, class: "bx-one" });
      else shape(k, a.shape, 7, 7, markClass(a), 4.5);
      s.appendChild(k);
      s.appendChild(document.createTextNode(a.kind === "base" ? `${a.name} (1×)` : a.name));
      L.appendChild(s);
    }
    return L;
  }

  // ---- hover readout: value first, then the implementation and its time ----
  let tip = null;
  function showTip(evt, title, rows) {
    if (!tip) { tip = h("div", "bx-tip"); tip.setAttribute("role", "status"); document.body.appendChild(tip); }
    tip.replaceChildren(h("div", "bx-tt", title));
    for (const r of rows) {
      const row = h("div", "bx-tr");
      const k = h("span", "bx-tk " + r.cls);
      row.appendChild(k);
      row.appendChild(h("span", "bx-tv", r.value));
      row.appendChild(h("span", "bx-tn", r.label));
      tip.appendChild(row);
    }
    tip.hidden = false;
    let x, y;
    if (evt.point) [x, y] = evt.point;
    else {
      const b = evt.target.getBoundingClientRect();
      const pointer = evt.type !== "focus" && evt.clientX != null;
      x = pointer ? evt.clientX : b.left + 24; y = pointer ? evt.clientY : b.top + b.height / 2;
    }
    const w = tip.offsetWidth, hh = tip.offsetHeight;
    tip.style.left = Math.max(8, Math.min(window.innerWidth - w - 8, x + 14)) + "px";
    tip.style.top = (y + hh + 24 > window.innerHeight ? y - hh - 12 : y + 16) + "px";
  }
  function hideTip() { if (tip) tip.hidden = true; }
  function cellRows(run, c) {
    return run.arms.filter((a) => c.arms[a.id]).map((a) => {
      const v = c.arms[a.id];
      return {
        cls: a.kind === "scorch" ? "is-scorch" : "is-other",
        value: v.speedup != null ? fx(v.speedup) : "—",
        label: `${a.name}, ${v.median_s ? ft(v.median_s) : v.status || "not run"}`,
      };
    });
  }
  function hover(node, title, rows) {
    node.setAttribute("tabindex", "0");
    node.setAttribute("role", "img");
    node.setAttribute("aria-label", `${title}: ` + rows.map((r) => `${r.label}, ${r.value}`).join("; "));
    node.addEventListener("pointermove", (e) => showTip(e, title, rows));
    node.addEventListener("pointerleave", hideTip);
    node.addEventListener("focus", (e) => showTip(e, title, rows));
    node.addEventListener("blur", hideTip);
  }
  function noiseBand(S, x, run, y0, y1) {
    const a = x(1 / (1 + run.noise)), b = x(1 + run.noise);
    el(S, "rect", { x: a, y: y0, width: Math.max(1, b - a), height: y1 - y0, class: "bx-band" });
  }

  // ======================= A: every implementation, every cell =======================
  function drawA(root, run) {
    const W = root.clientWidth, phone = W < 560;
    const frag = document.createDocumentFragment();
    frag.appendChild(legend(run));
    const vals = run.groups.flatMap((g) => g.cells.flatMap((c) => Object.values(c.arms).filter((v) => v.speedup).map((v) => v.speedup)));
    const d0 = Math.min(0.9, ...vals) * 0.92, d1 = Math.max(...vals) * 1.12;
    const rank = (a) => (a.id === "scorch_dropin" ? 2 : a.kind === "scorch" ? 1 : 0);
    const order = [...run.arms].sort((a, b) => rank(a) - rank(b));
    for (const g of run.groups) {
      frag.appendChild(h("p", "bx-group", g.title));
      const rows = g.cells;
      const labelW = phone ? 0 : 132, valW = phone ? 0 : 250, rowH = phone ? 64 : 40;
      const px0 = labelW + 6, px1 = W - valW - 14;
      const S = svg(W, rows.length * rowH + 22);
      const x = logScale(d0, d1, px0, px1);
      // on a phone the plot is a band under each row's text, and the grid stays inside it
      const bands = phone ? rows.map((_, i) => [i * rowH + 34, (i + 1) * rowH - 4]) : [[0, rows.length * rowH]];
      const tk = ticks(d0, d1, Math.floor((px1 - px0) / 46));
      for (const [b0, b1] of bands) {
        noiseBand(S, x, run, b0, b1);
        for (const t of tk) el(S, "line", { x1: x(t), x2: x(t), y1: b0, y2: b1, class: t === 1 ? "bx-one" : "bx-grid" });
      }
      for (const t of tk) el(S, "text", { x: x(t), y: rows.length * rowH + 15, "text-anchor": "middle" }, ftick(t));
      rows.forEach((c, i) => {
        const y = i * rowH + (phone ? 44 : rowH / 2);
        el(S, "text", { x: 0, y: phone ? i * rowH + 14 : c.detail ? y - 2 : y + 4, class: "bx-t1" }, c.name);
        if (c.detail) el(S, "text", { x: 0, y: phone ? i * rowH + 28 : y + 13 }, c.detail);
        el(S, "line", { x1: phone ? 0 : px0, x2: phone ? W : px1, y1: (i + 1) * rowH - 0.5, y2: (i + 1) * rowH - 0.5, class: "bx-grid" });
        for (const a of order) {
          const v = c.arms[a.id];
          if (a.kind === "base" || !v || v.speedup == null) continue;
          shape(S, a.shape, x(v.speedup), y, markClass(a));
        }
        const sc = c.arms.scorch_dropin;
        const vx = phone ? W : W - valW + 6, anchor = phone ? "end" : "start";
        el(S, "text", { x: vx, y: phone ? i * rowH + 14 : y - 2, "text-anchor": anchor, class: "bx-t1" }, sc && sc.speedup ? fx(sc.speedup) : "—");
        el(S, "text", { x: vx, y: phone ? i * rowH + 28 : y + 13, "text-anchor": anchor, class: "bx-t2" }, verdictText(run, c));
        const hit = el(S, "rect", { x: 0, y: i * rowH, width: W, height: rowH, class: "bx-hit" });
        hover(hit, `${g.title}: ${c.name}${c.detail ? ", " + c.detail : ""}`, cellRows(run, c));
      });
      if (!phone) el(S, "text", { x: W - valW + 6, y: rows.length * rowH + 15 }, "Scorch, and against the fastest other");
      frag.appendChild(S);
    }
    root.replaceChildren(frag);
  }

  // ======================= B: Scorch against the fastest alternative =======================
  function drawB(root, run) {
    const W = root.clientWidth, phone = W < 500;
    const frag = document.createDocumentFragment();
    // the axis spans the results with room for labels: no empty half for losses that never happen
    const rs = run.groups.flatMap((g) => g.cells.filter((c) => c.ratio).map((c) => c.ratio));
    const lo = Math.min(1 / 1.6, ...rs) / 1.3, hi = Math.max(1.6, ...rs) * 1.3;
    for (const g of run.groups) {
      frag.appendChild(h("p", "bx-group", g.title));
      const rows = g.cells;
      const labelW = phone ? 0 : 150, rowH = phone ? 46 : 38, barH = 12;
      const px0 = labelW + 64, px1 = W - 64;
      const x = logScale(lo, hi, px0, px1), c0 = x(1);
      const S = svg(W, rows.length * rowH + 22);
      const bands = phone ? rows.map((_, i) => [i * rowH + 22, (i + 1) * rowH - 4]) : [[0, rows.length * rowH]];
      const cand = [1 / 10, 1 / 3, 1 / 2, 1, 2, 3, 5, 10].filter((t) => t > lo && t < hi);
      for (const [b0, b1] of bands) {
        noiseBand(S, x, run, b0, b1);
        for (const t of cand) el(S, "line", { x1: x(t), x2: x(t), y1: b0, y2: b1, class: t === 1 ? "bx-one" : "bx-grid" });
      }
      // tick labels outward from 1x, each kept only where it clears its neighbor
      for (const side of [cand.filter((t) => t >= 1), cand.filter((t) => t < 1).reverse()]) {
        let last = null;
        for (const t of side) {
          const lab = t === 1 ? "1×" : t > 1 ? `${+t.toPrecision(2)}× faster` : `${Math.round(1 / t)}× slower`;
          if (t !== 1 && ((last != null && Math.abs(x(t) - last) < 74) || Math.abs(x(t) - c0) < 50)) continue;
          el(S, "text", { x: x(t), y: rows.length * rowH + 15, "text-anchor": "middle" }, lab);
          last = x(t);
        }
      }
      rows.forEach((c, i) => {
        const y = phone ? i * rowH + 32 : i * rowH + rowH / 2;
        el(S, "text", { x: 0, y: phone ? i * rowH + 14 : y - 2, class: "bx-t1" }, c.name);
        const o = c.best ? run.arms.find((a) => a.id === c.best).short : "";
        el(S, "text", phone ? { x: W, y: i * rowH + 14, "text-anchor": "end" } : { x: 0, y: y + 12 }, `vs ${o}`);
        if (c.ratio != null) {
          const xr = x(c.ratio), cls = c.verdict === "win" ? "bx-b-win" : c.verdict === "loss" ? "bx-b-loss" : "bx-b-tie";
          const left = Math.min(c0, xr), wd = Math.max(2, Math.abs(xr - c0)), r = Math.min(4, wd / 2);
          const t0 = y - barH / 2, t1 = y + barH / 2;
          // square at 1x, rounded at the data end
          const d = xr >= c0
            ? `M${left},${t0}H${left + wd - r}Q${left + wd},${t0} ${left + wd},${t0 + r}V${t1 - r}Q${left + wd},${t1} ${left + wd - r},${t1}H${left}Z`
            : `M${left + wd},${t0}H${left + r}Q${left},${t0} ${left},${t0 + r}V${t1 - r}Q${left},${t1} ${left + r},${t1}H${left + wd}Z`;
          el(S, "path", { d, class: cls });
          const txt = c.verdict === "win" ? `${fx(c.ratio)} faster` : c.verdict === "loss" ? `${fx(1 / c.ratio)} slower`
            : `${c.ratio >= 1 ? fx(c.ratio) + " faster" : fx(1 / c.ratio) + " slower"}, within noise`;
          el(S, "text", { x: xr >= c0 ? xr + 6 : xr - 6, y: y + 4, "text-anchor": xr >= c0 ? "start" : "end", class: "bx-t2" }, txt);
        }
        const hit = el(S, "rect", { x: 0, y: i * rowH, width: W, height: rowH, class: "bx-hit" });
        hover(hit, `${g.title}: ${c.name}${c.detail ? ", " + c.detail : ""}`, cellRows(run, c));
      });
      frag.appendChild(S);
    }
    root.replaceChildren(frag);
  }

  // ======================= S: one implementation against PyTorch, many inputs =======================
  function drawS(root, run) {
    const W = root.clientWidth;
    const cols = W >= 900 ? 3 : W >= 540 ? 2 : 1, gap = 28;
    const pw = (W - gap * (cols - 1)) / cols, ph = 230, vgap = 18;
    const padL = 46, padR = 10, padT = 26, padB = 26;
    const groups = run.groups;
    const S = svg(W, Math.ceil(groups.length / cols) * (ph + vgap));
    // one pair of axes for every panel, so the panels compare
    const pts = groups.flatMap((g) => g.cells.filter((c) => c.ratio != null));
    const x0 = Math.min(...pts.map((c) => c.x)) / 1.4, x1 = Math.max(...pts.map((c) => c.x)) * 1.4;
    const y0 = Math.min(1 / 1.6, ...pts.map((c) => c.ratio)) / 1.25, y1 = Math.max(1.6, ...pts.map((c) => c.ratio)) * 1.25;
    const big = (v) => (v >= 1e6 ? `${v / 1e6}M` : v >= 1e3 ? `${v / 1e3}K` : `${v}`);
    groups.forEach((g, gi) => {
      const G = el(S, "g", { transform: `translate(${(gi % cols) * (pw + gap)},${Math.floor(gi / cols) * (ph + vgap)})` });
      const px0 = padL, px1 = pw - padR, py0 = padT, py1 = ph - padB;
      const X = logScale(x0, x1, px0, px1), Y = logScale(y0, y1, py1, py0);
      el(G, "text", { x: 0, y: 13, class: "bx-ptitle" }, g.title);
      const n0 = Y(1 + run.noise), n1 = Y(1 / (1 + run.noise));
      el(G, "rect", { x: px0, y: n0, width: px1 - px0, height: Math.max(1, n1 - n0), class: "bx-band" });
      for (const t of [0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20].filter((t) => t > y0 && t < y1)) {
        el(G, "line", { x1: px0, x2: px1, y1: Y(t), y2: Y(t), class: t === 1 ? "bx-one" : "bx-grid" });
        el(G, "text", { x: px0 - 6, y: Y(t) + 4, "text-anchor": "end" }, `${t}×`);
      }
      for (const t of [1e3, 1e4, 1e5, 1e6, 1e7, 1e8].filter((t) => t > x0 && t < x1)) {
        el(G, "line", { x1: X(t), x2: X(t), y1: py0, y2: py1, class: "bx-grid" });
        el(G, "text", { x: X(t), y: py1 + 16, "text-anchor": "middle" }, big(t));
      }
      // ties first, so a win or a loss is never hidden under one
      const cs = g.cells.filter((c) => c.ratio != null);
      const order = { tie: 0, loss: 1, win: 2 };
      for (const c of [...cs].sort((a, b) => order[a.verdict] - order[b.verdict])) {
        el(G, "circle", { cx: X(c.x), cy: Y(c.ratio), r: 3.5, class: `bx-dot bx-b-${c.verdict}` });
      }
      const ring = el(G, "circle", { r: 6, class: "bx-dot-on", fill: "none", visibility: "hidden" });
      const count = (v) => cs.filter((c) => c.verdict === v).length;
      const hit = el(G, "rect", { x: px0 - 8, y: py0 - 8, width: px1 - px0 + 16, height: py1 - py0 + 16, class: "bx-panel", fill: "transparent" });
      hit.setAttribute("tabindex", "0");
      hit.setAttribute("role", "img");
      hit.setAttribute("aria-label", `${g.title}: ${cs.length} matrices. Scorch is faster on ${count("win")}, slower on ${count("loss")}, ` +
        `within noise on ${count("tie")}. Arrow keys move from matrix to matrix, smallest first.`);
      const byX = [...cs].sort((a, b) => a.x - b.x);
      let at = -1;
      function select(c) {
        if (!c) { ring.setAttribute("visibility", "hidden"); hideTip(); return; }
        ring.setAttribute("cx", X(c.x)); ring.setAttribute("cy", Y(c.ratio)); ring.setAttribute("visibility", "visible");
        const b = ring.getBoundingClientRect();
        showTip({ point: [b.left + b.width / 2, b.top + b.height / 2] }, `${g.title}: ${c.name}, ${c.detail}`, cellRows(run, c));
      }
      hit.addEventListener("pointermove", (e) => {
        const b = hit.getBoundingClientRect(), sx = b.width / (px1 - px0 + 16);
        const lx = (e.clientX - b.left) / sx + px0 - 8, ly = (e.clientY - b.top) / sx + py0 - 8;
        let best = null, d = 16 * 16;
        for (const c of cs) {
          const dd = (X(c.x) - lx) ** 2 + (Y(c.ratio) - ly) ** 2;
          if (dd < d) { d = dd; best = c; }
        }
        at = best ? byX.indexOf(best) : -1;
        select(best);
      });
      hit.addEventListener("pointerleave", () => { at = -1; select(null); });
      hit.addEventListener("blur", () => select(null));
      hit.addEventListener("focus", () => { if (at < 0) at = 0; select(byX[at]); });
      hit.addEventListener("keydown", (e) => {
        const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[e.key];
        if (step) at = Math.max(0, Math.min(byX.length - 1, at + step));
        else if (e.key === "Home") at = 0;
        else if (e.key === "End") at = byX.length - 1;
        else if (e.key === "Escape") { select(null); return; }
        else return;
        e.preventDefault();
        select(byX[at]);
      });
    });
    root.replaceChildren(S);
  }

  const DRAW = { A: drawA, B: drawB, S: drawS };
  function draw(fig) {
    const run = RUNS[key(fig.dataset.benchWorkload, fig.dataset.benchMachine)], chart = fig.querySelector(".bx-chart");
    if (!run || !chart || !DRAW[fig.dataset.benchDesign]) return;
    const w = chart.clientWidth;
    if (!w || w === +chart.dataset.w) return;
    chart.dataset.w = w;
    DRAW[fig.dataset.benchDesign](chart, run);
  }
  function init() {
    const figs = document.querySelectorAll("[data-bench-design]");
    const ro = "ResizeObserver" in window ? new ResizeObserver((es) => es.forEach((e) => draw(e.target.closest("[data-bench-design]")))) : null;
    figs.forEach((f) => { draw(f); if (ro) ro.observe(f.querySelector(".bx-chart")); });
    if (document.fonts) document.fonts.ready.then(() => figs.forEach((f) => { delete f.querySelector(".bx-chart").dataset.w; draw(f); }));
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
  else init();
})();
