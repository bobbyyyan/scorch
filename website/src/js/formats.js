/* Format explorer and kernel step-through.
   The explorer stores a 4 x 6 matrix in the chosen format with the same arrays Scorch
   builds (checked against scorch.from_torch(M).to_sparse(fmt)). The step-through walks
   the loop nest Scorch generated for einsum("ij,j->i", A, B) in that format. */
(function () {
  "use strict";
  const ROWS = 4, COLS = 6;
  const START = [
    [1, 0, 0, 2, 0, 0],
    [0, 0, 0, 0, 0, 0],
    [0, 3, 4, 0, 0, 5],
    [6, 0, 0, 0, 7, 0],
  ];
  const B = [1, 2, 3, 4, 5, 6];
  const LEVELS = ["rows", "columns"];
  const BLOCK = 2;  // BSR's blocks are BLOCK x BLOCK
  const FORMATS = {
    ds: { name: "CSR", types: ["dense", "compressed"], levels: LEVELS },
    ss: { name: "DCSR", types: ["compressed", "compressed"], levels: LEVELS },
    oo: { name: "COO", types: ["coordinate", "coordinate"], levels: LEVELS },
    dd: { name: "Dense", types: ["dense", "dense"], levels: LEVELS },
    bsr: { name: "BSR", types: ["dense", "compressed", "dense", "dense"],
      levels: ["block rows", "block columns", "rows in a block", "columns in a block"],
      call: `bsr((${BLOCK}, ${BLOCK}))`,
      printed: `(d0, d1) -> (d0 // ${BLOCK} : d, d1 // ${BLOCK} : s, d0 % ${BLOCK} : d, d1 % ${BLOCK} : d)` },
  };
  // whether block (bi, bj) of M holds a nonzero, so that BSR stores it
  const blockStored = (M, bi, bj) => {
    for (let r = 0; r < BLOCK; r++) for (let c = 0; c < BLOCK; c++) if (M[bi * BLOCK + r][bj * BLOCK + c] !== 0) return true;
    return false;
  };
  const state = { M: START.map((r) => r.slice()), fmt: "ds", listeners: [] };
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };

  // ------------------------------------------------------------------
  // Storage: the arrays of each format
  // ------------------------------------------------------------------
  function store(M, fmt) {
    const entries = [];
    for (let i = 0; i < ROWS; i++) for (let j = 0; j < COLS; j++) if (M[i][j] !== 0) entries.push({ i, j, v: M[i][j] });
    const nnz = entries.length;
    const L = [{}, {}];
    let vals;
    if (fmt === "bsr") {
      // dense block rows, compressed block columns, each stored block dense and row-major,
      // its zeros included
      const pos = [0], crd = [];
      vals = [];
      for (let bi = 0; bi < ROWS / BLOCK; bi++) {
        for (let bj = 0; bj < COLS / BLOCK; bj++) {
          if (!blockStored(M, bi, bj)) continue;
          crd.push(bj);
          for (let r = 0; r < BLOCK; r++) for (let c = 0; c < BLOCK; c++) {
            const i = bi * BLOCK + r, j = bj * BLOCK + c;
            vals.push({ v: M[i][j], i, j });
          }
        }
        pos.push(crd.length);
      }
      L[0] = { type: "dense", size: ROWS / BLOCK };
      L[1] = { type: "compressed", pos, crd };
      L[2] = { type: "dense", size: BLOCK };
      L[3] = { type: "dense", size: BLOCK };
    } else if (fmt === "dd") {
      L[0] = { type: "dense", size: ROWS };
      L[1] = { type: "dense", size: COLS };
      vals = [];
      for (let i = 0; i < ROWS; i++) for (let j = 0; j < COLS; j++) vals.push({ v: M[i][j], i, j });
    } else if (fmt === "ds") {
      const pos = [0];
      for (let i = 0; i < ROWS; i++) pos.push(pos[i] + M[i].filter((v) => v !== 0).length);
      L[0] = { type: "dense", size: ROWS };
      L[1] = { type: "compressed", pos, crd: entries.map((e) => e.j) };
      vals = entries.map((e) => ({ v: e.v, i: e.i, j: e.j }));
    } else if (fmt === "ss") {
      const rows = [];
      for (let i = 0; i < ROWS; i++) if (M[i].some((v) => v !== 0)) rows.push(i);
      const pos1 = [0];
      rows.forEach((i, r) => pos1.push(pos1[r] + M[i].filter((v) => v !== 0).length));
      L[0] = { type: "compressed", pos: [0, rows.length], crd: rows };
      L[1] = { type: "compressed", pos: pos1, crd: entries.map((e) => e.j) };
      vals = entries.map((e) => ({ v: e.v, i: e.i, j: e.j }));
    } else {
      L[0] = { type: "coordinate", crd: entries.map((e) => e.i) };
      L[1] = { type: "coordinate", crd: entries.map((e) => e.j) };
      vals = entries.map((e) => ({ v: e.v, i: e.i, j: e.j }));
    }
    return { L, vals, nnz, entries };
  }

  // ------------------------------------------------------------------
  // Explorer
  // ------------------------------------------------------------------
  const ex = document.getElementById("fx");
  if (!ex) return;
  const exMatrix = ex.querySelector(".fx-matrix");
  const exLevels = ex.querySelector(".fx-levels");
  const exCode = ex.querySelector(".fx-src");
  const exNotes = ex.querySelector(".fx-notes");
  const exSummary = ex.querySelector(".fx-summary");
  const tabs = Array.from(ex.querySelectorAll("[data-fmt]"));
  const resetBtn = ex.querySelector(".fx-reset");

  function setFormat(f, animate) {
    if (!FORMATS[f]) return;
    state.fmt = f;
    tabs.forEach((t) => t.setAttribute("aria-selected", String(t.dataset.fmt === f)));
    render(animate ? "flip" : null);
    state.listeners.forEach((fn) => fn());
  }
  tabs.forEach((t) => {
    t.addEventListener("click", () => setFormat(t.dataset.fmt, true));
    t.addEventListener("keydown", (e) => {
      const k = tabs.indexOf(t);
      if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
        const n = tabs[(k + (e.key === "ArrowRight" ? 1 : tabs.length - 1)) % tabs.length];
        n.focus(); setFormat(n.dataset.fmt, true); e.preventDefault();
      }
    });
  });
  resetBtn && resetBtn.addEventListener("click", () => { state.M = START.map((r) => r.slice()); render("diff"); state.listeners.forEach((fn) => fn()); });

  function cellsHTML(target, M, opts) {
    target.innerHTML = "";
    const grid = el("div", "mx" + (opts.blocked ? " is-blocked" : ""));
    grid.style.setProperty("--cols", COLS);
    // With blocks, an empty track between blocks widens the gap there.
    const gapAfter = (k, n) => opts.blocked && k % BLOCK === BLOCK - 1 && k < n - 1;
    grid.appendChild(el("span", "mx-corner", ""));
    for (let j = 0; j < COLS; j++) {
      grid.appendChild(el("span", "mx-idx mx-col", String(j)));
      if (gapAfter(j, COLS)) grid.appendChild(el("span", "mx-gap", ""));
    }
    for (let i = 0; i < ROWS; i++) {
      grid.appendChild(el("span", "mx-idx mx-row", String(i)));
      for (let j = 0; j < COLS; j++) {
        const v = M[i][j];
        const stored = !v && opts.blocked && blockStored(M, Math.floor(i / BLOCK), Math.floor(j / BLOCK));
        const c = el(opts.interactive ? "button" : "span", "mx-cell" + (v ? " is-nz" : "") + (stored ? " is-stored" : ""), v ? String(v) : "0");
        c.dataset.i = i; c.dataset.j = j;
        if (opts.interactive) {
          c.type = "button";
          c.setAttribute("aria-pressed", v ? "true" : "false");
          c.setAttribute("aria-label", `Row ${i}, column ${j}: ${v ? "value " + v : stored ? "zero, stored in its block" : "zero"}. Activate to ${v ? "remove" : "add"} a nonzero.`);
          c.addEventListener("click", () => toggle(i, j));
        }
        grid.appendChild(c);
        if (gapAfter(j, COLS)) grid.appendChild(el("span", "mx-gap", ""));
      }
      if (gapAfter(i, ROWS)) grid.appendChild(el("span", "mx-gap mx-gap-row", ""));
    }
    if (opts.blocked) {
      const block = Array(BLOCK).fill("1fr").join(" ");
      grid.style.gridTemplateColumns = `22px ${Array(COLS / BLOCK).fill(block).join(" 4px ")}`;
    }
    target.appendChild(grid);
    return grid;
  }

  function toggle(i, j) {
    const M = state.M;
    if (M[i][j]) M[i][j] = 0;
    else {
      const used = new Set(M.flat().filter(Boolean));
      let v = 1; while (used.has(v) && v < 99) v++;
      M[i][j] = v;
    }
    render("diff", [i, j]);
    state.listeners.forEach((fn) => fn());
  }

  function arrayRow(label, kind, items, type) {
    const row = el("div", "arr");
    if (type) row.dataset.type = type;
    const lab = el("div", "arr-label");
    lab.appendChild(el("code", "arr-name", label));
    if (kind) lab.appendChild(el("span", "arr-kind", kind));
    row.appendChild(lab);
    const cells = el("div", "arr-cells");
    items.forEach((it, k) => {
      const c = el("span", "arr-cell" + (it.zero ? " is-zero" : ""), String(it.v));
      c.dataset.k = k;
      if (it.key) c.dataset.key = it.key;
      if (it.links) c.dataset.links = it.links;
      cells.appendChild(c);
    });
    row.appendChild(cells);
    return row;
  }

  let prevSnapshot = null;
  function render(mode, touched) {
    const { L, vals, nnz } = store(state.M, state.fmt);
    const f = FORMATS[state.fmt];
    // matrix
    cellsHTML(exMatrix, state.M, { interactive: true, blocked: state.fmt === "bsr" });
    // levels
    const old = new Map();
    exLevels.querySelectorAll(".arr-cell[data-key]").forEach((c) => old.set(c.dataset.key, c.textContent));
    exLevels.innerHTML = "";
    const lvNames = f.levels;
    L.forEach((lv, d) => {
      const box = el("section", "lv");
      box.dataset.type = lv.type;
      const head = el("header", "lv-head");
      head.appendChild(el("span", "lv-swatch"));
      head.appendChild(el("span", "lv-title", `Level ${d + 1}, ${lvNames[d]}`));
      head.appendChild(el("span", "lv-type", lv.type));
      box.appendChild(head);
      if (lv.type === "dense") {
        box.appendChild(el("p", "lv-note", `Stores only its size, ${lv.size}.`));
      }
      if (lv.pos) {
        box.appendChild(arrayRow(`A${d}_pos`, "pos", lv.pos.map((v, k) => ({ v, key: `L${d}p${k}`, links: posLinks(L, d, k) })), lv.type));
      }
      if (lv.crd) {
        box.appendChild(arrayRow(`A${d}_crd`, "crd", lv.crd.map((v, k) => ({ v, key: `L${d}c${k}`, links: crdLinks(L, d, k, vals) })), lv.type));
      }
      exLevels.appendChild(box);
    });
    const vbox = el("section", "lv lv-values");
    const vh = el("header", "lv-head");
    vh.appendChild(el("span", "lv-title", "Values"));
    vh.appendChild(el("span", "lv-type", state.fmt === "dd" ? `${vals.length} entries`
      : state.fmt === "bsr" ? `${vals.length} values, ${nnz} nonzero` : `${nnz} nonzeros`));
    vbox.appendChild(vh);
    vbox.appendChild(arrayRow("A_val", "", vals.map((x, k) => ({ v: x.v, zero: x.v === 0, key: `V${k}`, links: `${x.i},${x.j}` })), null));
    exLevels.appendChild(vbox);

    // summary + code
    const idx = L.reduce((s, lv) => s + (lv.pos ? lv.pos.length : 0) + (lv.crd ? lv.crd.length : 0), 0);
    exSummary.textContent = state.fmt === "dd"
      ? `${vals.length} values, ${nnz} of them nonzero, and no index arrays.`
      : state.fmt === "bsr"
        ? `${vals.length} values, ${vals.length - nnz} of them zeros inside stored blocks, and ${idx} index entries for a ${ROWS} × ${COLS} matrix with ${nnz} nonzeros.`
        : `${nnz} values and ${idx} index entries for a ${ROWS} × ${COLS} matrix with ${nnz} nonzeros.`;
    const fs = f.printed || state.fmt.split("").join(",");
    // to_sparse's argument: the letters, or the call that builds a blocked format
    const arg = f.call ? `scorch.${f.call}` : `"${state.fmt}"`;
    const argHTML = f.call
      ? `<span class="n">scorch</span><span class="o">.</span><span class="n">bsr</span><span class="p">((</span><span class="mi">${BLOCK}</span><span class="p">,</span> <span class="mi">${BLOCK}</span><span class="p">))</span>`
      : `<span class="s1">"${state.fmt}"</span>`;
    // The trailing comments start in one column, two spaces past the longer line. A
    // printed format too long to trail its line goes on a line of its own.
    const line1 = `A = scorch.from_torch(M, "A").to_sparse(${arg})`;
    const line2 = "print(A.format)";
    const own = !!f.printed;
    const commentAt = Math.max(line1.length, line2.length) + 2;
    const pad = (line) => " ".repeat(commentAt - line.length);
    // Line spans, trailing comments and numbered markers as build.py's code_pre writes them:
    // a narrow screen wraps each line and lists the comments under the block.
    const trail = (line, text, n) =>
      `<span class="trail">${pad(line)}<span class="c1"># ${text}</span></span><span class="callout" aria-hidden="true">${n}</span>`;
    const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
    exCode.innerHTML =
      `<span class="ln" style="--hang:4ch"><span class="n">A</span> <span class="o">=</span> <span class="n">scorch</span><wbr><span class="o">.</span><span class="n">from_torch</span><span class="p">(</span><wbr><span class="n">M</span><span class="p">,</span><wbr> <span class="s1">"A"</span><span class="p">)</span><wbr><span class="o">.</span><span class="n">to_sparse</span><span class="p">(</span><wbr>${argHTML}<span class="p">)</span>${trail(line1, f.name, 1)}\n</span>` +
      `<span class="ln" style="--hang:4ch"><span class="nb">print</span><span class="p">(</span><wbr><span class="n">A</span><wbr><span class="o">.</span><span class="n">format</span><span class="p">)</span>${own ? "\n" : trail(line2, fs, 2)}</span>` +
      (own ? `<span class="ln" style="--hang:2ch"><span class="c1"># ${esc(fs)}</span></span>` : "");
    if (exNotes) exNotes.innerHTML = `<li><span class="callout">1</span>${f.name}</li>` + (own ? "" : `<li><span class="callout">2</span>${fs}</li>`);

    wireHover();

    // motion that answers the action
    if (!reduce && mode === "flip") flipValues();
    if (!reduce && mode === "diff") {
      exLevels.querySelectorAll(".arr-cell[data-key]").forEach((c) => {
        if (old.get(c.dataset.key) !== c.textContent) c.classList.add("is-changed");
      });
      if (touched) {
        const c = exMatrix.querySelector(`.mx-cell[data-i="${touched[0]}"][data-j="${touched[1]}"]`);
        c && c.classList.add("is-changed");
        c && c.focus({ preventScroll: true });
      }
    }
  }

  function posLinks(L, d, k) {
    // pos[k]..pos[k+1] bounds the children of parent position k
    const lv = L[d];
    if (k >= lv.pos.length - 1) return "";
    const out = [];
    for (let p = lv.pos[k]; p < lv.pos[k + 1]; p++) out.push(`L${d}c${p}`);
    return out.join(" ");
  }
  function crdLinks(L, d, k, vals) {
    const lv = L[d];
    if (state.fmt === "bsr") {
      // crd[k] is the block column of the k-th stored block: its cells
      const n = BLOCK * BLOCK;
      return vals.slice(k * n, (k + 1) * n).map((x) => `${x.i},${x.j}`).join(" ");
    }
    if (d === 1 || lv.type === "coordinate") {
      if (d === 0 && lv.type === "coordinate") return `${vals[k].i},${vals[k].j}`;
      return `${vals[k].i},${vals[k].j}`;
    }
    // compressed rows (DCSR level 1): crd[k] is row i; its entries are L1 pos[k]..pos[k+1]
    const p1 = L[1].pos;
    const out = [];
    for (let p = p1[k]; p < p1[k + 1]; p++) out.push(`${vals[p].i},${vals[p].j}`);
    return out.join(" ");
  }

  function clearHL() {
    ex.querySelectorAll(".is-hl").forEach((n) => n.classList.remove("is-hl"));
  }
  function hlCell(i, j) {
    const c = exMatrix.querySelector(`.mx-cell[data-i="${i}"][data-j="${j}"]`);
    c && c.classList.add("is-hl");
    // every array cell whose links include i,j
    exLevels.querySelectorAll(".arr-cell").forEach((a) => {
      const links = (a.dataset.links || "").split(" ");
      if (links.includes(`${i},${j}`)) a.classList.add("is-hl");
    });
    // pos entries that bound it
    const { L, vals } = store(state.M, state.fmt);
    const p = vals.findIndex((x) => x.i === i && x.j === j);
    if (p < 0 || state.fmt === "dd") return;
    if (L[1].pos) {
      // level 2's position of the entry: its block's, for BSR
      const q = state.fmt === "bsr" ? Math.floor(p / (BLOCK * BLOCK)) : p;
      const k = L[1].pos.findIndex((v, kk) => kk < L[1].pos.length - 1 && q >= v && q < L[1].pos[kk + 1]);
      [k, k + 1].forEach((kk) => { const n = exLevels.querySelector(`.arr-cell[data-key="L1p${kk}"]`); n && n.classList.add("is-hl"); });
    }
  }
  function wireHover() {
    exMatrix.querySelectorAll(".mx-cell").forEach((c) => {
      const on = () => {
        clearHL();
        // a zero inside a stored block is stored too
        if (state.M[+c.dataset.i][+c.dataset.j] || c.classList.contains("is-stored")) hlCell(+c.dataset.i, +c.dataset.j);
        else c.classList.add("is-hl");
      };
      c.addEventListener("pointerenter", on); c.addEventListener("focus", on);
      c.addEventListener("pointerleave", (e) => { if (e.pointerType !== "touch") clearHL(); }); c.addEventListener("blur", clearHL);
    });
    exLevels.querySelectorAll(".arr-cell").forEach((a) => {
      a.addEventListener("pointerenter", () => {
        clearHL(); a.classList.add("is-hl");
        (a.dataset.links || "").split(" ").filter(Boolean).forEach((l) => {
          if (l.includes(",")) {
            const [i, j] = l.split(",").map(Number);
            const c = exMatrix.querySelector(`.mx-cell[data-i="${i}"][data-j="${j}"]`);
            c && c.classList.add("is-hl");
          } else {
            const n = exLevels.querySelector(`.arr-cell[data-key="${l}"]`);
            n && n.classList.add("is-hl");
          }
        });
      });
      // A tapped entry keeps its links highlighted until the next tap.
      a.addEventListener("pointerleave", (e) => { if (e.pointerType !== "touch") clearHL(); });
    });
  }

  function flipValues() {
    const cells = exLevels.querySelectorAll(".lv-values .arr-cell");
    cells.forEach((c, k) => {
      const [i, j] = c.dataset.links.split(",").map(Number);
      const src = exMatrix.querySelector(`.mx-cell[data-i="${i}"][data-j="${j}"]`);
      if (!src) return;
      const a = src.getBoundingClientRect(), b = c.getBoundingClientRect();
      const dx = a.left + a.width / 2 - (b.left + b.width / 2), dy = a.top + a.height / 2 - (b.top + b.height / 2);
      c.animate(
        [{ transform: `translate(${dx}px, ${dy}px)`, opacity: 0.2 }, { transform: "translate(0,0)", opacity: 1 }],
        { duration: 520, delay: Math.min(k, 30) * 18, easing: "cubic-bezier(.2,.7,.2,1)", fill: "backwards" }
      );
    });
    exLevels.querySelectorAll(".lv:not(.lv-values) .arr-cells").forEach((row, r) => {
      row.animate([{ opacity: 0, transform: "translateY(4px)" }, { opacity: 1, transform: "none" }],
        { duration: 300, delay: 120 + r * 60, easing: "ease-out", fill: "backwards" });
    });
  }

  render(null);

  // ------------------------------------------------------------------
  // Step-through of the generated loop nest
  // ------------------------------------------------------------------
  const st = document.getElementById("kx");
  const K = window.SCORCH_KERNELS;
  if (!st || !K) return;
  const stCode = st.querySelector(".kx-code");
  const stFmt = st.querySelectorAll(".kx-fmt");
  const stStatus = st.querySelector(".kx-status");
  const stArrays = st.querySelector(".kx-arrays");
  const stMx = st.querySelector(".kx-matrix");
  const stB = st.querySelector(".kx-b");
  const stC = st.querySelector(".kx-c");
  const stCount = st.querySelector(".kx-count");
  const btnPlay = st.querySelector(".kx-play");
  const btnStep = st.querySelector(".kx-step");
  const btnBack = st.querySelector(".kx-back");
  const btnReset = st.querySelector(".kx-reset");
  const stDense = st.querySelector(".kx-dense");
  const stBlocked = st.querySelector(".kx-blocked");
  let trace = [], at = -1, timer = 0;

  function lineIndex(lines, re, from = 0) {
    for (let k = from; k < lines.length; k++) if (re.test(lines[k])) return k;
    return -1;
  }

  function buildTrace() {
    const fmt = state.fmt;
    const { L, vals } = store(state.M, fmt);
    const code = K[fmt];
    const lines = code ? code.split("\n") : [];
    const outer = lineIndex(lines, /^for \(/);
    const inner = lineIndex(lines, /^\s+for \(/, outer + 1);
    const jline = lineIndex(lines, /int j = /);
    const body = lineIndex(lines, /C_values\[pC0\] \+=/);
    const iline = lineIndex(lines, /int i = /);
    const endl = lineIndex(lines, /pA1_end = A1_pos|while \(/);
    const T = [];
    const C = new Array(ROWS).fill(0);
    const inner_ = (p, i) => {
      const j = L[1].crd[p];
      const a = vals[p].v;
      C[i] += a * B[j];
      T.push({ lines: [inner, jline, body], i, j, p, C: C.slice(), row: i,
        msg: `pA1 = ${p}: j = A1_crd[${p}] = ${j}. C[${i}] += A_val[${p}] × B[${j}] = ${a} × ${B[j]}, so C[${i}] = ${C[i]}.` });
    };
    if (fmt === "ds") {
      const pos = L[1].pos;
      for (let i = 0; i < ROWS; i++) {
        const a = pos[i], b = pos[i + 1];
        T.push({ lines: [outer, endl], i, row: i, posk: [i, i + 1], C: C.slice(),
          msg: a === b
            ? `i = ${i}: A1_pos[${i}] = A1_pos[${i + 1}] = ${a}, so row ${i} has no entries and the inner loop does not run.`
            : `i = ${i}: the entries of row ${i} are pA1 = A1_pos[${i}] = ${a} up to A1_pos[${i + 1}] = ${b}.` });
        for (let p = a; p < b; p++) inner_(p, i);
      }
    } else if (fmt === "ss") {
      const rows = L[0].crd, pos = L[1].pos;
      rows.forEach((i, r) => {
        T.push({ lines: [outer, iline, endl], i, row: i, r, posk: [r, r + 1], C: C.slice(),
          msg: `pA0 = ${r}: i = A0_crd[${r}] = ${i}. Its entries are A1_pos[${r}] = ${pos[r]} up to A1_pos[${r + 1}] = ${pos[r + 1]}.` });
        for (let p = pos[r]; p < pos[r + 1]; p++) inner_(p, i);
      });
    } else if (fmt === "oo") {
      const rc = L[0].crd;
      let p0 = 0;
      while (p0 < rc.length) {
        const i = rc[p0];
        let e = p0 + 1; while (e < rc.length && rc[e] === i) e++;
        const endWhile = lineIndex(lines, /^\s+while/);
        T.push({ lines: [outer, iline, endWhile, endWhile + 1], i, row: i, seg: [p0, e], C: C.slice(),
          msg: `pA0 = ${p0}: i = A0_crd[${p0}] = ${i}. The while loop scans A0_crd to pA1_end = ${e}, the end of row ${i}'s entries.` });
        for (let p = p0; p < e; p++) inner_(p, i);
        p0 = e;
      }
    }
    T.push({ lines: [], C: C.slice(), done: true,
      msg: fmt === "ss"
        ? `Done: ${T.filter((s) => s.lines.includes(body)).length} multiply-adds. Row 1 is not stored, so the outer loop never visits it.`
        : fmt === "oo"
          ? `Done: ${T.filter((s) => s.lines.includes(body)).length} multiply-adds. Row 1 has no stored coordinates, so no iteration reaches it.`
          : `Done: ${T.filter((s) => s.lines.includes(body)).length} multiply-adds, one per stored nonzero; the outer loop also visits the empty row 1.` });
    return { T, lines, L, vals };
  }

  let ctx = null;
  function rebuild() {
    stop();
    // Dense and BSR have no loop nest of their own here: einsum runs a BSR operand through
    // CSR's (see .kx-blocked).
    const untraced = !K[state.fmt];
    const f = FORMATS[state.fmt];
    st.classList.toggle("is-dense", untraced);
    stFmt.forEach((n) => (n.textContent = f.name + (untraced ? "" : ` ("${state.fmt}")`)));
    if (untraced) {
      trace = []; at = -1; ctx = null; stCode.innerHTML = ""; stArrays.innerHTML = "";
      const note = state.fmt === "bsr" ? stBlocked : stDense;
      stStatus.textContent = note ? note.textContent : "";
      return;
    }
    ctx = buildTrace();
    trace = ctx.T; at = -1;
    // code with line numbers
    stCode.innerHTML = "";
    ctx.lines.forEach((ln, k) => {
      const row = el("div", "kx-line");
      row.dataset.k = k;
      row.appendChild(el("span", "kx-ln", String(k + 1)));
      const c = el("span", "kx-src"); c.innerHTML = window.ScorchHL ? window.ScorchHL.cpp(ln) : ln.replace(/</g, "&lt;");
      c.style.setProperty("--hang", (ln.match(/^ */)[0].length + 4) + "ch");  // a wrapped line continues under its code
      row.appendChild(c);
      stCode.appendChild(row);
    });
    // arrays
    stArrays.innerHTML = "";
    ctx.L.forEach((lv, d) => {
      if (lv.pos) stArrays.appendChild(arrayRow(`A${d}_pos`, "", lv.pos.map((v, k) => ({ v, key: `p${d}_${k}` })), lv.type));
      if (lv.crd) stArrays.appendChild(arrayRow(`A${d}_crd`, "", lv.crd.map((v, k) => ({ v, key: `c${d}_${k}` })), lv.type));
    });
    stArrays.appendChild(arrayRow("A_val", "", ctx.vals.map((x, k) => ({ v: x.v, key: `v_${k}` })), null));
    cellsHTML(stMx, state.M, { interactive: false });
    stB.innerHTML = ""; B.forEach((v, j) => { const c = el("span", "vec-cell", String(v)); c.dataset.j = j; stB.appendChild(c); });
    show();
  }

  function show() {
    const s = at >= 0 ? trace[at] : null;
    stCode.querySelectorAll(".kx-line").forEach((n) => n.classList.toggle("is-on", !!s && s.lines.includes(+n.dataset.k)));
    st.querySelectorAll(".is-hl, .is-row").forEach((n) => n.classList.remove("is-hl", "is-row"));
    const Cv = s ? s.C : new Array(ROWS).fill(0);
    stC.innerHTML = ""; Cv.forEach((v, i) => { const c = el("span", "vec-cell", String(v)); c.dataset.i = i; stC.appendChild(c); });
    if (s) {
      if (s.row != null) {
        stMx.querySelectorAll(`.mx-cell[data-i="${s.row}"]`).forEach((n) => n.classList.add("is-row"));
        const ci = stC.querySelector(`[data-i="${s.row}"]`); ci && ci.classList.add("is-hl");
      }
      if (s.p != null) {
        const m = stMx.querySelector(`.mx-cell[data-i="${s.i}"][data-j="${s.j}"]`); m && m.classList.add("is-hl");
        [`c1_${s.p}`, `v_${s.p}`].forEach((k) => { const n = stArrays.querySelector(`[data-key="${k}"]`); n && n.classList.add("is-hl"); });
        if (state.fmt === "oo") { const n = stArrays.querySelector(`[data-key="c0_${s.p}"]`); n && n.classList.add("is-hl"); }
        const bj = stB.querySelector(`[data-j="${s.j}"]`); bj && bj.classList.add("is-hl");
      }
      if (s.posk) s.posk.forEach((k) => { const n = stArrays.querySelector(`[data-key="p1_${k}"]`); n && n.classList.add("is-hl"); });
      if (s.r != null) { const n = stArrays.querySelector(`[data-key="c0_${s.r}"]`); n && n.classList.add("is-hl"); }
      if (s.seg) for (let p = s.seg[0]; p < s.seg[1]; p++) { const n = stArrays.querySelector(`[data-key="c0_${p}"]`); n && n.classList.add("is-hl"); }
    }
    stStatus.textContent = s ? s.msg : `Press Step to run one iteration, or Play to run them all. B = [${B.join(", ")}].`;
    stCount.textContent = `${Math.max(0, at + 1)} / ${trace.length}`;
    btnBack.disabled = at < 0;
    btnStep.disabled = at >= trace.length - 1;
    btnPlay.disabled = at >= trace.length - 1;
  }
  function stop() { clearInterval(timer); timer = 0; btnPlay.textContent = "Play"; btnPlay.setAttribute("aria-pressed", "false"); }
  btnStep.addEventListener("click", () => { stop(); if (at < trace.length - 1) { at++; show(); } });
  btnBack.addEventListener("click", () => { stop(); if (at >= 0) { at--; show(); } });
  btnReset.addEventListener("click", () => { stop(); at = -1; show(); });
  btnPlay.addEventListener("click", () => {
    if (timer) { stop(); return; }
    if (at >= trace.length - 1) at = -1;
    btnPlay.textContent = "Pause"; btnPlay.setAttribute("aria-pressed", "true");
    const tick = () => { if (at < trace.length - 1) { at++; show(); } if (at >= trace.length - 1) stop(); };
    tick();
    timer = setInterval(tick, reduce ? 1400 : 950);
  });
  state.listeners.push(rebuild);
  rebuild();
})();
