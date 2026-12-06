/* What PyTorch computes on sparse tensors.
   Reads window.SCORCH_COVERAGE (coverage-data.js, written by website/figures/sparse_coverage.py):
   for each machine measured, the outcome of every call: o (the right result), w (a wrong
   result) or e (an error). The figure shows the runs named in the figure's data-runs
   attribute, one machine at a time. */
(function () {
  "use strict";
  const D = window.SCORCH_COVERAGE;
  const fig = document.getElementById("cov");
  if (!D || !fig) return;

  const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
  const LAYOUTS = ["coo", "csr", "csc", "bsr", "bsc"];
  const DTYPES = ["float32", "float64", "float16", "bfloat16", "complex64", "int64"];
  const NAME = { coo: "COO", csr: "CSR", csc: "CSC", bsr: "BSR", bsc: "BSC" };
  const FAMILIES = [
    ["sparse x dense", "Sparse × dense"],
    ["dense x sparse", "Dense × sparse"],
    ["matrix x vector", "Matrix and vector"],
    ["sampled", "Sampled product (SDDMM)"],
  ];
  const OS = { Darwin: "macOS", Linux: "Linux", Windows: "Windows" };
  const ARCH = { arm64: "ARM64", aarch64: "ARM64", x86_64: "x86-64", AMD64: "x86-64" };
  const machine = (m) => `${OS[m.os] || m.os} (${ARCH[m.machine] || m.machine})`;
  const describe = (m) => `PyTorch ${m.torch.split("+")[0]} for ${machine(m)}, ${m.mkl ? "built with MKL" : "built without MKL"}`;

  const shown = (fig.dataset.runs || "torch").split(/\s+/);
  const runs = D.runs.filter((r) => shown.includes(r.meta.run));
  const machines = [...new Set(runs.map((r) => machine(r.meta)))];
  let current = machines[0];

  // index of each call by spelling, layouts and dtype
  const key = (spelling, layouts, dtype) => `${spelling}|${layouts.join(",")}|${dtype}`;
  const index = new Map(D.calls.map((c, i) => [key(c[1], c[2], c[3]), i]));
  const otherIndex = new Map(D.others.map((c, i) => [`${c[0]}|${c[1]}`, i]));
  const spellings = (family) => [...new Set(D.calls.filter((c) => c[0] === family).map((c) => c[1]))];

  const outcomeWord = { o: "returns the right result", w: "returns a wrong result", e: "raises" };

  function squares(cell, ids, kind) {
    const wrap = el("span", "q-row");
    for (const id of ids) {
      const q = el("i", "q");
      q.dataset.kind = kind;
      q.dataset.i = id;
      wrap.appendChild(q);
    }
    cell.appendChild(wrap);
  }

  function table(caption, columns, rows) {
    const t = el("table", "cov-grid");
    const head = el("thead"), hr = el("tr");
    hr.appendChild(el("th", "cov-corner", caption));
    for (const c of columns) { const th = el("th", null, c); th.scope = "col"; hr.appendChild(th); }
    head.appendChild(hr);
    t.appendChild(head);
    const body = el("tbody");
    // each cell carries its column's name, shown beside it when a narrow screen wraps the row
    for (const r of rows) [...r.querySelectorAll("td")].forEach((td, k) => { td.dataset.col = columns[k]; });
    for (const r of rows) body.appendChild(r);
    t.appendChild(body);
    return t;
  }

  function productRow(spelling, columns) {
    const tr = el("tr");
    const th = el("th", "cov-spelling");
    th.scope = "row";
    th.appendChild(el("code", null, spelling));
    tr.appendChild(th);
    for (const layouts of columns) {
      const td = el("td");
      td.dataset.label = `${spelling}, ${layouts.map((l) => NAME[l]).join(" × ")}`;
      squares(td, DTYPES.map((d) => index.get(key(spelling, layouts, d))), "p");
      tr.appendChild(td);
    }
    return tr;
  }

  // one sparse operand
  const oneRows = [];
  for (const [family, label] of FAMILIES) {
    const tr = el("tr", "cov-family");
    const th = el("th", null, label);
    th.colSpan = LAYOUTS.length + 1;
    th.scope = "rowgroup";
    tr.appendChild(th);
    oneRows.push(tr);
    for (const s of spellings(family)) oneRows.push(productRow(s, LAYOUTS.map((l) => [l])));
  }
  // both operands sparse: the layout pairs the data holds, in its order
  const pairs = [];
  for (const c of D.calls) if (c[0] === "sparse x sparse" && !pairs.some((p) => p.join() === c[2].join())) pairs.push(c[2]);
  const twoRows = spellings("sparse x sparse").map((s) => productRow(s, pairs));
  // other operations: one float32 call per layout
  const ops = [...new Set(D.others.map((c) => c[0]))];
  const otherRows = ops.map((op) => {
    const tr = el("tr");
    const th = el("th", "cov-spelling");
    th.scope = "row";
    th.appendChild(el("code", null, op));
    tr.appendChild(th);
    for (const l of LAYOUTS) {
      const td = el("td");
      td.dataset.label = `${op}, ${NAME[l]}`;
      squares(td, [otherIndex.get(`${op}|${l}`)], "o");
      tr.appendChild(td);
    }
    return tr;
  });

  const one = fig.querySelector("[data-cov-panel=one]");
  const two = fig.querySelector("[data-cov-panel=two]");
  const other = fig.querySelector("[data-cov-panel=other]");
  one.appendChild(table("Spelling", LAYOUTS.map((l) => NAME[l]), oneRows));
  two.appendChild(table("Spelling", pairs.map((p) => p.map((l) => NAME[l]).join("×")), twoRows));
  other.appendChild(table("Operation", LAYOUTS.map((l) => NAME[l]), otherRows));

  // machine tabs, when more than one machine was measured
  const tabs = fig.querySelector(".cov-tabs");
  if (machines.length > 1) {
    for (const m of machines) {
      const b = el("button", "fx-tab", m);
      b.type = "button";
      b.setAttribute("role", "tab");
      b.addEventListener("click", () => { current = m; paint(); });
      tabs.appendChild(b);
    }
  } else {
    tabs.remove();
  }

  const readout = fig.querySelector(".cov-readout");
  const idle = readout.textContent;
  const run = () => runs.find((r) => machine(r.meta) === current);

  function paint() {
    const r = run();
    for (const b of tabs.querySelectorAll("button")) b.setAttribute("aria-selected", String(b.textContent === current));
    for (const q of fig.querySelectorAll(".q")) {
      const s = q.dataset.kind === "p" ? r.products : r.others;
      q.dataset.o = s[q.dataset.i];
    }
    for (const td of fig.querySelectorAll("td[data-label]")) {
      const qs = [...td.querySelectorAll(".q")];
      if (qs.length === 1) {
        td.setAttribute("aria-label", `${td.dataset.label}, float32: ${outcomeWord[qs[0].dataset.o]}`);
        continue;
      }
      const by = { o: [], w: [], e: [] };
      qs.forEach((q, k) => by[q.dataset.o].push(DTYPES[k]));
      const parts = Object.entries(by).filter(([, v]) => v.length).map(([o, v]) => `${outcomeWord[o]} in ${v.join(", ")}`);
      td.setAttribute("aria-label", `${td.dataset.label}: ${parts.join("; ")}`);
    }
    const ok = r.products.split("").filter((c) => c === "o").length;
    for (const n of document.querySelectorAll("[data-cov=ok]")) n.textContent = ok.toLocaleString("en-US");
    for (const n of document.querySelectorAll("[data-cov=total]")) n.textContent = r.products.length.toLocaleString("en-US");
    for (const n of document.querySelectorAll("[data-cov=platform]")) n.textContent = describe(r.meta);
    readout.textContent = idle;
  }

  function cellText(q) {
    const r = run();
    const i = Number(q.dataset.i);
    const td = q.closest("td");
    const k = [...td.querySelectorAll(".q")].indexOf(q);
    const msgs = q.dataset.kind === "p" ? r.product_messages : r.other_messages;
    const dtype = q.dataset.kind === "p" ? DTYPES[k] : "float32";
    const what = q.dataset.o === "o" ? outcomeWord.o : `${outcomeWord[q.dataset.o]}: ${D.messages[msgs[i]] || ""}`;
    return `${td.dataset.label}, ${dtype}: ${what}`;
  }
  fig.addEventListener("mouseover", (ev) => {
    const q = ev.target.closest(".q");
    if (q) readout.textContent = cellText(q);
  });
  fig.addEventListener("click", (ev) => {
    const q = ev.target.closest(".q");
    if (q && window.ScorchSheet && window.ScorchSheet.narrow.matches) window.ScorchSheet.show(cellText(q));
  });
  fig.addEventListener("mouseleave", () => { readout.textContent = idle; });

  paint();
})();
