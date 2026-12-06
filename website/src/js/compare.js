/* What PyTorch and Scorch compute on sparse tensors.
   Reads window.SCORCH_COMPARE (compare-data.js, written by website/figures/sparse_coverage.py):
   for each machine and library, the outcome of every operation x format x dtype: o (the right
   result), w (a wrong result), e (an error) or n (the library has no such format). Each
   operation gets a row per PyTorch build measured and a row for Scorch, over the same format
   columns. */
(function () {
  "use strict";
  const D = window.SCORCH_COMPARE;
  const fig = document.getElementById("cmp");
  if (!D || !fig) return;

  const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
  const FORMAT_NAME = { coo: "COO", csr: "CSR", csc: "CSC", dcsr: "DCSR", dcsc: "DCSC", bsr: "BSR", bsc: "BSC", coo3: "COO", csf: "CSF", dss: "dss" };
  const SCORCH_CALL = {
    spmm: "scorch.einsum('ij,jk->ik', A, X)", dxs: "scorch.einsum('ij,jk->ik', X, A)",
    spmv: "scorch.einsum('ij,j->i', A, v)", vxs: "scorch.einsum('i,ij->j', w, A)",
    spgemm: "scorch.einsum('ij,jk->ik', A, B)", spgemm_csr: "scorch.einsum('ij,jk->ik', A, B)",
    sddmm: "scorch.einsum('ij,ik,kj->ij', M, X, Y)", mul_ss: "scorch.einsum('ij,ij->ij', A, B)",
    mul_sd: "scorch.einsum('ij,ij->ij', A, D)", add_ss: "A + B",
    rowsum: "scorch.einsum('ij->i', A)", ttv: "scorch.einsum('ijk,k->ij', T, v)",
    ttm: "scorch.einsum('ijk,kl->ijl', T, M)", mttkrp: "scorch.einsum('ijk,jr,kr->ir', T, B, C)",
  };
  const OS = { Darwin: "macOS", Linux: "Linux", Windows: "Windows" };
  const ARCH = { arm64: "ARM64", aarch64: "ARM64", x86_64: "x86-64", AMD64: "x86-64" };
  const machine = (m) => `${OS[m.os] || m.os} (${ARCH[m.machine] || m.machine})`;

  const cellIndex = new Map(D.cells.map((c, i) => [c.join("|"), i]));
  // The rows of each operation: one per PyTorch build measured (without MKL first), then
  // Scorch, in one row when its results are the same on every machine.
  const torchRuns = D.runs.filter((r) => r.meta.run === "torch").sort((a, b) => Number(a.meta.mkl) - Number(b.meta.mkl));
  const scorchRuns = D.runs.filter((r) => r.meta.run === "scorch");
  const ROWS = torchRuns.map((r) => ({
    lib: "torch", run: r,
    label: torchRuns.length > 1 ? `PyTorch, ${r.meta.mkl ? "MKL" : "no MKL"}` : "PyTorch",
    name: `PyTorch ${r.meta.torch.split("+")[0]} for ${machine(r.meta)}, ${r.meta.mkl ? "built with MKL" : "built without MKL"}`,
  }));
  const scorchSame = scorchRuns.every((r) => r.outcomes === scorchRuns[0].outcomes);
  for (const r of scorchSame ? scorchRuns.slice(0, 1) : scorchRuns) {
    ROWS.push({ lib: "scorch", run: r, label: scorchSame ? "Scorch" : `Scorch, ${machine(r.meta)}`,
                name: scorchSame ? "Scorch" : `Scorch on ${machine(r.meta)}` });
  }

  function grid(formats, ops) {
    const t = el("table", "cmp-grid");
    const hr = el("tr");
    hr.appendChild(el("th", "cmp-corner", "Operation"));
    hr.appendChild(el("th", "cmp-corner", ""));
    for (const f of formats) { const th = el("th", null, FORMAT_NAME[f]); th.scope = "col"; hr.appendChild(th); }
    const head = el("thead"); head.appendChild(hr); t.appendChild(head);
    const body = el("tbody");
    for (const [key, label] of ops) {
      ROWS.forEach((spec, k) => {
        const tr = el("tr", k === 0 ? "cmp-first" : k === ROWS.length - 1 ? "cmp-last" : "cmp-mid");
        if (k === 0) {
          const th = el("th", "cmp-op", label);
          th.scope = "rowgroup";
          th.rowSpan = ROWS.length;
          tr.appendChild(th);
        }
        tr.appendChild(el("td", `cmp-lib cmp-${spec.lib}`, spec.label));
        for (const f of formats) {
          const td = el("td");
          td.dataset.op = key; td.dataset.format = f; td.dataset.lib = spec.lib; td.dataset.row = k; td.dataset.label = label;
          const row = el("span", "q-row");
          for (const d of D.dtypes) {
            const q = el("i", "q");
            q.dataset.i = cellIndex.get([key, f, d].join("|"));
            q.dataset.dtype = d;
            row.appendChild(q);
          }
          td.appendChild(row);
          td.appendChild(el("span", "cmp-none", "no such format"));
          tr.appendChild(td);
        }
        body.appendChild(tr);
      });
    }
    t.appendChild(body);
    return t;
  }

  const ops2 = D.ops.filter(([k]) => D.cells.some((c) => c[0] === k && D.formats.includes(c[1])));
  const ops3 = D.ops.filter(([k]) => D.cells.some((c) => c[0] === k && D.formats3d.includes(c[1])));
  fig.querySelector("[data-cmp-panel=matrices]").appendChild(grid(D.formats, ops2));
  fig.querySelector("[data-cmp-panel=tensors]").appendChild(grid(D.formats3d, ops3));

  fig.querySelector(".cmp-tabs").remove();

  const readout = fig.querySelector(".cmp-readout");
  const idle = readout.textContent;
  const word = { o: "computes", w: "returns a wrong result", e: "raises" };

  function paint() {
    for (const td of fig.querySelectorAll("td[data-row]")) {
      const spec = ROWS[td.dataset.row];
      const qs = [...td.querySelectorAll(".q")];
      qs.forEach((q) => { q.dataset.o = spec.run.outcomes[q.dataset.i]; });
      const none = qs.every((q) => q.dataset.o === "n");
      td.classList.toggle("is-none", none);
      const where = `${spec.name}, ${td.dataset.label}, ${FORMAT_NAME[td.dataset.format]}`;
      if (none) { td.setAttribute("aria-label", `${where}: no such format`); continue; }
      const ok = qs.filter((q) => q.dataset.o === "o").map((q) => q.dataset.dtype);
      const no = qs.filter((q) => q.dataset.o !== "o").map((q) => q.dataset.dtype);
      td.setAttribute("aria-label", `${where}: ` + (ok.length ? `computes in ${ok.join(", ")}` : "computes in no dtype") +
        (no.length && ok.length ? `; not in ${no.join(", ")}` : ""));
    }
    const count = (r) => {
      const o = r.outcomes.split("");
      return [o.filter((c) => c === "o").length, o.filter((c) => c !== "n").length].map((n) => n.toLocaleString("en-US"));
    };
    for (const spec of ROWS) {
      const tag = spec.lib === "torch" ? `torch-${spec.run.meta.mkl ? "mkl" : "nomkl"}` : "scorch";
      const [ok, total] = count(spec.run);
      for (const n of document.querySelectorAll(`[data-cmp="${tag}-ok"]`)) n.textContent = ok;
      for (const n of document.querySelectorAll(`[data-cmp="${tag}-total"]`)) n.textContent = total;
    }
    readout.textContent = idle;
  }

  fig.addEventListener("mouseover", (ev) => {
    const q = ev.target.closest(".q");
    if (!q) return;
    const td = q.closest("td");
    const spec = ROWS[td.dataset.row];
    const lib = spec.lib, r = spec.run, i = Number(q.dataset.i), o = q.dataset.o;
    const head = `${spec.name}, ${td.dataset.label}, ${FORMAT_NAME[td.dataset.format]}, ${q.dataset.dtype}: `;
    if (o === "n") { readout.textContent = head + "no such format"; return; }
    if (lib === "scorch") {
      const msg = r.detail[i] >= 0 ? D.messages[r.detail[i]] : "";
      readout.textContent = head + (o === "o" ? `computes with ${SCORCH_CALL[td.dataset.op]}` : `${word[o]}: ${msg}`);
      return;
    }
    const detail = r.detail[i];
    const okSp = detail.filter((d) => d[1] === "o").map((d) => D.spellings[d[0]]);
    if (okSp.length) { readout.textContent = head + `computes with ${okSp.join(", ")}`; return; }
    const first = detail[0];
    const rest = detail.length - 1;
    readout.textContent = head + `no spelling computes it. ${D.spellings[first[0]]} ${word[first[1]]}: ${first[2] >= 0 ? D.messages[first[2]] : ""}` +
      (rest > 0 ? ` (and ${rest} other spelling${rest > 1 ? "s" : ""} fail${rest > 1 ? "" : "s"})` : "");
  });
  fig.addEventListener("mouseleave", () => { readout.textContent = idle; });

  paint();
})();
