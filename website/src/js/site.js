/* Shared behavior: theme, copy buttons, tabs, nav state, search, C++ highlighter. */
(function () {
  "use strict";
  const root = document.documentElement;
  const ROOT = root.dataset.root || "./";

  // ---------- theme ----------
  const themeBtn = document.querySelector(".theme-toggle");
  if (themeBtn) {
    themeBtn.addEventListener("click", () => {
      const next = root.dataset.theme === "dark" ? "light" : "dark";
      root.dataset.theme = next;
      try { localStorage.setItem("scorch-theme", next); } catch (e) {}
      themeBtn.setAttribute("aria-label", next === "dark" ? "Use light theme" : "Use dark theme");
      window.dispatchEvent(new CustomEvent("scorch:theme"));
    });
  }

  // ---------- copy buttons ----------
  const COPY_ICON = '<svg viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" aria-hidden="true"><rect x="5.5" y="5.5" width="8" height="8" rx="1.5"/><path d="M10.5 5.5V3.5a1 1 0 0 0-1-1h-6a1 1 0 0 0-1 1v6a1 1 0 0 0 1 1h2"/></svg>';
  // The code as written: the text of every line, trailing comments included (a narrow
  // screen hides them behind numbered markers), without the markers.
  function sourceText(pre) {
    const c = pre.cloneNode(true);
    c.querySelectorAll(".callout").forEach((n) => n.remove());
    return c.textContent;
  }
  function addCopy(block) {
    if (block.querySelector(":scope > .copy")) return;
    const pre = block.querySelector("pre");
    if (!pre) return;
    const b = document.createElement("button");
    b.type = "button"; b.className = "copy"; b.innerHTML = COPY_ICON + "<span>Copy</span>";
    b.setAttribute("aria-label", "Copy code");
    b.addEventListener("click", async () => {
      let text = block.dataset.copy != null ? block.dataset.copy
        : pre.dataset.copy != null ? pre.dataset.copy : sourceText(pre);
      text = text.replace(/\n$/, "");
      try { await navigator.clipboard.writeText(text); }
      catch (e) {
        const ta = document.createElement("textarea"); ta.value = text; document.body.appendChild(ta); ta.select();
        try { document.execCommand("copy"); } catch (e2) {} ta.remove();
      }
      b.dataset.done = ""; b.querySelector("span").textContent = "Copied";
      setTimeout(() => { delete b.dataset.done; b.querySelector("span").textContent = "Copy"; }, 1600);
    });
    block.appendChild(b);
  }
  document.querySelectorAll(".code").forEach(addCopy);
  window.ScorchCopy = addCopy;

  // ---------- tabs ----------
  document.querySelectorAll("[role=tablist][data-tabs]").forEach((list) => {
    const tabs = Array.from(list.querySelectorAll("[role=tab]"));
    const select = (t, focus) => {
      tabs.forEach((x) => {
        const on = x === t;
        x.setAttribute("aria-selected", String(on));
        x.tabIndex = on ? 0 : -1;
        const panel = document.getElementById(x.getAttribute("aria-controls"));
        if (panel) panel.hidden = !on;
      });
      if (focus) t.focus();
    };
    tabs.forEach((t, k) => {
      t.addEventListener("click", () => select(t));
      t.addEventListener("keydown", (e) => {
        if (e.key === "ArrowRight") { select(tabs[(k + 1) % tabs.length], true); e.preventDefault(); }
        if (e.key === "ArrowLeft") { select(tabs[(k + tabs.length - 1) % tabs.length], true); e.preventDefault(); }
      });
    });
  });

  // ---------- wording for touch screens ----------
  if (matchMedia("(hover: none)").matches) {
    document.querySelectorAll("[data-touch]").forEach((el) => { el.textContent = el.dataset.touch; });
  }

  // ---------- mobile menu ----------
  const menuBtn = document.querySelector(".nav-menu-btn");
  if (menuBtn) {
    menuBtn.addEventListener("click", () => {
      const open = document.body.classList.toggle("menu-open");
      menuBtn.setAttribute("aria-expanded", String(open));
    });
  }

  // ---------- C++ highlighter (for generated kernels shown in the page) ----------
  const KW = new Set(["for", "while", "if", "else", "return", "const", "auto", "static", "inline"]);
  const KT = new Set(["int", "int64_t", "float", "double", "void", "bool", "size_t"]);
  function esc(s) { return s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;"); }
  function cpp(line) {
    if (/^\s*#/.test(line)) return `<span class="cp">${esc(line)}</span>`;
    const re = /(\/\/.*$)|("(?:[^"\\]|\\.)*")|(\b\d+(?:\.\d+)?\b)|([A-Za-z_]\w*)|(\s+)|([^\sA-Za-z_\d])/g;
    let out = "", m;
    while ((m = re.exec(line))) {
      if (m[1]) out += `<span class="c1">${esc(m[1])}</span>`;
      else if (m[2]) out += `<span class="s">${esc(m[2])}</span>`;
      else if (m[3]) out += `<span class="mi">${m[3]}</span>`;
      else if (m[4]) out += KW.has(m[4]) ? `<span class="k">${m[4]}</span>` : KT.has(m[4]) ? `<span class="kt">${m[4]}</span>` : `<span class="n">${m[4]}</span>`;
      else if (m[5]) out += m[5];
      else out += `<span class="o">${esc(m[6])}</span>`;
    }
    return out;
  }
  window.ScorchHL = { cpp };

  // ---------- search ----------
  const dlg = document.getElementById("search");
  const triggers = document.querySelectorAll("[data-search-open]");
  if (dlg) {
    const input = dlg.querySelector("input");
    const list = dlg.querySelector(".search-results");
    let index = null, sel = 0, results = [];
    function load() {
      if (index || window.SCORCH_SEARCH) { index = index || window.SCORCH_SEARCH; return Promise.resolve(); }
      return new Promise((res) => {
        const s = document.createElement("script");
        s.src = ROOT + "docs/search-index.js";
        s.onload = () => { index = window.SCORCH_SEARCH || []; res(); };
        s.onerror = () => { index = []; res(); };
        document.head.appendChild(s);
      });
    }
    function open() {
      load().then(() => { run(); });
      if (!dlg.open) dlg.showModal();
      input.select();
    }
    triggers.forEach((t) => t.addEventListener("click", open));
    document.addEventListener("keydown", (e) => {
      if ((e.key === "k" && (e.metaKey || e.ctrlKey)) || (e.key === "/" && !/input|textarea|select/i.test(document.activeElement.tagName))) {
        e.preventDefault(); open();
      }
    });
    dlg.addEventListener("click", (e) => { if (e.target === dlg) dlg.close(); });
    function score(entry, terms) {
      let s = 0;
      const t = entry.t.toLowerCase(), h = (entry.h || "").toLowerCase(), b = entry.b.toLowerCase();
      for (const q of terms) {
        let hit = false;
        if (h.includes(q)) { s += h.startsWith(q) ? 14 : 9; hit = true; }
        if (t.includes(q)) { s += 6; hit = true; }
        if (b.includes(q)) { s += 2 + Math.min(3, b.split(q).length - 2); hit = true; }
        if (!hit) return 0;
      }
      return s;
    }
    function mark(text, terms) {
      let out = esc(text);
      terms.forEach((q) => { if (q.length > 1) out = out.replace(new RegExp(q.replace(/[.*+?^${}()|[\]\\]/g, "\\$&"), "gi"), (m) => `<mark>${m}</mark>`); });
      return out;
    }
    function snippet(b, terms) {
      const low = b.toLowerCase();
      let k = -1;
      for (const q of terms) { k = low.indexOf(q); if (k >= 0) break; }
      const start = Math.max(0, k - 40);
      return (start > 0 ? "…" : "") + b.slice(start, start + 140);
    }
    function run() {
      const q = input.value.trim().toLowerCase();
      list.innerHTML = "";
      if (!index) return;
      if (!q) { results = index.filter((e) => !e.a).slice(0, 8); }
      else {
        const terms = q.split(/\s+/).filter(Boolean);
        results = index.map((e) => [score(e, terms), e]).filter((x) => x[0] > 0).sort((a, b) => b[0] - a[0]).slice(0, 24).map((x) => x[1]);
      }
      sel = 0;
      if (!results.length) { list.innerHTML = `<li class="search-empty">No pages match “${esc(input.value)}”. Try a function name such as einsum, or a format such as CSR.</li>`; return; }
      const terms = q.split(/\s+/).filter(Boolean);
      results.forEach((e, k) => {
        const li = document.createElement("li");
        li.setAttribute("role", "option");
        li.setAttribute("aria-selected", String(k === 0));
        li.innerHTML = `<a href="${ROOT}${e.u}"><span class="crumb">${esc(e.s || "")}</span><span class="title">${mark(e.h || e.t, terms)}</span>${q ? `<span class="snip">${mark(snippet(e.b, terms), terms)}</span>` : ""}</a>`;
        list.appendChild(li);
      });
    }
    input.addEventListener("input", run);
    input.addEventListener("keydown", (e) => {
      const items = list.querySelectorAll("li[role=option]");
      if (e.key === "ArrowDown" || e.key === "ArrowUp") {
        e.preventDefault();
        if (!items.length) return;
        items[sel].setAttribute("aria-selected", "false");
        sel = (sel + (e.key === "ArrowDown" ? 1 : items.length - 1)) % items.length;
        items[sel].setAttribute("aria-selected", "true");
        items[sel].scrollIntoView({ block: "nearest" });
      } else if (e.key === "Enter") {
        const a = items[sel] && items[sel].querySelector("a");
        if (a) { window.location.href = a.href; dlg.close(); }
      }
    });
  }

  // ---------- a sheet for tapped figure cells on narrow screens ----------
  const narrow = window.matchMedia("(max-width: 640px)");
  let sheet = null;
  window.ScorchSheet = {
    narrow,
    show(text) {
      if (!sheet) {
        sheet = document.createElement("div");
        sheet.className = "sheet";
        sheet.setAttribute("role", "status");
        sheet.innerHTML = '<p></p><button type="button">Close</button>';
        sheet.querySelector("button").addEventListener("click", () => { sheet.hidden = true; });
        document.addEventListener("keydown", (e) => { if (e.key === "Escape") sheet.hidden = true; });
        document.body.appendChild(sheet);
      }
      sheet.querySelector("p").textContent = text;
      sheet.hidden = false;
    },
  };
})();
