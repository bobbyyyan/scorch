/* Docs pages: math, diagrams, page table of contents, the tutorials' code pane. */
(function () {
  "use strict";
  const root = document.documentElement;

  const narrow = window.matchMedia("(max-width: 640px)");

  // KaTeX
  if (window.katex) {
    document.querySelectorAll(".math[data-tex]").forEach((el) => {
      try {
        window.katex.render(el.dataset.tex, el, { displayMode: el.classList.contains("math-display"), throwOnError: false });
      } catch (e) { /* leave the TeX source visible */ }
    });
  }
  // On a narrow screen a display equation wider than the column is set smaller, down to
  // 55%; one still wider scrolls. KaTeX's width is not quite proportional to the font size,
  // so the size is corrected a few times.
  function fitMath() {
    document.querySelectorAll(".math-display").forEach((m) => {
      m.style.fontSize = "";
      if (!narrow.matches) return;
      let pct = 100;
      for (let k = 0; k < 4 && m.scrollWidth > m.clientWidth && pct > 55; k++) {
        pct = Math.max(55, Math.floor((pct * m.clientWidth) / m.scrollWidth) - 1);
        m.style.fontSize = pct + "%";
      }
    });
  }
  fitMath();
  if (document.fonts) document.fonts.ready.then(fitMath);  // KaTeX's fonts change the widths
  narrow.addEventListener("change", fitMath);
  let fitTimer = 0;
  window.addEventListener("resize", () => { clearTimeout(fitTimer); fitTimer = setTimeout(fitMath, 150); });

  // Mermaid, themed to the site
  function mermaidTheme() {
    const dark = root.dataset.theme === "dark";
    return {
      startOnLoad: false,
      theme: "base",
      fontFamily: '"Instrument Sans", system-ui, sans-serif',
      themeVariables: dark ? {
        background: "#0f0f0f", primaryColor: "#1a1a1a", primaryTextColor: "#f2f2f2", primaryBorderColor: "#ff6a3d",
        lineColor: "#b4b4b4", secondaryColor: "#1a1a1a", tertiaryColor: "#0f0f0f", fontSize: "15px",
        edgeLabelBackground: "#0f0f0f", clusterBkg: "#111111", clusterBorder: "#2b2b2b",
      } : {
        background: "#ffffff", primaryColor: "#fbf3ef", primaryTextColor: "#1d1d1f", primaryBorderColor: "#d6331a",
        lineColor: "#6f6f76", secondaryColor: "#f3f3f0", tertiaryColor: "#ffffff", fontSize: "15px",
        edgeLabelBackground: "#ffffff", clusterBkg: "#f3f3f0", clusterBorder: "#d5d4ce",
      },
      flowchart: { curve: "basis", htmlLabels: true, padding: 14, nodeSpacing: 36, rankSpacing: 46, useMaxWidth: false },
    };
  }
  const diagrams = Array.from(document.querySelectorAll("pre.mermaid"));
  diagrams.forEach((d) => (d.dataset.src = d.textContent));
  async function drawMermaid() {
    if (!window.mermaid || !diagrams.length) return;
    // a left-to-right flowchart is drawn top-down on a narrow screen
    const source = (d) => (narrow.matches ? d.dataset.src.replace(/^(\s*(?:flowchart|graph))\s+LR\b/m, "$1 TD") : d.dataset.src);
    diagrams.forEach((d) => { d.removeAttribute("data-processed"); d.innerHTML = ""; d.textContent = source(d); });
    window.mermaid.initialize(mermaidTheme());
    try { await window.mermaid.run({ nodes: diagrams }); } catch (e) { console.warn(e); }
  }
  drawMermaid();
  window.addEventListener("scorch:theme", drawMermaid);
  narrow.addEventListener("change", drawMermaid);

  // Page table of contents: highlight the section in view
  const links = Array.from(document.querySelectorAll(".docs-toc a[href^='#']"));
  const targets = links.map((a) => document.getElementById(decodeURIComponent(a.getAttribute("href").slice(1)))).filter(Boolean);
  if (targets.length) {
    let active = null;
    const set = (id) => {
      if (active === id) return;
      active = id;
      links.forEach((a) => a.classList.toggle("is-active", decodeURIComponent(a.getAttribute("href").slice(1)) === id));
    };
    const onScroll = () => {
      const y = window.scrollY + 100;
      let cur = targets[0].id;
      for (const t of targets) { if (t.getBoundingClientRect().top + window.scrollY <= y) cur = t.id; else break; }
      set(cur);
    };
    window.addEventListener("scroll", onScroll, { passive: true });
    onScroll();
  }

  // Tutorials on a wide screen: every code block moves, in order, into a pane beside the
  // text, and a marker stays where each one was. The pane brings the block for the text
  // at the reading line (30% down the window) to its top. Below 1760 px, and for
  // printing, the page goes back to one column.
  const paned = document.querySelector("article.prose[data-panes]");
  if (paned) codePane(paned);

  function codePane(article) {
    const flow = Array.from(article.childNodes);   // the page in reading order
    const els = flow.filter((n) => n.nodeType === 1);
    const blocks = els.filter((n) => n.matches(".code"));
    if (!blocks.length) return;
    const wide = window.matchMedia("(min-width: 1760px)");
    const reduce = window.matchMedia("(prefers-reduced-motion: reduce)");
    const layout = document.querySelector(".docs-layout");
    const nav = document.querySelector(".nav");
    const toc = document.querySelector(".docs-toc ul");
    const tocHome = toc && toc.parentNode;
    const here = document.querySelector(".docs-sidebar a[aria-current='page']");

    // The block each element of the text is about: text after a block explains it; a
    // heading, or a paragraph just before a block, starts the next one.
    const stepOf = new Map();
    let k = 0, next = true;
    els.forEach((n, i) => {
      if (n.matches(".code")) { k++; next = false; return; }
      if (/^H[1-4]$/.test(n.tagName)) next = true;
      const intro = next || (els[i + 1] && els[i + 1].matches(".code"));
      stepOf.set(n, Math.max(0, Math.min(intro ? k : k - 1, blocks.length - 1)));
    });

    const text = document.createElement("div");
    text.className = "pane-text";
    const pane = document.createElement("div");
    pane.className = "pane-code";
    pane.tabIndex = 0;
    pane.setAttribute("role", "region");
    pane.setAttribute("aria-label", "Code on this page");
    const end = document.createElement("div");
    end.className = "pane-end";
    const marks = blocks.map((b, i) => {
      const m = document.createElement("button");
      m.type = "button";
      m.className = "code-mark";
      m.textContent = `Code ${i + 1} of ${blocks.length}`;
      m.addEventListener("click", () => scrollTextTo(m));
      return m;
    });
    const wraps = blocks.map((b, i) => {
      const w = document.createElement("div");
      w.className = "pane-block";
      w.addEventListener("click", (e) => {
        if (i !== active && !e.target.closest(".copy")) scrollTextTo(marks[i]);
      });
      return w;
    });

    let on = false, active = -1, hidden = -1, frame = 0;
    const navBottom = () => (nav ? nav.getBoundingClientRect().bottom : 60);
    const readingLine = () => { const t = navBottom(); return t + (window.innerHeight - t) * 0.3; };
    function scrollTextTo(el) {
      const y = el.getBoundingClientRect().top + window.scrollY - readingLine() + 4;
      window.scrollTo({ top: y, behavior: reduce.matches ? "auto" : "smooth" });
    }
    function update(jump) {
      frame = 0;
      const line = readingLine();
      let s = 0;
      for (const el of text.children) {
        if (el.getBoundingClientRect().top > line) break;
        const i = marks.indexOf(el);
        s = i >= 0 ? i : stepOf.has(el) ? stepOf.get(el) : s;
      }
      // At the end of the page the sticky pane is pushed up under the nav: keep the
      // block in the part of the pane still in view.
      const h = Math.max(0, Math.round(navBottom() - pane.getBoundingClientRect().top));
      if (s === active && h === hidden) return;
      const changed = s !== active;
      active = s;
      hidden = h;
      if (changed) {
        wraps.forEach((w, i) => w.classList.toggle("is-active", i === s));
        marks.forEach((m, i) => m.classList.toggle("is-active", i === s));
      }
      const smooth = changed && !jump && !reduce.matches;
      pane.scrollTo({ top: wraps[s].offsetTop - 24 - h, behavior: smooth ? "smooth" : "auto" });
    }
    const schedule = () => { if (!frame) frame = requestAnimationFrame(() => update(false)); };

    function enter() {
      if (on) return;
      on = true;
      let b = 0;
      for (const n of flow) {
        if (n.nodeType === 1 && n.matches(".code")) { text.append(marks[b]); wraps[b].append(n); b++; }
        else text.append(n);
      }
      pane.append(...wraps, end);
      article.replaceChildren(text, pane);
      layout.classList.add("has-panes");
      if (toc && here) { toc.classList.add("side-toc"); here.after(toc); }
      window.addEventListener("scroll", schedule, { passive: true });
      window.addEventListener("resize", schedule);
      active = hidden = -1;
      update(true);
    }
    function leave() {
      if (!on) return;
      on = false;
      window.removeEventListener("scroll", schedule);
      window.removeEventListener("resize", schedule);
      article.replaceChildren(...flow);
      layout.classList.remove("has-panes");
      if (toc && tocHome) { toc.classList.remove("side-toc"); tocHome.append(toc); }
    }
    const fit = () => (wide.matches ? enter() : leave());
    fit();
    wide.addEventListener("change", fit);
    window.addEventListener("beforeprint", leave);
    window.addEventListener("afterprint", fit);
  }

  // Keep the current page visible in the sidebar
  const cur = document.querySelector(".docs-sidebar a[aria-current='page']");
  if (cur) cur.scrollIntoView({ block: "center" });
  window.scrollTo(0, 0);
  if (location.hash) { const t = document.getElementById(decodeURIComponent(location.hash.slice(1))); t && t.scrollIntoView(); }
})();
