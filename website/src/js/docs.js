/* Docs pages: math, diagrams, page table of contents. */
(function () {
  "use strict";
  const root = document.documentElement;

  // KaTeX
  if (window.katex) {
    document.querySelectorAll(".math[data-tex]").forEach((el) => {
      try {
        window.katex.render(el.dataset.tex, el, { displayMode: el.classList.contains("math-display"), throwOnError: false });
      } catch (e) { /* leave the TeX source visible */ }
    });
  }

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
    diagrams.forEach((d) => { d.removeAttribute("data-processed"); d.innerHTML = ""; d.textContent = d.dataset.src; });
    window.mermaid.initialize(mermaidTheme());
    try { await window.mermaid.run({ nodes: diagrams }); } catch (e) { console.warn(e); }
  }
  drawMermaid();
  window.addEventListener("scorch:theme", drawMermaid);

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

  // Keep the current page visible in the sidebar
  const cur = document.querySelector(".docs-sidebar a[aria-current='page']");
  if (cur) cur.scrollIntoView({ block: "center" });
  window.scrollTo(0, 0);
  if (location.hash) { const t = document.getElementById(decodeURIComponent(location.hash.slice(1))); t && t.scrollIntoView(); }
})();
