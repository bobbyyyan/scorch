# Scorch website

The landing page and the documentation, built from this repository into static files
and served by [Cloudflare Workers static assets](https://developers.cloudflare.com/workers/static-assets/).
The documentation pages come from `docs/source/` (MyST Markdown) and the API pages from
the docstrings in `src/scorch/`, so the site always matches the commit it was built from.

## Build

The build imports `scorch` to read docstrings, so install scorch first (see
`docs/source/getting_started/installation.md`), then:

```bash
pip install -r website/requirements.txt
cd website && npm ci && cd ..
python website/build.py          # writes website/dist/
```

Set `SITE_URL` (for example `SITE_URL=https://scorch.example.org`) to add canonical links,
absolute social-preview URLs and `sitemap.xml`.

## Preview

```bash
cd website
npx wrangler dev                 # http://localhost:8787, served as Cloudflare serves it
```

`/docs/quickstart` serves `docs/quickstart.html` and `/docs/` serves `docs/index.html`;
the build writes links in that form. A missing path gets `404.html`.

## Deploy

`.github/workflows/website.yml` builds on every pull request that touches the site, the
docs or `src/scorch/`, and deploys on pushes to `main`. It needs the repository secrets
`CLOUDFLARE_API_TOKEN` and `CLOUDFLARE_ACCOUNT_ID`, and reads `SITE_URL` from the repository
variables. To deploy by hand:

```bash
cd website
npx wrangler login
npx wrangler deploy
```

## Layout

| Path | Contents |
| --- | --- |
| `build.py` | Renders the docs (markdown-it with the MyST directives the docs use), the API pages, the search index, and the landing page. |
| `api.py` | Reads the autodoc directives in `docs/source/api/*.md` and returns each object's signature, docstring and members. |
| `src/index.html` | Landing page. `<!--HEAD-->`, `<!--NAV-->`, `<!--FOOTER-->` and `<!--SEARCH-->` are filled in by the build. |
| `src/css/` | `site.css` (shared), `landing.css`, `docs.css`. |
| `src/js/` | `site.js` (theme, search, copy buttons), `hero.js` (the Cora figure, WebGL2 with a 2D canvas fallback), `formats.js` (format explorer and loop-nest step-through), `docs.js` (math, diagrams, page contents). |
| `src/js/cora-data.js`, `src/js/kernels.js` | Data for the landing page figures, written by the scripts in `figures/`. |
| `figures/cora.py` | Writes the Cora adjacency matrix in reverse Cuthill-McKee order. |
| `figures/benchmarks.py` | Writes `src/js/bench-data.js` from runs of `bench/workloads/*.py` and `bench/kernels/kernels.py`: the speedups `bench/report.py` computes, each cell's comparison with the fastest other implementation, and the machine, without host names or paths. Run it after a new benchmark run: `python website/figures/benchmarks.py <run dir> [<run dir> ...]`. |
| `src/js/bench.js`, `src/css/bench.css` | The benchmark figures: the landing page's (`<!--BENCH:B-->`, Scorch against the fastest other implementation) and the `bench-results` directive's in the docs. The build writes their text and tables; the script draws the charts. |
| `figures/kernels.py` | Writes the SpMV loop nests Scorch generates for the example matrix in CSR, DCSR and COO. Run it after a change to code generation: `PYTHONPATH=src python website/figures/kernels.py`. |
| `src/fonts/` | Instrument Sans and JetBrains Mono, both under the SIL Open Font License (license files alongside). |

KaTeX and mermaid are npm dependencies; the build copies them into `dist/assets/vendor/`.
