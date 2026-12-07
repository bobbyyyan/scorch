# Scorch documentation

This directory holds the source of the Scorch documentation: MyST Markdown pages in
`source/`. `website/build.py` renders them, together with the API reference from the
docstrings in `src/scorch/`, into the documentation part of the Scorch website. See
`website/README.md` for building, previewing and deploying the site.

## Building locally

From the repository root, with scorch installed (`pip install -e .`):

```bash
pip install -r website/requirements.txt
cd website && npm ci && cd ..
python website/build.py
cd website && npx wrangler dev     # http://localhost:8787
```

The build stops with an error on a directive or role it does not render, on a
`{ref}` to a missing target, on an API object it cannot import, and on a page that
contains a path from a maintainer's machine.

## Writing pages

- The sidebar follows the `toctree` directives in `source/index.md` and the section
  index pages; a new page needs an entry in one of them.
- Markdown: CommonMark with tables, strikethrough, front matter, `:::` fences,
  definition lists and `$...$` / `$$...$$` math.
- Directives: the admonitions (`note`, `tip`, `warning`, `important`, `caution`,
  `seealso`, `attention`, `danger`, `hint`, `error`, `admonition`), `toctree`,
  `mermaid`, `code-block`, `math`, `glossary`, `contents`, `grid` and
  `grid-item-card`, `literalinclude`, and `eval-rst` holding `autofunction`,
  `autoclass`, `automethod` or `autodata` (with `:members:`, `:special-members:` and
  `:undoc-members:`), and `bench-results`, the benchmark figures drawn from
  `website/src/js/bench-data.js` (`:design: A` shows every implementation in every
  cell, `:design: B` Scorch against the fastest other; `:workloads:` limits them; the
  kernel benchmark has one form for both, a scatter panel per operation).
- `literalinclude` shows a file of the repository, as Sphinx does: the path is relative
  to the page (or to `source/` when it starts with `/`), with the options `:language:`,
  `:start-after:` or `:start-at:`, `:end-before:` or `:end-at:` (the `-at` forms keep
  the line with the marker), `:lines:` (for example `1-20,25`, numbered within what
  the markers keep) and `:dedent:` (removes the indentation of an excerpt from inside
  a class). A missing file, a marker that is not found or a line
  number past the end stops the build. The tutorials include the examples' `model.py`
  files this way, so the code on the page is the code that is tested.
- Roles: `func`, `class`, `meth`, `attr`, `mod`, `data`, `obj`, `exc`, `doc`, `term`,
  `ref` and `math`. A `(name)=` line before a heading makes a target for `{ref}`.
- Docstrings are NumPy style (Parameters, Returns, Raises, See Also, Notes, Examples).
  To document a new public object, add an `autofunction` or `autoclass` entry to the
  matching page in `source/api/`.
- When a page moves, add its old and new path to `REDIRECTS` in `website/build.py`;
  the build writes a permanent redirect for each.
- Make every code example runnable, and check sparse results against a PyTorch
  reference with `torch.allclose(..., atol=1e-3, rtol=1e-3)`, as the tests do.

`source/_static/img/` holds the logo that the repository README shows.
