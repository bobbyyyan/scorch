# Contributing

This page lists the conventions a change to Scorch follows: code style, the
checks to run before a commit, tests, commit messages and pull requests.
{doc}`/development/building` covers the environment and how `scorch_ops` is
compiled, and {doc}`/development/testing` covers the tests in detail.

Run every command below in the `scorch` environment that `setup.sh` creates:

```bash
conda activate scorch
```

## Code style

- Format Python with [Black](https://black.readthedocs.io/) at its default line
  length, 88 columns. Indent with four spaces.
- Use `snake_case` for modules, functions and variables (`lower_and_exec_cin`,
  `from_torch`), `PascalCase` for classes (`STensor`, `TensorFormat`, `ForAll`,
  `TensorAssign`), and `UPPER_CASE` for module constants
  (`_STR_TO_LEVEL_TYPE` in `format.py`).
- Put each change in the compiler stage it belongs to: concrete index notation
  in `compiler/cin.py`, scheduling in `compiler/scheduler.py`, lowering in
  `compiler/cin_lowerer.py`, C++ emission in `compiler/codegen.py`. Fix a defect
  in the stage that causes it. {doc}`/development/architecture` maps the stages
  to files.
- Write a comment for any scheduling or storage assumption that the code does
  not state, and give the reason in the comment itself.

## Checks before a commit

```bash
bash pre-commit.sh
```

The script checks that `python3` is 3.9 or newer and then runs three commands on
`src`:

1. `black --check --diff src`
2. `mypy --install-types --non-interactive --show-error-codes --check-untyped-defs --pretty src`
3. `flake8 src`

The script does not stop at the first failure, and its exit status is that of
`flake8`, so read all of its output. Flake8 reads `.flake8`:

```ini
[flake8]
ignore = E501,E203,W503
max-line-length = 88
max-complexity = 43
```

E203 (whitespace before `:`) and W503 (line break before a binary operator)
are ignored because they conflict with Black's formatting, and E501 (line too
long) because Black sets line length. `max-complexity` bounds the cyclomatic
complexity of each function.

No CI workflow runs these checks, so run the script before you push.

If you changed anything under `src/scorch/csrc/`, there is nothing to rebuild: the
next `import scorch` (the first test the suite collects, for one) compiles
`scorch_ops` from the changed sources, headers included.

## Tests for a change

Add tests next to the code they cover: operations in
`tests/test_scorch/test_kernels*.py`, formats in
`tests/test_scorch/test_format_*.py`, code generation in
`tests/test_scorch/codegen/`. Compare each result with a PyTorch reference,
with tolerances; summation order differs between a sparse kernel and PyTorch,
so exact equality is not the right test:

```python
import torch
import scorch

A_dense = torch.tensor([[1.0, 0.0, 2.0],
                        [0.0, 3.0, 0.0],
                        [4.0, 0.0, 5.0]])
B = torch.tensor([[1.0, 2.0],
                  [3.0, 4.0],
                  [5.0, 6.0]])

A = scorch.from_torch(A_dense, "A").to_sparse("ds")     # CSR
C = scorch.matmul(A, B)                                 # dense torch.Tensor

assert torch.allclose(C, A_dense @ B, atol=1e-3, rtol=1e-3)
```

Mark a test that measures performance with `@pytest.mark.perf`, so that
`pytest -m "not perf"` skips it. If a change makes a combination in
`tests/test_scorch/test_known_compiler_gaps*.py` work, turn its `xfail` test
into an ordinary one.

## Performance changes

An optimization is accepted only if it is as fast or faster across the shapes
Scorch is used on, with no regression on any of them: SpMM with few and with
many dense columns, small and large row counts, very sparse and nearly dense
matrices, and the GCN, sparse autoencoder and sparse attention workloads. Measure
before and after on a grid of shapes, formats and densities.
If a change helps only some shapes, enable it with a runtime condition that is
false on every shape it slows down. The selector's eligibility test in
`tiling.py` is an example.

## Commit messages

Write a type, an optional scope in parentheses, and a summary in the
imperative, as in the history:

```text
feat(ops): compute batched sparse matmul by torch.matmul's rules
fix(tiling): fail closed when a tiled kernel raises in the selector
perf(scheduler): build the schedule memo key in C
docs: say Windows is untested rather than unsupported
```

Keep each commit to one change. Commit a kernel and the benchmark that measures
it separately, and a refactor separately from a change in behavior. Do not
commit compiled libraries (`*.so`), datasets or benchmark result files
(`*.csv`); `.gitignore` excludes them.

## Pull requests

- Describe what was wrong or missing and what the code does now. For a compiler
  change, name the stage: scheduling, lowering, an LLIR pass or code generation.
- List the commands you ran, for example
  `pytest tests/test_scorch/test_kernels.py -q` and `bash pre-commit.sh`.
- Link the related issue.
- For a performance change, include before and after times across the grid
  described above, in a table.
- Say whether the change affects threading or OpenMP, and on which platforms.
  macOS links PyTorch's `libomp` and Linux PyTorch's `libgomp`. The `pytest`
  workflow runs on Linux only, and no workflow measures performance, so include
  your own measurements on each platform you changed.

## See also

- {doc}`/development/building`: the environment, and how `scorch_ops` is compiled
  and cached.
- {doc}`/development/testing`: running and writing tests.
- {doc}`/development/architecture`: where each compiler stage lives.
