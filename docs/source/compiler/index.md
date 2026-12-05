# Compiler internals

When `scorch.matmul` or `scorch.einsum` finds no hand-written kernel for a call,
Scorch generates a C++ kernel for the call's expression, formats and dtypes,
compiles it into a shared library, and caches the library. This section describes
that compiler, one stage at a time, for readers who want to change it or understand
the kernels it produces.

```{mermaid}
flowchart LR
    D[Dispatch<br/>ops.py] --> C[Concrete index notation<br/>cin.py]
    C --> S[Scheduling<br/>scheduler.py]
    S --> L[Lowering to LLIR<br/>cin_lowerer.py]
    L --> G[C++ generation<br/>codegen.py]
    G --> J[Build and load<br/>utils.py]
    J --> E[Run<br/>scorch_ops]
```

Start with {doc}`pipeline`, which follows one call through every stage. The other
pages describe concrete index notation, scheduling and lowering, workspaces, and code
generation with the kernel build.

```{toctree}
:hidden:

pipeline
index_notation
lowering
codegen
workspaces
```
