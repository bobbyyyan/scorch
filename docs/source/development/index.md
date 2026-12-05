# Develop

These pages cover building Scorch from source, the layout of the repository,
the tests, and the conventions for a change.

::::{grid} 1 1 2 2
:gutter: 3

:::{grid-item-card} {octicon}`git-pull-request;1.5em;sd-text-primary` Contributing
:link: contributing
:link-type: doc
Code style, the checks in `pre-commit.sh`, tests, commit messages and pull
requests.
:::

:::{grid-item-card} {octicon}`tools;1.5em;sd-text-primary` Building from source
:link: building
:link-type: doc
The editable install, the `scorch_ops` extension, and how generated kernels are
built and cached.
:::

:::{grid-item-card} {octicon}`file-directory;1.5em;sd-text-primary` Architecture
:link: architecture
:link-type: doc
The repository layout and the files of each compiler stage.
:::

:::{grid-item-card} {octicon}`beaker;1.5em;sd-text-primary` Testing
:link: testing
:link-type: doc
Running pytest, the correctness convention, the session fixtures, and CI.
:::

::::

```{toctree}
:hidden:

contributing
building
architecture
testing
```
