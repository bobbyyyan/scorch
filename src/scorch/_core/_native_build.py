"""Build scorch_ops, Scorch's native extension, with setuptools.

``scorch._core._native`` runs this file as a script in a child process, the first time Scorch
is imported with a given PyTorch, compiler and set of native sources. It is not imported
as part of the ``scorch`` package: importing ``scorch`` needs the extension this file
builds. So it imports nothing but the standard library, setuptools and torch.

The child reads one JSON object from standard input::

    {"name": "scorch_ops", "sources": [...], "extra_compile_args": [...],
     "build_temp": "...", "build_lib": "..."}

and runs setuptools' ``build_ext`` command on that one extension with
``ScorchBuildExtension`` below, which is PyTorch's ``BuildExtension`` plus the include
paths, libraries and OpenMP settings a ``CppExtension`` would add. That is the command
``pip install`` ran when the extension was built at install time, so the compiler sees
the same flags. The finished module is ``<build_lib>/<name><EXT_SUFFIX>``.
"""

from __future__ import annotations

import glob
import json
import os
import platform
import subprocess
import sys
from typing import Any, Iterable, Optional

import torch
from torch.utils.cpp_extension import BuildExtension, include_paths, library_paths

# The extension modules Scorch compiles (scorch._core._native), each linked against torch
# and its OpenMP runtime: scorch_ops, and scorch_torch_sparse (whose at::parallel_for is
# OpenMP in torch's headers, so it needs -fopenmp and torch's runtime as well).
_TORCH_EXTENSIONS = frozenset({"scorch_ops", "scorch_torch_sparse", "scorch_blocked"})


def _extend_unique(target: Any, attribute: str, values: Iterable[str]) -> None:
    current = list(getattr(target, attribute, None) or [])
    for value in values:
        if value not in current:
            current.append(value)
    setattr(target, attribute, current)


def _dylib_install_name(path: str) -> Optional[str]:
    """The install name recorded inside a dylib, or None if it cannot be read."""
    try:
        result = subprocess.run(
            ["otool", "-D", path],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if result.returncode != 0:
        return None
    # otool -D prints the path it was given, then the install name.
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    return lines[-1] if len(lines) >= 2 else None


class ScorchBuildExtension(BuildExtension):
    """Populate the platform-specific settings normally added by CppExtension."""

    def build_extension(self, ext: Any) -> None:
        """Link as usual, then make the OpenMP reference resolvable on macOS.

        PyTorch ships its own ``libomp.dylib`` whose *install name* is
        ``/opt/llvm-openmp/lib/libomp.dylib`` -- an absolute path from the machine
        PyTorch was built on, which does not exist here. A Mach-O link records the
        dependency's install name, not the path the linker was handed, so linking
        against torch's copy produces an extension that asks the loader for
        ``/opt/llvm-openmp`` and fails to import. The ``-rpath`` we pass cannot help:
        an rpath only resolves references that are written ``@rpath/...``.

        So the reference is rewritten after the link to the copy we actually linked
        against. Doing it here rather than by hand means a fresh clone builds and
        imports; the alternative was a manual ``install_name_tool`` step that every
        rebuild silently needed and that failed as soon as the recorded path changed.
        """
        super().build_extension(ext)
        if platform.system() != "Darwin" or ext.name not in _TORCH_EXTENSIONS:
            return
        torch_omp = os.path.join(os.path.dirname(torch.__file__), "lib", "libomp.dylib")
        if not os.path.exists(torch_omp):
            return
        recorded = _dylib_install_name(torch_omp)
        if not recorded or recorded == torch_omp:
            return  # already resolvable, nothing to rewrite
        built = self.get_ext_fullpath(ext.name)
        if not os.path.exists(built):
            return
        try:
            subprocess.run(
                ["install_name_tool", "-change", recorded, torch_omp, built],
                capture_output=True,
                text=True,
                timeout=300,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            # A failed rewrite leaves exactly the extension we had before it, so the
            # build should not die here -- the import error that follows is clearer.
            pass

    def build_extensions(self) -> None:
        for extension in self.extensions:
            if extension.name not in _TORCH_EXTENSIONS:
                continue

            _extend_unique(extension, "include_dirs", include_paths())
            _extend_unique(extension, "library_dirs", library_paths())
            _extend_unique(
                extension,
                "libraries",
                ["c10", "torch", "torch_cpu", "torch_python"],
            )

            compile_args = []
            link_args = []
            torch_lib_path = os.path.join(os.path.dirname(torch.__file__), "lib")

            if os.environ.get("SCORCH_BUILD_TUNE_HOOKS"):
                compile_args.append("-DSCORCH_TUNE_HOOKS")

            # Extra -D flags for the build, so a configuration that is compile-time
            # by design -- which row-handout the SpMM uses, which narrow-k kernel owns
            # the masked widths -- can be flipped without editing a header. That is
            # what makes a two-build comparison a flag flip on ONE source tree
            # instead of two trees that have to be kept in step, and two trees
            # drifting apart is how a comparison quietly becomes one build twice.
            extra_defs = os.environ.get("SCORCH_BUILD_DEFINES", "").split()
            for d in extra_defs:
                if not d.startswith("-D"):
                    raise ValueError(
                        "SCORCH_BUILD_DEFINES takes -DNAME=VALUE tokens, got %r" % d
                    )
                compile_args.append(d)

            if platform.system() == "Darwin":
                compile_args.extend(["-Xpreprocessor", "-fopenmp"])
                torch_omp = os.path.join(torch_lib_path, "libomp.dylib")
                if os.path.exists(torch_omp):
                    link_args.extend([torch_omp, f"-Wl,-rpath,{torch_lib_path}"])
                    for header_path in (
                        "/opt/homebrew/opt/libomp/include",
                        "/usr/local/opt/libomp/include",
                    ):
                        if os.path.exists(header_path):
                            compile_args.append(f"-I{header_path}")
                            break
                else:
                    for libomp_path in (
                        "/opt/homebrew/opt/libomp",
                        "/usr/local/opt/libomp",
                    ):
                        if os.path.exists(libomp_path):
                            compile_args.append(f"-I{libomp_path}/include")
                            link_args.extend(["-lomp", f"-L{libomp_path}/lib"])
                            break
                    else:
                        link_args.append("-lomp")
            else:
                compile_args.append("-fopenmp")
                gomp_libraries = glob.glob(os.path.join(torch_lib_path, "libgomp*.so*"))
                if gomp_libraries:
                    link_args.extend(
                        [gomp_libraries[0], f"-Wl,-rpath,{torch_lib_path}"]
                    )
                else:
                    link_args.append("-fopenmp")

            _extend_unique(extension, "extra_compile_args", compile_args)
            _extend_unique(extension, "extra_link_args", link_args)

        super().build_extensions()


def main() -> None:
    """Build the extension the JSON object on standard input describes."""

    import logging

    from setuptools import Distribution, Extension

    # setup() would make setuptools report every command it runs; so the build log
    # shows the compile and link commands, as `pip install -v` showed them.
    logging.basicConfig(level=logging.INFO, format="%(message)s", stream=sys.stdout)
    from distutils import log as distutils_log

    distutils_log.set_verbosity(1)

    spec = json.load(sys.stdin)
    # The parent keys the build on the PyTorch it imported, and loads the result into
    # itself: compiling against any other would publish a module it cannot load.
    import torch

    expected_version, expected_root = spec["torch"]
    root = os.path.dirname(os.path.abspath(torch.__file__))
    if (str(torch.__version__), root) != (expected_version, expected_root):
        sys.exit(
            f"The build process imported PyTorch {torch.__version__} from {root}, but "
            f"Scorch is being imported with PyTorch {expected_version} from "
            f"{expected_root}. Scorch starts the build with the same interpreter and "
            "sys.path; something on the path differs between the two processes."
        )
    extension = Extension(
        name=spec["name"],
        sources=list(spec["sources"]),
        extra_compile_args=list(spec["extra_compile_args"]),
        language="c++",
    )
    distribution = Distribution(
        {
            "name": "scorch-native",
            "ext_modules": [extension],
            "cmdclass": {"build_ext": ScorchBuildExtension},
            "script_name": os.path.basename(__file__),
            "script_args": [],
        }
    )
    command = distribution.get_command_obj("build_ext")
    command.build_temp = spec["build_temp"]
    command.build_lib = spec["build_lib"]
    command.inplace = False
    distribution.run_command("build_ext")


if __name__ == "__main__":
    main()
