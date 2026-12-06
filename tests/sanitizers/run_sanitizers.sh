#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
python_bin="${PYTHON:-python}"

case "$(uname -s)" in
  Darwin)
    real_cxx="${SCORCH_SANITIZER_CXX:-/usr/bin/clang++}"
    ;;
  Linux)
    real_cxx="${SCORCH_SANITIZER_CXX:-c++}"
    ;;
  *)
    echo "ASan/UBSan harness supports Linux and macOS only" >&2
    exit 2
    ;;
esac

work_dir="$(mktemp -d "${TMPDIR:-/tmp}/scorch-sanitizers.XXXXXX")"
cleanup() {
  rm -rf "$work_dir"
}
trap cleanup EXIT

export SCORCH_SANITIZER_CXX="$real_cxx"
export SCORCH_SANITIZER_LOG="${SCORCH_SANITIZER_LOG:-$work_dir/compiler.log}"
# A JIT build runs its compiler and linker in a closed environment
# (KernelBuildOptions.build_child_environment), which neither variable above
# reaches. So CXX is a copy of sanitizer_cxx.sh with both written into its text.
# It lies in this run's work_dir, so the toolchain identity, and with it every JIT
# build directory's name, changes on every run of this harness.
real_cxx_path="$(command -v "$real_cxx" || true)"
if [[ -z "$real_cxx_path" ]]; then
  echo "Could not find the compiler $real_cxx" >&2
  exit 2
fi
export CXX="$work_dir/sanitizer_cxx.sh"
{
  echo '#!/usr/bin/env bash'
  printf 'SCORCH_SANITIZER_CXX=%q\n' "$real_cxx_path"
  printf 'SCORCH_SANITIZER_LOG=%q\n' "$SCORCH_SANITIZER_LOG"
  tail -n +2 "$repo_root/tests/sanitizers/sanitizer_cxx.sh"
} >"$CXX"
chmod +x "$CXX"
export TORCH_EXTENSIONS_DIR="$work_dir/torch_extensions"
# Scorch compiles scorch_ops the first time it is imported (the first python below
# that imports it), with CXX, into this cache. A cache in this run's work_dir means
# every run compiles a sanitized scorch_ops afresh and leaves nothing behind.
export SCORCH_CACHE_DIR="$work_dir/scorch_cache"
export MAX_JOBS="${MAX_JOBS:-2}"
mkdir -p "$TORCH_EXTENSIONS_DIR"
: >"$SCORCH_SANITIZER_LOG"

# Installs the Python package only: nothing is compiled here.
"$python_bin" -m pip install \
  --editable "$repo_root" \
  --no-build-isolation \
  --no-deps

case "$(uname -s)" in
  Linux)
    asan_runtime="$("$real_cxx" -print-file-name=libasan.so)"
    if [[ "$asan_runtime" == "libasan.so" || ! -f "$asan_runtime" ]]; then
      echo "Could not locate libasan.so with $real_cxx" >&2
      exit 2
    fi
    export LD_PRELOAD="$asan_runtime${LD_PRELOAD:+:$LD_PRELOAD}"
    linux_asan_options="detect_leaks=1:detect_stack_use_after_return=1:strict_string_checks=1:halt_on_error=1"
    export ASAN_OPTIONS="${ASAN_OPTIONS:+$ASAN_OPTIONS:}$linux_asan_options"
    required_lsan_options="leak_check_at_exit=0"
    export LSAN_OPTIONS="${LSAN_OPTIONS:+$LSAN_OPTIONS:}$required_lsan_options"
    ;;
  Darwin)
    clang_resource_dir="$("$real_cxx" -print-resource-dir)"
    asan_runtime="$clang_resource_dir/lib/darwin/libclang_rt.asan_osx_dynamic.dylib"
    if [[ ! -f "$asan_runtime" ]]; then
      echo "Could not locate the Apple Clang ASan runtime under $clang_resource_dir" >&2
      exit 2
    fi
    export DYLD_INSERT_LIBRARIES="$asan_runtime${DYLD_INSERT_LIBRARIES:+:$DYLD_INSERT_LIBRARIES}"
    # strip_env=0: by default the runtime removes itself from DYLD_INSERT_LIBRARIES
    # when a process starts, so a child a test starts from os.environ (a Python that
    # imports scorch_ops) would start without it and abort ("Interceptors are not
    # working").
    macos_asan_options="detect_stack_use_after_return=1:strict_string_checks=1:halt_on_error=1:strip_env=0"
    export ASAN_OPTIONS="${ASAN_OPTIONS:+$ASAN_OPTIONS:}$macos_asan_options"
    ;;
esac

required_ubsan_options="halt_on_error=1:print_stacktrace=1"
export UBSAN_OPTIONS="${UBSAN_OPTIONS:+$UBSAN_OPTIONS:}$required_ubsan_options"
export SCORCH_SANITIZER_RUN=1

# Import Torch first so its bundled OpenMP runtime is resident before the
# extension is loaded. This is required by macOS wheels whose libomp install
# name points at PyTorch's build-time path rather than its packaged location.
# This import compiles scorch_ops: the build runs in a child Scorch starts without
# the sanitizer runtime's variables, and this process, which has the runtime, loads
# the result.
extension_path="$($python_bin -c 'import torch, scorch_ops; print(scorch_ops.__file__)')"
undefined_symbols="$(nm -u "$extension_path")"
if ! grep -q "asan_" <<<"$undefined_symbols"; then
  echo "scorch_ops is not ASan-instrumented: $extension_path" >&2
  exit 1
fi
if ! grep -q "ubsan_" <<<"$undefined_symbols"; then
  echo "scorch_ops is not UBSan-instrumented: $extension_path" >&2
  exit 1
fi
# scorch_kernels, the library of the hand-written kernels scorch_ops loads, is compiled
# with the same CXX on the same import, and must be instrumented as well.
kernel_library_path="$($python_bin -c 'import torch, scorch; from scorch._core import _native; print(_native.kernel_library_file())')"
kernel_undefined_symbols="$(nm -u "$kernel_library_path")"
for runtime in asan_ ubsan_; do
  if ! grep -q "$runtime" <<<"$kernel_undefined_symbols"; then
    echo "scorch_kernels is not ${runtime%_}-instrumented: $kernel_library_path" >&2
    exit 1
  fi
done

# A JIT kernel is built by the compiler alone and loaded into this process, which has
# the runtime. On macOS a Python child a test starts gets the runtime through
# DYLD_INSERT_LIBRARIES read from os.environ, which holds it only while the runtime
# keeps it (strip_env=0 above).
if [[ "$(uname -s)" == "Darwin" ]]; then
  inherited="$("$python_bin" -c 'import os; print(os.environ.get("DYLD_INSERT_LIBRARIES", ""))')"
  echo "DYLD_INSERT_LIBRARIES in a sanitizer-run python: ${inherited:-unset}"
  if [[ ":$inherited:" != *":$asan_runtime:"* ]]; then
    echo "a python started here does not keep the ASan runtime in DYLD_INSERT_LIBRARIES" >&2
    exit 1
  fi
fi

if [[ "$(uname -s)" == "Linux" ]]; then
  # leak_probe.py says why it needs PYTHONMALLOC=malloc and refuses to run without it.
  PYTHONMALLOC=malloc "$python_bin" "$repo_root/tests/sanitizers/leak_probe.py"
fi

"$python_bin" -m pytest \
  -q \
  -p no:cacheprovider \
  "$repo_root/tests/sanitizers/test_native_ownership.py" \
  "$repo_root/tests/test_scorch/test_runtime_ownership_helpers.py" \
  "$repo_root/tests/test_scorch/test_generated_kernel_library.py"

# The tests must compile at least one generated kernel's translation unit (main.cpp).
# This guards against accidentally exercising only the prebuilt extension while
# generated kernels remain unsanitized.
if ! grep -q -- "fsanitize=address.*undefined" "$SCORCH_SANITIZER_LOG"; then
  echo "sanitizer compiler shim was not used" >&2
  exit 1
fi
if ! grep -q "main.cpp" "$SCORCH_SANITIZER_LOG"; then
  echo "no sanitizer-instrumented JIT translation unit was compiled" >&2
  exit 1
fi

echo "ASan/UBSan native ownership checks passed"
