import torch

from scorch import STensor
from scorch._core.prebuilt_kernels import resolve_prebuilt_matmul


def test_resolve_prebuilt_spmm_float64_symbol():
    """float64 CSR x dense resolves the drop-in kernel, not the reference one.

    It used to name ``prebuilt_spmm_csr_f64`` -- ``spmm_csr_typed<double>``, the
    reference kernel. ``spmm_csr_double_v2`` is the float32 drop-in instantiated at
    double, and it is now first in the registry's float64 candidate list; the two
    older symbols remain behind it as the fallback if the extension predates it.
    """
    torch.manual_seed(0)
    n = 16
    a_torch = (torch.rand(n, n, dtype=torch.float64) * (torch.rand(n, n) < 0.2)).contiguous()
    b_torch = torch.rand(n, n, dtype=torch.float64)

    a = STensor.from_torch(a_torch.to_sparse_csr())
    b = STensor.from_torch(b_torch).to_dense()

    resolved = resolve_prebuilt_matmul(a, b)
    assert resolved is not None
    assert resolved.symbol_name == "spmm_csr_double_v2"


def test_resolve_prebuilt_spmv_int64_symbol():
    a_torch = torch.tensor(
        [
            [1, 0, 2, 0],
            [0, 3, 0, 4],
            [0, 0, 0, 0],
            [5, 0, 0, 6],
        ],
        dtype=torch.int64,
    )
    x_torch = torch.tensor([1, 2, 3, 4], dtype=torch.int64)

    a = STensor.from_torch(a_torch).to_sparse("ds")
    x = STensor.from_torch(x_torch).to_dense()

    resolved = resolve_prebuilt_matmul(a, x)
    assert resolved is not None
    assert resolved.symbol_name == "prebuilt_spmv_csr_i64"


def test_resolve_prebuilt_skips_output_format_mismatch():
    torch.manual_seed(1)
    n = 8
    a_torch = torch.rand(n, n, dtype=torch.float32) * (torch.rand(n, n) < 0.3)
    b_torch = torch.rand(n, n, dtype=torch.float32) * (torch.rand(n, n) < 0.3)

    a = STensor.from_torch(a_torch).to_sparse("ds")
    b = STensor.from_torch(b_torch).to_sparse("ds")

    resolved = resolve_prebuilt_matmul(a, b, output_format="dd")
    assert resolved is None


def test_the_extension_says_whether_its_tune_hooks_are_compiled_in():
    """`scorch_ops.spmm_tune_hooks` must exist, and must be a bool.

    The SpMM A/B harnesses select between two kernel paths with an environment
    variable that `spmm_csr_v2_core` reads per call. Run against a build without
    `-DSCORCH_TUNE_HOOKS` those getenvs are not in the binary, both arms take the same
    path, and the harness reports a tight ~1.000 that is indistinguishable from "the
    change under test does nothing" -- which is exactly what happened once, for about
    400 cells. This attribute is how a harness tells the two apart, so it is worth a
    test of its own: deleting it would not break any kernel, it would quietly restore
    the ability to publish that null.
    """
    import scorch_ops

    flag = getattr(scorch_ops, "spmm_tune_hooks", None)
    assert isinstance(flag, bool), (
        "scorch_ops must publish spmm_tune_hooks as a bool; got "
        f"{flag!r} of type {type(flag).__name__}"
    )
