"""``time_dict["kernel_path"]`` names the generated kernel library the call ran, or is
None when the call ran no generated library.

Every route a call can take reports it: the generated kernels of ``einsum``, ``matmul``,
``spmv`` and ``lower_and_exec_cin``, cold and warm, and the routes that run no generated
library (a prebuilt kernel of ``scorch_ops``, torch's own product, the dense ``einsum``,
the ``out=`` product, torch's sparse CSR product, the batched product). A dictionary a
caller reuses from an earlier call starts each case holding another call's values; the
call must replace ``kernel_path`` and ``eval_time`` and keep the caller's own keys.
"""

from __future__ import annotations

import os
from typing import Callable, Dict

import pytest
import torch

import scorch
from scorch import STensor
from scorch._core.ops import lower_and_exec_cin
from tests.test_scorch import test_sparse_workspace_dense_result as direct_cin

STALE = "/stale/library/of/an/earlier/call.so"


def _reused_dict() -> Dict[str, object]:
    return {"kernel_path": STALE, "eval_time": -1.0, "caller_key": "kept"}


def _csr(rows: int = 9, columns: int = 7, seed: int = 3) -> STensor:
    generator = torch.Generator().manual_seed(seed)
    dense = torch.randn(rows, columns, generator=generator, dtype=torch.float32)
    dense[torch.rand(rows, columns, generator=generator) < 0.6] = 0.0
    dense[2] = 0.0
    return STensor.from_torch(dense).to_sparse("ds")


def _dense(*shape: int, seed: int = 4) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=generator, dtype=torch.float32)


def _direct_cin(time_dict: dict) -> None:
    a, b, _ = direct_cin._operands("ds")
    program = direct_cin._program("ds", "dd", False)
    lower_and_exec_cin(program, [direct_cin.N, direct_cin.M], a, b, time_dict=time_dict)


def _torch_csr(rows: int, columns: int, seed: int) -> torch.Tensor:
    return _csr(rows, columns, seed).to_torch().to_sparse_csr()


def _sparse(
    tensor_format: str, rows: int = 9, columns: int = 7, seed: int = 3
) -> STensor:
    return STensor.from_torch(_csr(rows, columns, seed).to_torch()).to_sparse(
        tensor_format
    )


def _sddmm(time_dict: dict) -> STensor:
    """The sampled product ``S * (Q @ K.T)`` of a float32 COO ``S``, which a prebuilt
    kernel of ``scorch_ops`` computes."""

    return scorch.einsum(
        "ij,ik,jk->ij",
        _sparse("oo", 6, 5),
        STensor.from_torch(_dense(6, 4)),
        STensor.from_torch(_dense(5, 4, seed=5)),
        time_dict=time_dict,
    )


GENERATED: Dict[str, Callable[[dict], object]] = {
    "matmul csr x dense": lambda d: scorch.matmul(
        _csr(), _dense(7, 5), use_cache=False, time_dict=d
    ),
    "matmul csr x vector": lambda d: scorch.matmul(
        _csr(), _dense(7), use_cache=False, time_dict=d
    ),
    "spmv": lambda d: scorch._core.ops.spmv(
        _csr(), STensor.from_torch(_dense(7)), time_dict=d
    ),
    "einsum csr x dense": lambda d: scorch.einsum(
        "ij,jk->ik", _csr(), _dense(7, 5), use_cache=False, time_dict=d
    ),
    "lower_and_exec_cin": _direct_cin,
    "matmul dcsr x dense": lambda d: scorch.matmul(
        _sparse("ss"), _dense(7, 5), use_cache=False, time_dict=d
    ),
    "matmul sd x dense": lambda d: scorch.matmul(
        _sparse("sd"), _dense(7, 5), use_cache=False, time_dict=d
    ),
    "einsum sparse result": lambda d: scorch.einsum(
        "ij,jk->ik", _csr(), _sparse("ds", 7, 6, 8), format="ds", time_dict=d
    ),
}

NOT_GENERATED: Dict[str, Callable[[dict], object]] = {
    "prebuilt csr x dense": lambda d: scorch.matmul(_csr(), _dense(7, 5), time_dict=d),
    "prebuilt csr x vector": lambda d: scorch.matmul(_csr(), _dense(7), time_dict=d),
    "torch dense product": lambda d: scorch.matmul(
        _dense(4, 6), _dense(6, 3, seed=5), time_dict=d
    ),
    "dense einsum": lambda d: scorch.einsum(
        "ij,jk->ik", _dense(4, 6), _dense(6, 3, seed=5), time_dict=d
    ),
    "out= product": lambda d: scorch.matmul(
        _dense(4, 6), _dense(6, 3, seed=5), out=torch.empty(4, 3), time_dict=d
    ),
    "torch sparse csr product": lambda d: scorch.matmul(
        _torch_csr(9, 7, 3), _torch_csr(7, 6, 8), time_dict=d
    ),
    "prebuilt sddmm": _sddmm,
    "prebuilt coo x dense": lambda d: scorch.matmul(
        _sparse("oo"), _dense(7, 5), time_dict=d
    ),
    "prebuilt csr x csr": lambda d: scorch.matmul(
        _csr(), _sparse("ds", 7, 6, 8), time_dict=d
    ),
}


def _check_report(time_dict: dict) -> None:
    assert time_dict["caller_key"] == "kept"
    assert isinstance(time_dict["eval_time"], float) and time_dict["eval_time"] >= 0.0
    assert time_dict["kernel_path"] != STALE


@pytest.mark.parametrize("route", sorted(GENERATED))
def test_a_generated_kernel_reports_its_library_cold_and_warm(route: str) -> None:
    paths = []
    for _ in range(2):  # the first call may build; the second is served warm
        time_dict = _reused_dict()
        GENERATED[route](time_dict)
        _check_report(time_dict)
        path = time_dict["kernel_path"]
        assert isinstance(path, str) and os.path.isfile(path), path
        paths.append(path)
    assert paths[0] == paths[1]


@pytest.mark.parametrize("route", sorted(NOT_GENERATED))
def test_a_route_without_a_generated_kernel_clears_the_library(route: str) -> None:
    time_dict = _reused_dict()
    NOT_GENERATED[route](time_dict)
    _check_report(time_dict)
    assert time_dict["kernel_path"] is None


def test_the_batched_product_reports_the_rank_two_product_it_ran() -> None:
    """A sparse matrix times a stack of dense matrices runs one rank-two product, and the
    dictionary reports that product's library, or None for a prebuilt kernel."""

    time_dict = _reused_dict()
    scorch.matmul(_csr(), _dense(3, 7, 5), time_dict=time_dict)
    _check_report(time_dict)
    path = time_dict["kernel_path"]
    assert path is None or os.path.isfile(path)


def test_a_generated_call_after_a_prebuilt_one_reports_its_own_library() -> None:
    """One dictionary passed to a generated call, then a prebuilt one, then the generated
    call again: each call reports what it ran."""

    time_dict = _reused_dict()
    GENERATED["matmul csr x dense"](time_dict)
    generated = time_dict["kernel_path"]
    assert isinstance(generated, str) and os.path.isfile(generated)
    NOT_GENERATED["prebuilt csr x dense"](time_dict)
    assert time_dict["kernel_path"] is None
    NOT_GENERATED["torch dense product"](time_dict)
    assert time_dict["kernel_path"] is None
    GENERATED["matmul csr x dense"](time_dict)
    assert time_dict["kernel_path"] == generated


def test_the_prebuilt_sddmm_times_its_kernel_in_a_new_dictionary() -> None:
    """A dictionary with no earlier values gets the sampled product's kernel time."""

    time_dict: Dict[str, object] = {}
    result = _sddmm(time_dict)
    assert set(time_dict) == {"kernel_path", "eval_time"}
    assert time_dict["kernel_path"] is None
    assert isinstance(time_dict["eval_time"], float) and time_dict["eval_time"] >= 0.0
    sample = _sparse("oo", 6, 5).to_torch()
    expected = sample * (_dense(6, 4) @ _dense(5, 4, seed=5).T)
    torch.testing.assert_close(result.to_torch(), expected)


def test_a_refused_call_leaves_no_earlier_time() -> None:
    """A call refused before any kernel runs reports no time: the earlier call's time
    is gone from a reused dictionary."""

    time_dict = _reused_dict()
    with pytest.raises(Exception):
        scorch.matmul(_csr(), _dense(6, 5), time_dict=time_dict)
    assert "eval_time" not in time_dict
    assert time_dict["kernel_path"] is None
    assert time_dict["caller_key"] == "kept"


REFUSED_KEYWORD: Dict[str, Callable[[dict], object]] = {
    "matmul": lambda d: scorch.matmul(_csr(), _dense(7, 5), time_dict=d, unknown=1),
    "einsum": lambda d: scorch.einsum(
        "ij,jk->ik", _csr(), _dense(7, 5), time_dict=d, unknown=1
    ),
    "spmv": lambda d: scorch._core.ops.spmv(
        _csr(), STensor.from_torch(_dense(7)), time_dict=d, unknown=1
    ),
    "lower_and_exec_cin": lambda d: lower_and_exec_cin(
        direct_cin._program("ds", "dd", False),
        [direct_cin.N, direct_cin.M],
        *direct_cin._operands("ds")[:2],
        time_dict=d,
        unknown=1,
    ),
}


@pytest.mark.parametrize("entry", sorted(REFUSED_KEYWORD))
def test_a_refused_keyword_leaves_no_earlier_time(entry: str) -> None:
    """A keyword the entry does not take is refused before any kernel runs, and a
    reused dictionary keeps no earlier call's time or library: ``einsum``, ``spmv`` and
    ``lower_and_exec_cin`` refused the keyword before clearing them."""

    from scorch.exceptions import KeywordArgumentError, defect_code

    time_dict = _reused_dict()
    with pytest.raises(KeywordArgumentError) as refused:
        REFUSED_KEYWORD[entry](time_dict)
    assert defect_code(refused.value) == "unknown_keyword_argument"
    assert "eval_time" not in time_dict
    assert time_dict["kernel_path"] is None
    assert time_dict["caller_key"] == "kept"
