"""What Scorch keeps about an operand the caller has dropped, and where it keeps it.

The structure registry, the write witnesses and the validation memo add records for every new
operand (record_memory.h). A program that builds a new torch CSR operand for every call -- a
sparse autoencoder's decode -- used to leave each call's records, and the torch storage objects
and version counter they reference, until a table doubled and swept: 32 to 64 calls' worth. Under
glibc those objects sat among the caller's tensors and stopped a freed output from being reused,
so every output came from new pages and the heap grew by an output a call. Now each table releases
the dead entries among its last inserts when it next adds one (AbiRecentEntries, native_abi.h),
and the records themselves are in memory of their own.
"""

import ctypes
import gc
import resource
import sys

import pytest
import torch

import scorch
import scorch_ops


def operand_parts(rows, cols, per_row, seed=0):
    generator = torch.Generator().manual_seed(seed)
    picks = torch.rand((rows, cols), generator=generator).topk(per_row, dim=1).indices
    crow = torch.arange(0, rows * per_row + 1, per_row)
    col = picks.reshape(-1).contiguous()
    values = torch.rand(rows * per_row, generator=generator)
    return crow, col, values


def new_operand(parts, rows, cols):
    crow, col, values = parts
    return torch.sparse_csr_tensor(
        crow.clone(), col.clone(), values.clone(), size=(rows, cols)
    )


def table_sizes():
    watched, witnessed = scorch_ops.abi_watch_size()
    return (
        scorch_ops.torch_structure_count(),
        watched,
        witnessed,
        scorch_ops.abi_memo_size(),
    )


def test_a_dropped_operands_records_are_released_by_the_next_call():
    rows, cols, per_row = 64, 512, 4
    parts = operand_parts(rows, cols, per_row)
    b = torch.rand(cols, 8)
    gc.collect()
    before = table_sizes()
    for call in range(40):
        a = new_operand(parts, rows, cols)
        torch.testing.assert_close(scorch.matmul(a, b), torch.sparse.mm(a, b))
        del a
        grown = tuple(now - then for now, then in zip(table_sizes(), before))
        # One operand's entries at most: the dropped one of this call, until the next call adds
        # its own. (The tables could also hold fewer than before, if one swept.)
        assert all(
            g <= bound for g, bound in zip(grown, (1, 2, 1, 1))
        ), f"call {call}: (structures, storages watched, counters, verdicts) grew by {grown}"


def test_record_memory_does_not_grow_with_new_operands():
    rows, cols, per_row = 64, 512, 4
    parts = operand_parts(rows, cols, per_row)
    b = torch.rand(cols, 8)
    for _ in range(4):
        scorch.matmul(new_operand(parts, rows, cols), b)
    gc.collect()
    settled = scorch_ops.record_memory_in_use()
    for _ in range(40):
        scorch.matmul(new_operand(parts, rows, cols), b)
    gc.collect()
    grew = scorch_ops.record_memory_in_use() - settled
    assert (
        grew <= 0
    ), f"the tables' records grew by {grew} bytes over 40 dropped operands"


def test_records_of_live_operands_are_kept():
    rows, cols, per_row = 64, 512, 4
    b = torch.rand(cols, 8)
    held = []
    for seed in range(12):
        held.append(new_operand(operand_parts(rows, cols, per_row, seed), rows, cols))
        scorch.matmul(held[-1], b)
    for i, a in enumerate(held):
        assert (
            scorch_ops.torch_structure_state(a) is not None
        ), f"operand {i}'s sighting was released while the operand was alive"
        torch.testing.assert_close(scorch.matmul(a, b), torch.sparse.mm(a, b))


class _MallInfo2(ctypes.Structure):
    _fields_ = [
        (name, ctypes.c_size_t)
        for name in (
            "arena",
            "ordblks",
            "smblks",
            "hblks",
            "hblkhd",
            "usmblks",
            "fsmblks",
            "uordblks",
            "fordblks",
            "keepcost",
        )
    ]


def _mallinfo2():
    if not sys.platform.startswith("linux"):
        return None
    try:
        libc = ctypes.CDLL(None)
        function = libc.mallinfo2
    except (OSError, AttributeError):
        return None
    function.restype = _MallInfo2
    return function


@pytest.mark.skipif(
    _mallinfo2() is None, reason="needs glibc's mallinfo2 (glibc 2.33 or later)"
)
def test_outputs_reuse_the_heap_when_each_call_has_a_new_operand():
    # A sparse autoencoder's decode at 1024 tokens: 3 MiB outputs, past glibc's initial mmap
    # threshold, so a freed one returns to the heap and the next one can reuse it.
    rows, cols, per_row, k = 1024, 32768, 32, 768
    parts = operand_parts(rows, cols, per_row)
    b = torch.rand(cols, k)
    mallinfo2 = _mallinfo2()
    output_bytes = rows * k * 4
    for _ in range(8):
        scorch.matmul(new_operand(parts, rows, cols), b)
    gc.collect()
    arena = mallinfo2().arena
    faults = resource.getrusage(resource.RUSAGE_SELF).ru_minflt
    calls = 24
    for _ in range(calls):
        scorch.matmul(new_operand(parts, rows, cols), b)
    grew = mallinfo2().arena - arena
    faults = resource.getrusage(resource.RUSAGE_SELF).ru_minflt - faults
    assert grew < 2 * output_bytes, (
        f"the heap grew by {grew / 2**20:.1f} MiB over {calls} calls ({faults / calls:.0f} page "
        f"faults a call): outputs are not reusing freed ones"
    )
