"""X @ A for a blocked A keeps its temporaries in buffers of its own across calls.

The blocked product of a dense X and a BSR or BSC matrix A computes (A^T @ X^T)^T, so it packs
X^T first, and, when it reads A in its stored order, also makes the product before its
transpose. Taken from the C heap and freed before the call returned, those temporaries merged
with the result the caller freed next, and under glibc their total could pass the heap's trim
threshold, so glibc returned the memory to the system and the next call faulted it in again
(kept_buffer.h). Each thread now keeps one buffer per temporary, up to 32 MiB, and a call
allocates nothing beyond its result.
"""

import threading

import pytest
import torch
from torch.profiler import ProfilerActivity, profile

from scorch._core import blocked

LARGEST = 32 << 20


def blocked_operand(n, block, density, dtype, seed=0):
    generator = torch.Generator().manual_seed(seed)
    keep = torch.rand(n // block, n // block, generator=generator) < density
    mask = keep.repeat_interleave(block, 0).repeat_interleave(block, 1)
    dense = torch.randn(n, n, generator=generator, dtype=torch.float64) * mask
    bsr = dense.to(dtype).to_sparse_bsr((block, block))
    return dense.to(dtype), bsr


def x_at_a(X, bsr, method=0):
    return blocked.dense_block_product(
        X,
        bsr.crow_indices(),
        bsr.col_indices(),
        bsr.values(),
        tuple(bsr.shape),
        False,
        method,
    )


def allocations_of(call):
    """The sizes of the allocations torch's CPU allocator makes during ``call()``, and its
    result."""
    with profile(activities=[ProfilerActivity.CPU], profile_memory=True) as prof:
        result = call()
    sizes = [e.cpu_memory_usage for e in prof.events() if e.cpu_memory_usage > 0]
    return sizes, result


def operands(m, n, dtype, layout):
    generator = torch.Generator().manual_seed(1)
    if layout == "row-major":
        return torch.randn(m, n, generator=generator, dtype=dtype)
    # Columns two apart: neither X nor X^T is contiguous, so X^T is copied.
    return torch.randn(m, 2 * n, generator=generator, dtype=dtype)[:, ::2]


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("layout", ["row-major", "strided columns"])
@pytest.mark.parametrize("method", [1, 2])
def test_a_call_allocates_only_its_result(dtype, layout, method):
    dense, bsr = blocked_operand(512, 16, 0.05, dtype)
    X = operands(64, 512, dtype, layout)
    for _ in range(2):
        x_at_a(X, bsr, method)
    sizes, Y = allocations_of(lambda: x_at_a(X, bsr, method))
    torch.testing.assert_close(Y, X @ dense)
    assert sizes == [Y.numel() * Y.element_size()], (
        f"X @ A allocated {sizes} bytes; only its {Y.numel() * Y.element_size()}-byte "
        f"result was expected"
    )


def on_a_new_thread(body):
    """Runs ``body()`` on a thread of its own, whose buffers start empty: the buffers are per
    thread, and the tests before this one may have grown the main thread's."""
    errors = []

    def run():
        try:
            body()
        except Exception as error:  # re-raised on the calling thread
            errors.append(error)

    thread = threading.Thread(target=run)
    thread.start()
    thread.join()
    if errors:
        raise errors[0]


def test_the_buffer_is_kept_and_grows_to_the_largest_temporary():
    dense, bsr = blocked_operand(512, 16, 0.05, torch.float64)
    module, _ = blocked._kernels()

    def body():
        assert module.kept_bytes() == 0
        small = torch.randn(64, 512, dtype=torch.float64)
        x_at_a(small, bsr)
        kept = module.kept_bytes()
        assert kept >= 64 * 512 * 8
        x_at_a(small, bsr)
        assert module.kept_bytes() == kept
        large = torch.randn(256, 512, dtype=torch.float64)
        torch.testing.assert_close(x_at_a(large, bsr), large @ dense)
        grown = module.kept_bytes()
        assert grown >= 256 * 512 * 8 and grown > kept
        torch.testing.assert_close(x_at_a(small, bsr), small @ dense)
        assert module.kept_bytes() == grown

    on_a_new_thread(body)


def test_a_temporary_over_32_mib_is_not_kept():
    dense, bsr = blocked_operand(512, 16, 0.05, torch.float64)
    module, _ = blocked._kernels()
    x_at_a(torch.randn(16, 512, dtype=torch.float64), bsr)
    kept = module.kept_bytes()
    rows = LARGEST // (512 * 8) + 1
    X = torch.randn(rows, 512, dtype=torch.float64)
    sizes, Y = allocations_of(lambda: x_at_a(X, bsr))
    torch.testing.assert_close(Y, X @ dense)
    assert module.kept_bytes() == kept
    assert sorted(sizes) == [Y.numel() * 8, X.numel() * 8], sizes


def test_each_thread_keeps_its_own_buffer():
    dense, bsr = blocked_operand(512, 16, 0.05, torch.float32)
    module, _ = blocked._kernels()
    inputs = [torch.randn(32 * (i + 1), 512) for i in range(4)]
    results = [None] * 4
    kept = [0] * 4
    start = threading.Barrier(4)

    def work(i):
        start.wait()
        for _ in range(20):
            results[i] = x_at_a(inputs[i], bsr)
        kept[i] = module.kept_bytes()

    threads = [threading.Thread(target=work, args=(i,)) for i in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    for i in range(4):
        torch.testing.assert_close(results[i], inputs[i] @ dense)
        assert kept[i] >= inputs[i].numel() * 4
