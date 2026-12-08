"""Blocked formats: level maps, storage, PyTorch's BSR and BSC, conversions, operations.

A blocked format stores each digit of a dimension's coordinate (``x // s % b``) at one
level of an ordinary level format; BSR is ``(i, j) -> (i // r : d, j // c : s, i % r :
d, j % c : d)``. These tests check the format value itself, the storage it describes
(padding of ragged shapes included), adoption of PyTorch's block tensors without copies,
conversions between every pair of blocked and unblocked layouts against a dense
reference, and the operations that compute through a blocked tensor's unblocked
counterpart, gradients included.
"""

import contextlib
import gc
import math
import pickle
import weakref

import pytest
import torch

import scorch
from scorch import LevelMap, TensorFormat
from scorch._core import blocked
from scorch._core import ops as scorch_ops_module
from scorch._core.layout import TensorLayout
from scorch._core.stensor import STensor


def _code(error):
    return getattr(error.value, "code", None)


def _sparse(shape, density=0.3, dtype=torch.float64, seed=0):
    generator = torch.Generator().manual_seed(seed)
    mask = torch.rand(shape, generator=generator) < density
    values = torch.randn(shape, generator=generator, dtype=torch.float64)
    return (mask * values).to(dtype)


def _dense(tensor):
    if isinstance(tensor, STensor):
        return tensor.to_torch(layout=torch.strided)
    if isinstance(tensor, torch.Tensor) and tensor.layout != torch.strided:
        return tensor.to_dense()
    return tensor


def _padding_is_zero(tensor):
    storage = tensor._storage
    mask = blocked.padding_mask(
        storage.layout, storage._mode_indices, storage._value.numel()
    )
    return mask is None or bool((storage._value[mask] == 0).all())


# --------------------------------------------------------------------- level maps
class TestLevelMap:
    def test_bsr_digits_and_extents(self):
        level_map = LevelMap.blocked((2, 3))
        assert level_map.digits == ((0, 2, 0), (1, 3, 0), (0, 1, 2), (1, 1, 3))
        assert level_map.level_extents((4, 6)) == (2, 2, 2, 3)
        assert level_map.level_extents((5, 7)) == (3, 3, 2, 3)
        assert level_map.has_padding((5, 7)) and not level_map.has_padding((4, 6))
        assert level_map.block_shape() == (2, 3)
        assert level_map.is_blocked and not level_map.is_identity

    def test_coordinates_round_trip(self):
        level_map = LevelMap(
            2, [(0, 8, 0), (1, 8, 0), (0, 2, 4), (1, 2, 4), (0, 1, 2), (1, 1, 2)]
        )
        points = torch.cartesian_prod(torch.arange(20), torch.arange(17))
        levels = level_map.level_coordinates(points)
        assert torch.equal(level_map.dimension_coordinates(levels), points)

    def test_unit_blocks_are_dropped(self):
        assert not LevelMap.blocked((1, 1)).is_blocked
        assert LevelMap.blocked((1, 4)).digits == ((0, 1, 0), (1, 4, 0), (1, 1, 4))

    @pytest.mark.parametrize(
        "digits, code",
        [
            ([(0, 2, 0), (1, 1, 0)], "level_map_digits_not_a_split"),
            ([(0, 2, 0), (0, 1, 4), (1, 1, 0)], "level_map_digits_not_a_split"),
            ([(0, 1, 0)], "level_map_dimension_missing"),
            ([(0, 1, 0), (2, 1, 0)], "level_map_dimension_out_of_range"),
            ([(0, 1, 0), (0, 1, 0), (1, 1, 0)], "level_map_digit_repeated"),
            ([(0, 0, 0), (1, 1, 0)], "level_map_divisor_invalid"),
            ([(0, 2, 0), (0, 1, 1), (1, 1, 0)], "level_map_extent_one"),
            ([(0, 2, 2), (0, 1, 2), (1, 1, 0)], "level_map_digits_not_a_split"),
        ],
    )
    def test_invalid_maps_are_refused(self, digits, code):
        with pytest.raises(scorch.TensorFormatError) as error:
            LevelMap(2, digits)
        assert _code(error) == code

    def test_permute_dimensions(self):
        level_map = LevelMap.blocked((2, 3)).permute_dimensions([1, 0])
        assert level_map.digits == ((1, 2, 0), (0, 3, 0), (1, 1, 2), (0, 1, 3))

    def test_pickle_and_dict(self):
        level_map = LevelMap.blocked((4, 2), inner_order=[1, 0])
        assert pickle.loads(pickle.dumps(level_map)) == level_map
        assert LevelMap.from_dict(level_map.to_dict()) == level_map


# ------------------------------------------------------------------------ formats
class TestBlockedFormat:
    def test_three_spellings_are_one_format(self):
        text = TensorFormat(
            "(i, j) -> (i // 4 : dense, j // 4 : compressed, i % 4 : dense, j % 4 : dense)"
        )
        mlir = TensorFormat(
            "(i, j) -> (i floordiv 4 : dense, j floordiv 4 : compressed, "
            "i mod 4 : dense, j mod 4 : dense)"
        )
        assert text == mlir == TensorFormat.blocked("ds", (4, 4)) == scorch.bsr((4, 4))
        assert hash(text) == hash(scorch.bsr((4, 4)))
        assert TensorFormat(str(text)) == text

    def test_order_counts(self):
        tensor_format = scorch.bsr((2, 2))
        assert tensor_format.get_order() == 4
        assert tensor_format.dimension_count == 2
        assert tensor_format.is_blocked
        assert not TensorFormat.blocked("dd", (2, 2)).is_dense()

    def test_unit_blocks_and_identity_maps_are_letters(self):
        assert TensorFormat.blocked("ds", (1, 1)) == TensorFormat("ds")
        assert TensorFormat("(i, j) -> (i : d, j : s)") == TensorFormat("ds")
        assert TensorFormat("ds").to_dict() == {
            "levels": [
                {"type": "dense", "bit_width": None},
                {"type": "compressed", "bit_width": None},
            ],
            "fill_value": 0.0,
        }

    def test_maps_tell_formats_apart(self):
        # Kernel and layout caches key on formats: the same letters with another map,
        # or none, must be another key.
        bsr = scorch.bsr((2, 2))
        others = [
            TensorFormat("dsdd"),
            scorch.bsr((2, 2), inner="column"),
            scorch.bsr((4, 2)),
            scorch.bsc((2, 2)),
        ]
        for other in others:
            assert bsr != other
            assert len({bsr, other}) == 2

    def test_serialization(self):
        tensor_format = TensorFormat.blocked("ss", (2, 8), inner="column")
        assert pickle.loads(pickle.dumps(tensor_format)) == tensor_format
        assert TensorFormat.from_dict(tensor_format.to_dict()) == tensor_format

    def test_bsc_and_column_major(self):
        assert str(scorch.bsc((2, 3))) == (
            "(d0, d1) -> (d1 // 3 : d, d0 // 2 : s, d0 % 2 : d, d1 % 3 : d)"
        )
        column = TensorFormat.blocked("ds", (2, 3), inner="column")
        assert column.level_map.digits[2:] == ((1, 1, 3), (0, 1, 2))

    @pytest.mark.parametrize(
        "text, code",
        [
            ("(i, j) -> (i // 2 : d, j : s)", "level_map_digits_not_a_split"),
            ("(i, j) -> (i : d, k : s)", "level_map_dimension_unknown"),
            ("(i, j) -> (i // 1 : d, j : s)", "level_map_divisor_invalid"),
            ("(i, j) -> (i : d, j * 2 : s)", "level_map_syntax_invalid"),
            ("(i, j) -> (i : d, j)", "level_map_syntax_invalid"),
            ("(i, j) -> (i : q, j : s)", "level_format_unknown"),
        ],
    )
    def test_invalid_text(self, text, code):
        with pytest.raises(scorch.TensorFormatError) as error:
            TensorFormat(text)
        assert _code(error) == code


# ------------------------------------------------------------------------ layouts
class TestBlockedLayout:
    def test_level_extents(self):
        layout = TensorLayout.from_logical_shape((5, 7), scorch.bsr((2, 3)))
        assert layout.level_extents == (3, 3, 2, 3)
        assert layout.physical_shape == (5, 7) and layout.permutation == (0, 1)

    def test_permutation_map_is_letters_and_mode_order(self):
        layout = TensorLayout.from_logical_shape((3, 4), "(i, j) -> (j : d, i : s)")
        assert layout.format == TensorFormat("ds") and layout.permutation == (1, 0)

    def test_mode_order_of_blocked_layout_is_refused(self):
        with pytest.raises(scorch.TensorLayoutError) as error:
            TensorLayout.from_logical_shape((4, 4), scorch.bsr((2, 2)), [1, 0])
        assert _code(error) == "blocked_layout_mode_order_not_identity"

    def test_coordinate_level_below_dense_is_refused(self):
        tiles_of_coo = "(i, j) -> (i // 2 : d, j // 2 : d, i % 2 : o, j % 2 : o)"
        with pytest.raises(scorch.TensorLayoutError) as error:
            TensorLayout.from_logical_shape((4, 4), tiles_of_coo)
        assert _code(error) == "blocked_coordinate_level_not_leading"


# ------------------------------------------------------------------------ storage
class TestBlockedStorage:
    def test_padding_must_be_zero(self):
        positions = torch.tensor([0, 0, 0, 1])
        coordinates = torch.tensor([2])
        values = torch.zeros(6)
        values[0] = 9.0
        built = STensor._from_parts(
            "B",
            (5, 7),
            scorch.bsr((2, 3)),
            [[], [positions, coordinates], [], []],
            values,
        )
        assert _dense(built)[4, 6] == 9.0
        values[5] = 1.0  # row 5, column 8: past the shape
        with pytest.raises(scorch.TensorStorageError) as error:
            STensor._from_parts(
                "B",
                (5, 7),
                scorch.bsr((2, 3)),
                [[], [positions, coordinates], [], []],
                values,
            )
        assert _code(error) == "blocked_padding_nonzero"

    def test_coo_of_blocks_run_must_ascend(self):
        coo_of_blocks = TensorFormat.blocked("oo", (2, 2))
        rows, cols = torch.tensor([1, 0]), torch.tensor([0, 1])
        with pytest.raises(scorch.TensorIndexError) as error:
            STensor._from_parts(
                "B", (4, 4), coo_of_blocks, [[rows], [cols], [], []], torch.ones(8)
            )
        assert _code(error) == "coo_coordinates_unordered"


# ------------------------------------------------------------------------ PyTorch
class TestFromTorch:
    def test_bsr_is_adopted_without_copies(self):
        source = _sparse((6, 9)).to_sparse_bsr((2, 3))
        adopted = scorch.from_torch(source)
        assert adopted.format == scorch.bsr((2, 3))
        positions, coordinates = adopted._storage._mode_indices[1]
        assert positions.data_ptr() == source.crow_indices().data_ptr()
        assert coordinates.data_ptr() == source.col_indices().data_ptr()
        assert adopted._storage._value.data_ptr() == source.values().data_ptr()
        assert torch.equal(_dense(adopted), source.to_dense())

    def test_bsc(self):
        source = _sparse((6, 9)).to_sparse_bsc((2, 3))
        adopted = scorch.from_torch(source)
        assert adopted.format == scorch.bsc((2, 3))
        assert torch.equal(_dense(adopted), source.to_dense())

    @pytest.mark.parametrize("layout", ["bsr", "bsc"])
    def test_transposed_views_read_column_major_blocks(self, layout):
        dense = _sparse((6, 8))
        if layout == "bsr":
            view = dense.to_sparse_bsc((2, 4)).t()
        else:
            view = dense.to_sparse_bsr((2, 4)).t()
        adopted = scorch.from_torch(view)
        assert adopted.format.level_map.digits[-1][2] != 0
        assert adopted._storage._value.data_ptr() == view.values().data_ptr()
        assert torch.equal(_dense(adopted), dense.t())

    def test_batched_and_hybrid(self):
        # PyTorch stores the same number of blocks in every batch: one pattern, two sets
        # of values.
        first = _sparse((4, 6), seed=1)
        batch = torch.stack([first, 2 * first])
        source = batch.to_sparse_bsr((2, 3))
        adopted = scorch.from_torch(source)
        assert adopted.shape == (2, 4, 6)
        assert torch.equal(_dense(adopted), batch)
        hybrid = torch.zeros(4, 6, 3, dtype=torch.float64)
        hybrid[0, 0] = torch.tensor([1.0, 2.0, 3.0])
        hybrid[3, 5] = torch.tensor([4.0, 5.0, 6.0])
        adopted = scorch.from_torch(hybrid.to_sparse_bsr((2, 3), dense_dim=1))
        assert torch.equal(_dense(adopted), hybrid)

    def test_mode_order_is_refused(self):
        with pytest.raises(scorch.TensorStorageError) as error:
            scorch.from_torch(_sparse((4, 4)).to_sparse_bsr((2, 2)), mode_order=[1, 0])
        assert _code(error) == "blocked_mode_order_unsupported"

    @pytest.mark.parametrize("make", ["bsr", "bsc", "bsr_t", "batched", "hybrid"])
    def test_export_round_trip(self, make):
        dense = _sparse((4, 6))
        dense[0, 0] = 1.0
        source = {
            "bsr": lambda: dense.to_sparse_bsr((2, 3)),
            "bsc": lambda: dense.to_sparse_bsc((2, 3)),
            "bsr_t": lambda: dense.to_sparse_bsc((2, 3)).t(),
            "batched": lambda: torch.stack([dense, 2 * dense]).to_sparse_bsr((2, 3)),
            "hybrid": lambda: dense.unsqueeze(-1).to_sparse_bsr((2, 3), dense_dim=1),
        }[make]()
        adopted = scorch.from_torch(source)
        storage = adopted._storage
        exported = blocked.to_torch_block(
            storage.layout, storage._mode_indices, storage._value
        )
        assert exported.layout == source.layout
        assert torch.equal(exported.to_dense(), source.to_dense())

    def test_unrepresentable_export_is_refused(self):
        dcsr_blocks = scorch.from_torch(_sparse((4, 4))).to_sparse(
            TensorFormat.blocked("ss", (2, 2))
        )
        storage = dcsr_blocks._storage
        with pytest.raises(scorch.TensorLayoutError) as error:
            blocked.to_torch_block(
                storage.layout, storage._mode_indices, storage._value
            )
        assert _code(error) == "torch_block_layout_unrepresentable"


# -------------------------------------------------------------------- conversions
BLOCKED_FORMATS = {
    "bsr 2x3": scorch.bsr((2, 3)),
    "bsr 2x3 column-major": scorch.bsr((2, 3), inner="column"),
    "bsc 3x2": scorch.bsc((3, 2)),
    "doubly compressed 2x2": TensorFormat.blocked("ss", (2, 2)),
    "coo of blocks 2x4": TensorFormat.blocked("oo", (2, 4)),
    "row strips 4x1": TensorFormat.blocked("ds", (4, 1)),
    "column strips 1x4": TensorFormat("(i, j) -> (i : d, j // 4 : s, j % 4 : d)"),
    "tiles of csr 4x4": TensorFormat(
        "(i, j) -> (i // 4 : d, j // 4 : d, i % 4 : d, j % 4 : s)"
    ),
    "nested 8x8 of 2x2": TensorFormat(
        "(i, j) -> (i // 8 : d, j // 8 : s, i // 2 % 4 : d, j // 2 % 4 : s, "
        "i % 2 : d, j % 2 : d)"
    ),
}
SHAPES = [(12, 16), (13, 17), (1, 5), (0, 4)]


class TestConversions:
    @pytest.mark.parametrize("shape", SHAPES, ids=lambda s: "x".join(map(str, s)))
    @pytest.mark.parametrize("name", list(BLOCKED_FORMATS))
    def test_dense_to_blocked_and_back(self, name, shape):
        dense = _sparse(shape)
        converted = scorch.from_torch(dense).to_sparse(BLOCKED_FORMATS[name])
        assert converted.format == BLOCKED_FORMATS[name]
        assert torch.equal(_dense(converted), dense)
        assert _padding_is_zero(converted)
        assert torch.equal(_dense(converted.to_dense()), dense)

    @pytest.mark.parametrize("target", ["ds", "ss", "oo", "dd"])
    @pytest.mark.parametrize("name", list(BLOCKED_FORMATS))
    def test_blocked_to_unblocked(self, name, target):
        dense = _sparse((13, 17))
        tensor = scorch.from_torch(dense).to_sparse(BLOCKED_FORMATS[name])
        if target == "dd":
            tensor = tensor.to_dense("dd")
        else:
            tensor.to_sparse(target)
            assert bool((tensor.values != 0).all())  # to_sparse drops zeros
        assert tensor.format == TensorFormat(target)
        assert torch.equal(_dense(tensor), dense)

    @pytest.mark.parametrize("source", list(BLOCKED_FORMATS))
    @pytest.mark.parametrize("target", list(BLOCKED_FORMATS))
    def test_blocked_to_blocked(self, source, target):
        dense = _sparse((13, 17), seed=3)
        tensor = scorch.from_torch(dense).to_sparse(BLOCKED_FORMATS[source])
        tensor.to_sparse(BLOCKED_FORMATS[target])
        assert tensor.format == BLOCKED_FORMATS[target]
        assert torch.equal(_dense(tensor), dense)

    def test_order_three(self):
        dense = _sparse((9, 8, 10), density=0.05)
        blocked_csf = TensorFormat.blocked("sss", (4, 4, 4))
        tensor = scorch.from_torch(dense).to_sparse(blocked_csf)
        assert tensor.format == blocked_csf
        assert torch.equal(_dense(tensor), dense)

    def test_torch_method_names(self):
        dense = _sparse((6, 9))
        tensor = scorch.from_torch(dense)
        bsr = tensor.to_sparse_bsr((2, 3))
        bsc = tensor.to_sparse_bsc((2, 3))
        assert bsr.format == scorch.bsr((2, 3)) and bsc.format == scorch.bsc((2, 3))
        assert torch.equal(_dense(bsr), dense) and torch.equal(_dense(bsc), dense)
        assert tensor.format == TensorFormat("dd")  # out of place, as in PyTorch
        reference = dense.to_sparse_bsr((2, 3))
        assert torch.equal(
            bsr._storage._mode_indices[1][1].long(), reference.col_indices()
        )

    @pytest.mark.parametrize(
        "dtype", [torch.float32, torch.float64, torch.complex64, torch.float16]
    )
    def test_value_dtypes(self, dtype):
        dense = _sparse((6, 9), dtype=dtype)
        tensor = scorch.from_torch(dense).to_sparse_bsr((2, 3))
        assert tensor.dtype == dtype
        assert torch.equal(_dense(tensor), dense)

    def test_change_mode_order_reorders_blocks(self):
        dense = _sparse((6, 9))
        tensor = scorch.from_torch(dense).to_sparse_bsr((2, 3))
        tensor.change_mode_order([1, 0])
        assert tensor.format == scorch.bsc((2, 3))
        assert torch.equal(_dense(tensor), dense)


# --------------------------------------------------------------------- operations
class TestOperations:
    def setup_method(self):
        self.a = _sparse((6, 9), seed=4)
        self.b = _sparse((9, 4), seed=5)
        self.c = _sparse((6, 9), seed=6)
        self.bsr_a = scorch.from_torch(self.a).to_sparse_bsr((2, 3))

    def test_matmul(self):
        dense = torch.randn(9, 5, dtype=torch.float64)
        vector = torch.randn(9, dtype=torch.float64)
        torch.testing.assert_close(
            _dense(scorch.matmul(self.bsr_a, scorch.from_torch(dense))), self.a @ dense
        )
        torch.testing.assert_close(
            _dense(scorch.matmul(self.bsr_a, scorch.from_torch(vector))),
            self.a @ vector,
        )
        torch.testing.assert_close(
            _dense(scorch.matmul(torch.ones(3, 6, dtype=torch.float64), self.bsr_a)),
            torch.ones(3, 6, dtype=torch.float64) @ self.a,
        )

    def test_products_inherit_blocks(self):
        bsr_b = scorch.from_torch(self.b).to_sparse_bsr((3, 2))
        product = scorch.matmul(self.bsr_a, bsr_b)
        assert product.format == scorch.bsr((2, 2))
        torch.testing.assert_close(_dense(product), self.a @ self.b)
        csr_b = scorch.from_torch(self.b.to_sparse_csr())
        strips = scorch.matmul(self.bsr_a, csr_b)
        assert strips.format == TensorFormat.blocked("ds", (2, 1))
        torch.testing.assert_close(_dense(strips), self.a @ self.b)

    def test_format_keyword(self):
        csr_a = scorch.from_torch(self.a.to_sparse_csr())
        csr_b = scorch.from_torch(self.b.to_sparse_csr())
        product = scorch.matmul(csr_a, csr_b, format=scorch.bsr((2, 2)))
        assert product.format == scorch.bsr((2, 2))
        torch.testing.assert_close(_dense(product), self.a @ self.b)
        einsum = scorch.einsum("ij,jk->ik", csr_a, csr_b, format=scorch.bsc((3, 2)))
        assert einsum.format == scorch.bsc((3, 2))
        torch.testing.assert_close(_dense(einsum), self.a @ self.b)

    @pytest.mark.parametrize("form", ["arguments", "list", "sublists"])
    def test_einsum_takes_blocked_operands_in_every_form(self, form):
        bsr_a = scorch.from_torch(self.a).to_sparse_bsr((2, 2))
        dense_b = self.b
        if form == "arguments":
            result = scorch.einsum("ij,jk->ik", bsr_a, dense_b)
        elif form == "list":
            result = scorch.einsum("ij,jk->ik", [bsr_a, dense_b])
        else:
            result = scorch.einsum(bsr_a, [0, 1], dense_b, [1, 2], [0, 2])
        torch.testing.assert_close(_dense(result), self.a @ self.b)

    def test_einsum_result_inherits_blocks_in_every_form(self):
        bsr_a = scorch.from_torch(self.a).to_sparse_bsr((2, 2))
        sparse_b = scorch.from_torch(self.b.to_sparse_csr())
        results = [
            scorch.einsum("ij,jk->ik", bsr_a, sparse_b),
            scorch.einsum("ij,jk->ik", [bsr_a, sparse_b]),
            scorch.einsum(bsr_a, [0, 1], sparse_b, [1, 2], [0, 2]),
        ]
        for result in results:
            torch.testing.assert_close(_dense(result), self.a @ self.b)
        # The rows come from the blocked operand's rows (Section 4.3's contraction rule).
        assert results[0].format.is_blocked
        assert results[0].format == results[1].format == results[2].format

    def test_a_traced_product_keeps_its_blocked_format(self):
        # torch.fx records the call with its keywords as they are; the blocks are made
        # when the graph runs.
        import torch.fx

        text = str(scorch.bsr((2, 2)))

        def product(x, y):
            return scorch.matmul(x, y, format=text)

        graph = torch.fx.symbolic_trace(product)
        calls = [n for n in graph.graph.nodes if n.op == "call_function"]
        assert len(calls) == 1 and calls[0].kwargs == {"format": text}
        csr_a = scorch.from_torch(self.a.to_sparse_csr())
        csr_b = scorch.from_torch(self.b.to_sparse_csr())
        result = graph(csr_a, csr_b)
        assert result.format == scorch.bsr((2, 2))
        torch.testing.assert_close(_dense(result), self.a @ self.b)

    def test_a_map_that_orders_the_dimensions(self):
        csc = "(i, j) -> (j : dense, i : compressed)"
        csr_a = scorch.from_torch(self.a.to_sparse_csr())
        csr_b = scorch.from_torch(self.b.to_sparse_csr())
        product = scorch.matmul(csr_a, csr_b, format=csc)
        assert product.format == TensorFormat("ds")
        assert list(product.mode_order) == [1, 0]
        torch.testing.assert_close(_dense(product), self.a @ self.b)
        tensor = scorch.from_torch(self.a)
        tensor.to_sparse(csc)
        assert list(tensor.mode_order) == [1, 0]
        assert torch.equal(_dense(tensor), self.a)
        with pytest.raises(scorch.TensorLayoutError) as error:
            scorch.matmul(csr_a, csr_b, format=csc, output_mode_order=[1, 0])
        assert _code(error) == "level_map_with_mode_order"

    def test_sums_and_elementwise_products(self):
        same = scorch.from_torch(self.c).to_sparse_bsr((2, 3))
        total = self.bsr_a + same
        assert total.format == scorch.bsr((2, 3))
        torch.testing.assert_close(_dense(total), self.a + self.c)
        mixed = self.bsr_a - scorch.from_torch(self.c.to_sparse_csr())
        assert mixed.format == TensorFormat("ds")
        torch.testing.assert_close(_dense(mixed), self.a - self.c)
        product = self.bsr_a * scorch.from_torch(self.c.to_sparse_csr())
        torch.testing.assert_close(_dense(product), self.a * self.c)

    def test_maps_of_values_keep_blocks_and_zero_padding(self):
        ragged = scorch.from_torch(_sparse((5, 7))).to_sparse_bsr((2, 3))
        for result in (
            ragged * 2.5,
            ragged / 4,
            -ragged,
            ragged.abs(),
            ragged.double(),
        ):
            assert result.format == ragged.format
            assert _padding_is_zero(result)
        assert _padding_is_zero(ragged * float("inf"))

    def test_in_place(self):
        tensor = scorch.from_torch(self.a).to_sparse_bsr((2, 3))
        tensor.mul_(2.0)
        tensor.add_(scorch.from_torch(self.a).to_sparse_bsr((2, 3)))
        assert tensor.format == scorch.bsr((2, 3))
        torch.testing.assert_close(_dense(tensor), 3 * self.a)

    def test_shape_changes(self):
        unsqueezed = self.bsr_a.unsqueeze(1)
        assert unsqueezed.format.is_blocked
        assert (
            unsqueezed._storage._value.data_ptr()
            == self.bsr_a._storage._value.data_ptr()
        )
        torch.testing.assert_close(_dense(unsqueezed), self.a.unsqueeze(1))
        torch.testing.assert_close(_dense(unsqueezed.squeeze(1)), self.a)
        torch.testing.assert_close(
            _dense(self.bsr_a.broadcast_to((3, 6, 9))), self.a.broadcast_to((3, 6, 9))
        )
        row = scorch.from_torch(self.a[:1]).to_sparse_bsr((2, 3))
        torch.testing.assert_close(_dense(row.squeeze(0)), self.a[0])


# ---------------------------------------------------------------------- gradients
class TestGradients:
    def test_matmul_gradient_reaches_torch_bsr_values(self):
        dense = _sparse((6, 9), seed=7)
        right = torch.randn(9, 5, dtype=torch.float64)
        source = dense.to_sparse_bsr((2, 3))
        values = source.values().clone().requires_grad_(True)
        operand = torch.sparse_bsr_tensor(
            source.crow_indices(), source.col_indices(), values, dense.shape
        )
        _dense(
            scorch.matmul(scorch.from_torch(operand), scorch.from_torch(right))
        ).sum().backward()
        expected = source.values().clone().requires_grad_(True)
        reference = torch.sparse_bsr_tensor(
            source.crow_indices(), source.col_indices(), expected, dense.shape
        )
        (reference.to_dense() @ right).sum().backward()
        torch.testing.assert_close(values.grad, expected.grad)

    def test_conversion_gradient(self):
        dense = _sparse((5, 7), seed=8)
        source = dense.to_sparse_csr()
        values = source.values().clone().requires_grad_(True)
        operand = scorch.from_torch(
            torch.sparse_csr_tensor(
                source.crow_indices(), source.col_indices(), values, dense.shape
            )
        )
        blocked_tensor = operand.to_sparse_bsr((2, 3))
        (_dense(blocked_tensor) * 3).sum().backward()
        torch.testing.assert_close(values.grad, torch.full_like(values, 3.0))


# ------------------------------------------------------------------ transposition
class TestPermute:
    @pytest.mark.parametrize(
        "make",
        ["dense", "csr", "csc", "coo", "bsr", "bsc", "coo of blocks", "nested"],
    )
    def test_t_shares_arrays(self, make):
        dense = _sparse((12, 16), seed=9)
        tensor = {
            "dense": lambda: scorch.from_torch(dense),
            "csr": lambda: scorch.from_torch(dense.to_sparse_csr()),
            "csc": lambda: scorch.from_torch(dense.to_sparse_csc()),
            "coo": lambda: scorch.from_torch(dense.to_sparse()),
            "bsr": lambda: scorch.from_torch(dense.to_sparse_bsr((2, 4))),
            "bsc": lambda: scorch.from_torch(dense.to_sparse_bsc((4, 2))),
            "coo of blocks": lambda: scorch.from_torch(dense).to_sparse(
                BLOCKED_FORMATS["coo of blocks 2x4"]
            ),
            "nested": lambda: scorch.from_torch(dense).to_sparse(
                BLOCKED_FORMATS["nested 8x8 of 2x2"]
            ),
        }[make]()
        transposed = tensor.t()
        assert tuple(transposed.logical_shape) == (16, 12)
        assert (
            transposed._storage._value.data_ptr() == tensor._storage._value.data_ptr()
        )
        assert torch.equal(_dense(transposed), dense.t())
        assert torch.equal(_dense(transposed.t()), dense)
        torch.testing.assert_close(
            _dense(
                scorch.matmul(transposed, scorch.from_torch(torch.ones(12, 3).double()))
            ),
            dense.t() @ torch.ones(12, 3).double(),
        )

    def test_transpose_of_bsr_is_bsc_with_column_major_blocks(self):
        tensor = scorch.from_torch(_sparse((6, 9)).to_sparse_bsr((2, 3)))
        assert tensor.t().format == scorch.bsc((3, 2), inner="column")

    def test_permute_order_three(self):
        dense = _sparse((3, 4, 5), seed=10)
        for tensor in (
            scorch.from_torch(dense.to_sparse()),
            scorch.from_torch(dense).to_sparse(TensorFormat.blocked("dss", (1, 2, 2))),
        ):
            assert torch.equal(_dense(tensor.permute(2, 0, 1)), dense.permute(2, 0, 1))
            assert torch.equal(_dense(tensor.transpose(0, 2)), dense.transpose(0, 2))

    def test_refusals(self):
        tensor = scorch.from_torch(_sparse((3, 4, 5)).to_sparse())
        with pytest.raises(scorch.TensorLayoutError) as error:
            tensor.permute(0, 0, 1)
        assert _code(error) == "mode_order_not_permutation"
        with pytest.raises(scorch.TensorLayoutError) as error:
            tensor.t()
        assert _code(error) == "transpose_rank_invalid"

    def test_gradient(self):
        dense = _sparse((6, 9), seed=11)
        source = dense.to_sparse_bsr((2, 3))
        values = source.values().clone().requires_grad_(True)
        tensor = scorch.from_torch(
            torch.sparse_bsr_tensor(
                source.crow_indices(), source.col_indices(), values, dense.shape
            )
        )
        weight = torch.randn(9, 6, dtype=torch.float64)
        (_dense(tensor.t()) * weight).sum().backward()
        expected = weight.t().reshape(3, 2, 3, 3).permute(0, 2, 1, 3)
        rows, cols = source.crow_indices(), source.col_indices()
        block_rows = torch.repeat_interleave(torch.arange(3), rows[1:] - rows[:-1])
        torch.testing.assert_close(values.grad, expected[block_rows, cols])


# --------------------------------------------------------- random maps (properties)
def _random_format(rng, rank):
    """A random level map of ``rank`` dimensions: up to two block sizes per dimension
    from {2, 3, 4, 8}, the digits in any order, each level dense or compressed, and
    sometimes a leading run of coordinate levels."""
    digits = []
    for dimension in range(rank):
        sizes = [rng.choice([2, 3, 4, 8]) for _ in range(rng.choice([0, 1, 1, 2]))]
        stride, inner = 1, []
        for size in reversed(sizes):
            inner.append((dimension, stride, size))
            stride *= size
        digits.append((dimension, stride, 0))
        digits.extend(inner)
    rng.shuffle(digits)
    kinds = [rng.choice("ds") for _ in digits]
    level_map = LevelMap(rank, digits)
    if not level_map.is_blocked and set(kinds) == {"d"}:
        kinds[-1] = "s"  # to_sparse refuses an unblocked target with no sparse level
    if rng.random() < 0.25:
        if level_map.is_blocked:
            run = rng.randint(1, len(digits))
            kinds[:run] = ["o"] * run
        else:
            kinds = ["o"] * len(digits)
    return TensorFormat(list(kinds), level_map)


def _layout_of(tensor):
    return tensor._storage.layout


@pytest.mark.parametrize("seed", range(80))
def test_random_maps_store_and_convert(seed):
    import random

    rng = random.Random(seed)
    rank = rng.choice([1, 2, 2, 3])
    shape = tuple(
        rng.choice([0, 1, 5, 7, 8, 10]) if rng.random() < 0.15 else rng.randint(1, 10)
        for _ in range(rank)
    )
    dense = _sparse(shape, density=rng.choice([0.05, 0.3, 0.9]), seed=seed)
    first = _random_format(rng, rank)
    second = _random_format(rng, rank)

    tensor = scorch.from_torch(dense).to_sparse(first)
    assert _layout_of(tensor) == TensorLayout.from_logical_shape(
        shape, first, None, _layout_of(tensor).index_dtype
    )
    assert torch.equal(_dense(tensor), dense)
    assert _padding_is_zero(tensor)

    tensor.to_sparse(second)
    assert torch.equal(_dense(tensor), dense)
    assert _padding_is_zero(tensor)

    loaded = pickle.loads(pickle.dumps(tensor))
    assert loaded.format == tensor.format
    assert torch.equal(_dense(loaded), dense)

    if rank == 2:
        torch.testing.assert_close(
            _dense(
                scorch.matmul(
                    tensor, scorch.from_torch(torch.ones(shape[1], 3).double())
                )
            ),
            dense @ torch.ones(shape[1], 3).double(),
        )


def _shares_values(result, tensor):
    values = result.values() if result.layout is not torch.strided else result
    return (
        values.untyped_storage().data_ptr()
        == tensor._storage._value.untyped_storage().data_ptr()
    )


def _stored_inside(tensor):
    """How many stored positions of ``tensor`` lie inside its shape."""
    storage = tensor._storage
    count = storage._value.numel()
    mask = blocked.padding_mask(storage.layout, storage._mode_indices, count)
    return count if mask is None else count - int(mask.sum())


# PyTorch's block layout of each format in BLOCKED_FORMATS, with its block size; every
# other format comes back from to_torch() dense.
TORCH_HOLDS = {
    "bsr 2x3": (torch.sparse_bsr, (2, 3)),
    "bsr 2x3 column-major": (torch.sparse_bsr, (2, 3)),
    "bsc 3x2": (torch.sparse_bsc, (3, 2)),
    "row strips 4x1": (torch.sparse_bsr, (4, 1)),
    "column strips 1x4": (torch.sparse_bsr, (1, 4)),
}


class TestToTorch:
    """to_torch() returns PyTorch's BSR or BSC for a blocked format PyTorch can hold and
    a dense tensor for every other blocked format."""

    @pytest.mark.parametrize("make", ["bsr", "bsc", "bsr_t", "batched", "hybrid"])
    def test_block_layouts_come_back_as_torchs(self, make):
        dense = _sparse((4, 6))
        dense[0, 0] = 1.0
        source = {
            "bsr": lambda: dense.to_sparse_bsr((2, 3)),
            "bsc": lambda: dense.to_sparse_bsc((2, 3)),
            "bsr_t": lambda: dense.to_sparse_bsc((2, 3)).t(),
            "batched": lambda: torch.stack([dense, 2 * dense]).to_sparse_bsr((2, 3)),
            "hybrid": lambda: dense.unsqueeze(-1).to_sparse_bsr((2, 3), dense_dim=1),
        }[make]()
        adopted = scorch.from_torch(source)
        result = adopted.to_torch()
        assert result.layout is source.layout
        assert torch.equal(result.to_dense(), source.to_dense())
        assert _shares_values(result, adopted)
        assert adopted.format.level_map is not None  # unchanged

    @pytest.mark.parametrize(
        "shape", SHAPES + [(12, 18)], ids=lambda s: "x".join(map(str, s))
    )
    @pytest.mark.parametrize("name", list(BLOCKED_FORMATS))
    def test_each_blocked_format(self, name, shape):
        dense = _sparse(shape)
        tensor = scorch.from_torch(dense).to_sparse(BLOCKED_FORMATS[name])
        held, (rows, cols) = TORCH_HOLDS.get(name, (None, (1, 1)))
        divides = shape[0] % rows == 0 and shape[1] % cols == 0
        expected = held if held is not None and divides else torch.strided
        result = tensor.to_torch()
        assert result.layout is expected
        as_dense = result if expected is torch.strided else result.to_dense()
        assert torch.equal(as_dense, dense)
        if expected is not torch.strided:
            assert _shares_values(result, tensor)
        assert tensor.format == BLOCKED_FORMATS[name]  # unchanged

    def test_batches_with_different_block_counts_come_back_dense(self):
        dense = torch.zeros(2, 4, 6, dtype=torch.float64)
        dense[0, 0, 0] = 1.0
        dense[1, 0, 0], dense[1, 2, 3], dense[1, 3, 5] = 2.0, 3.0, 4.0
        tensor = scorch.from_torch(dense).to_sparse(scorch.bsr((2, 3), batch_dim=1))
        result = tensor.to_torch()
        assert result.layout is torch.strided
        assert torch.equal(result, dense)

    @pytest.mark.parametrize(
        "layout", [torch.sparse_coo, torch.sparse_csr, torch.sparse_csc]
    )
    @pytest.mark.parametrize("name", list(BLOCKED_FORMATS))
    def test_sparse_layouts_hold_the_entries_inside_the_shape(self, name, layout):
        dense = _sparse((13, 17))
        tensor = scorch.from_torch(dense).to_sparse(BLOCKED_FORMATS[name])
        result = tensor.to_torch(layout=layout)
        assert result.layout is layout
        assert torch.equal(result.to_dense(), dense)
        assert result._nnz() == _stored_inside(tensor)

    @pytest.mark.parametrize("layout", [None, torch.strided, torch.sparse_coo])
    def test_values_gradient(self, layout):
        dense = _sparse((4, 6))
        dense[0, 0] = 1.0
        source = dense.to_sparse_bsr((2, 3))
        weights = torch.rand(4, 6, dtype=torch.float64)

        def leaf():
            values = source.values().clone().requires_grad_()
            tracked = torch.sparse_bsr_tensor(
                source.crow_indices(), source.col_indices(), values, source.shape
            )
            return values, tracked

        values, tracked = leaf()
        result = scorch.from_torch(tracked).to_torch(layout=layout)
        full = result if result.layout is torch.strided else result.to_dense()
        (full * weights).sum().backward()
        reference_values, reference = leaf()
        (reference.to_dense() * weights).sum().backward()
        assert torch.equal(values.grad, reference_values.grad)

    @pytest.mark.parametrize(
        ("build", "layout"),
        [
            (lambda d: scorch.from_torch(d).to_sparse("ds"), torch.sparse_bsr),
            (
                lambda d: scorch.from_torch(d).to_sparse(
                    TensorFormat.blocked("ss", (2, 2))
                ),
                torch.sparse_bsr,
            ),
            (lambda d: scorch.from_torch(d.to_sparse_bsc((2, 2))), torch.sparse_bsr),
            (lambda d: scorch.from_torch(d.to_sparse_bsr((2, 2))), torch.sparse_bsc),
        ],
        ids=["csr", "dcsr of blocks", "bsc as bsr", "bsr as bsc"],
    )
    def test_a_block_layout_other_than_the_formats_is_refused(self, build, layout):
        tensor = build(_sparse((4, 4)))
        with pytest.raises(scorch.TensorLayoutError) as error:
            tensor.to_torch(layout=layout)
        assert _code(error) == "torch_layout_unsupported"


@pytest.mark.parametrize(
    "tensor_format",
    [scorch.bsr((2, 2)), scorch.bsc((2, 3)), TensorFormat.blocked("ss", (2, 2))],
    ids=str,
)
def test_a_traced_call_rebuilds_a_blocked_format_object(tensor_format):
    import torch.fx

    from scorch._core.trace import _folded

    def product(x, y):
        return scorch.matmul(x, y, format=tensor_format)

    graph = torch.fx.symbolic_trace(product)
    (call,) = [
        node
        for node in graph.graph.nodes
        if node.op == "call_function" and node.target is scorch.matmul
    ]
    assert _folded(call.kwargs["format"]) == tensor_format
    a, b = _sparse((4, 6), seed=1), _sparse((6, 6), seed=2)
    for module in (graph, pickle.loads(pickle.dumps(graph))):
        result = module(scorch.from_torch(a.to_sparse_csr()), scorch.from_torch(b))
        assert result.format == tensor_format
        assert torch.allclose(_dense(result), a @ b)


# scorch_blocked's kernel (bsr.h) for a BSR or BSC matrix times a dense vector or matrix.
KERNEL_BLOCKS = [
    (1, 1),
    (2, 2),
    (3, 2),
    (4, 4),
    (5, 7),
    (8, 8),
    (16, 16),
    (32, 32),
    (1, 8),
]
KERNEL_FORMS = ["torch bsr", "torch bsc", "bsr", "bsc", "bsr column-major"]


def _block_matrix(block, block_rows, block_cols, dtype, seed, density=0.4):
    generator = torch.Generator().manual_seed(seed)
    br, bc = block
    keep = torch.rand(block_rows, block_cols, generator=generator) < density
    if block_rows > 2:
        keep[1] = False  # a block row with no block
    mask = keep.repeat_interleave(br, 0).repeat_interleave(bc, 1)
    values = torch.randn(block_rows * br, block_cols * bc, generator=generator)
    return (values.to(torch.float64) * mask).to(dtype)


def _block_operand(form, dense, block, index_dtype=torch.int64):
    if form == "torch bsr":
        source = dense.to_sparse_bsr(block)
        return torch.sparse_bsr_tensor(
            source.crow_indices().to(index_dtype),
            source.col_indices().to(index_dtype),
            source.values(),
            source.shape,
        )
    if form == "torch bsc":
        source = dense.to_sparse_bsc(block)
        return torch.sparse_bsc_tensor(
            source.ccol_indices().to(index_dtype),
            source.row_indices().to(index_dtype),
            source.values(),
            source.shape,
        )
    tensor_format = {
        "bsr": scorch.bsr(block),
        "bsc": scorch.bsc(block),
        "bsr column-major": scorch.bsr(block, inner="column"),
    }[form]
    return scorch.from_torch(dense).to_sparse(tensor_format)


@contextlib.contextmanager
def _python_operators():
    """STensor's operators as the Python methods alone: the C methods (ops.py,
    csrc/blocked_operators.h) hand every call to them meanwhile."""
    enabled = scorch_ops_module._BLOCKED_OPERATORS_ENABLED
    previous = enabled[0]
    enabled[0] = False
    try:
        yield
    finally:
        enabled[0] = previous


@pytest.fixture
def kernel_calls(monkeypatch):
    """Every call of scorch_blocked's kernels during the test, in order: its two
    products (blocked.block_product, A @ dense, and blocked.dense_block_product,
    dense @ A), its sum (blocked.block_sum), its sampled products
    (blocked.block_sddmm), its dense export (blocked.block_to_dense), its
    elementwise products (blocked.block_elementwise_product, blocked.block_sample) and
    its value maps (blocked.scaled_values)."""
    calls = []
    for name in (
        "block_product",
        "dense_block_product",
        "block_sum",
        "block_sddmm",
        "block_to_dense",
        "block_elementwise_product",
        "block_sample",
        "scaled_values",
    ):
        product = getattr(blocked, name)

        def counted(*args, _product=product, _name=name, **kwargs):
            calls.append(_name)
            return _product(*args, **kwargs)

        monkeypatch.setattr(blocked, name, counted)
    # The kernel calls scorch.matmul's C entry point (planned_matmul.h) and STensor's
    # operators in C (blocked_operators.h) make themselves, under the name of the function
    # that would otherwise have made them.
    from scorch._core import _native

    record = getattr(_native.load(), "set_planned_matmul_blocked_record", None)
    if record is not None:
        record(calls)
    yield calls
    if record is not None:
        record(None)


class TestBlockKernel:
    @pytest.mark.parametrize("width", [None, 1, 7, 33])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=str)
    @pytest.mark.parametrize("form", KERNEL_FORMS)
    @pytest.mark.parametrize("block", KERNEL_BLOCKS, ids=str)
    def test_product_matches_the_reference(
        self, block, form, dtype, width, kernel_calls
    ):
        dense = _block_matrix(block, 6, 5, dtype, seed=sum(block))
        operand = _block_operand(form, dense, block)
        cols = dense.shape[1]
        generator = torch.Generator().manual_seed(3)
        shape = (cols,) if width is None else (cols, width)
        rhs = torch.randn(shape, generator=generator, dtype=torch.float64).to(dtype)
        result = scorch.matmul(operand, rhs)
        # 1 x 1 blocks are no blocks: scorch.bsr((1, 1)) is CSR, which the CSR kernels
        # compute; torch's BSR with 1 x 1 blocks is still a block layout.
        plain = block == (1, 1) and not form.startswith("torch")
        assert len(kernel_calls) == (0 if plain else 1)
        assert isinstance(result, torch.Tensor) and result.layout is torch.strided
        assert result.dtype is dtype and result.shape == (dense.shape[0], *shape[1:])
        tolerance = 1e-4 if dtype is torch.float32 else 1e-12
        reference = dense.to(torch.float64) @ rhs.to(torch.float64)
        assert torch.allclose(
            result.to(torch.float64), reference, rtol=tolerance, atol=tolerance
        )

    @pytest.mark.parametrize("rows", [None, 1, 7, 33])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=str)
    @pytest.mark.parametrize("form", KERNEL_FORMS)
    @pytest.mark.parametrize("block", KERNEL_BLOCKS, ids=str)
    def test_dense_times_block_matches_the_reference(
        self, block, form, dtype, rows, kernel_calls
    ):
        dense = _block_matrix(block, 6, 5, dtype, seed=sum(block) + 1)
        operand = _block_operand(form, dense, block)
        inner = dense.shape[0]
        generator = torch.Generator().manual_seed(4)
        shape = (inner,) if rows is None else (rows, inner)
        lhs = torch.randn(shape, generator=generator, dtype=torch.float64).to(dtype)
        result = scorch.matmul(lhs, operand)
        plain = block == (1, 1) and not form.startswith("torch")
        assert kernel_calls == ([] if plain else ["dense_block_product"])
        assert isinstance(result, torch.Tensor) and result.layout is torch.strided
        assert result.dtype is dtype and result.shape == (*shape[:-1], dense.shape[1])
        tolerance = 1e-4 if dtype is torch.float32 else 1e-12
        reference = lhs.to(torch.float64) @ dense.to(torch.float64)
        assert torch.allclose(
            result.to(torch.float64), reference, rtol=tolerance, atol=tolerance
        )

    def test_the_transpose_of_a_block_matrix(self, kernel_calls):
        # x @ W.t(), the product F.linear makes: W.t() of a BSR matrix is a BSC one.
        weight = _block_matrix((4, 2), 6, 9, torch.float64, seed=11)
        x = torch.randn(5, 18, dtype=torch.float64)
        result = scorch.matmul(x, weight.to_sparse_bsr((4, 2)).t())
        assert torch.allclose(result, x @ weight.t())
        assert kernel_calls == ["dense_block_product"]

    def test_the_kept_arrays_follow_the_values(self, kernel_calls):
        # ops._kernel_block_arrays keeps its reading on the storage; the blocks it gives
        # the kernel are made from the values tensor on every call.
        dense = _block_matrix((2, 3), 4, 4, torch.float64, seed=41)
        operand = _block_operand("bsr", dense, (2, 3))
        x = torch.randn(12, dtype=torch.float64)
        first = scorch.matmul(operand, x)
        operand._storage._value.mul_(2.0)
        assert torch.allclose(scorch.matmul(operand, x), 2 * first)
        assert torch.allclose(scorch.matmul(operand * 3.0, x), 6 * first)
        assert kernel_calls == [
            "block_product",
            "block_product",
            "scaled_values",
            "block_product",
        ]

    @pytest.mark.parametrize("form", ["torch bsr", "torch bsc"])
    def test_int32_indices(self, form, kernel_calls):
        dense = _block_matrix((2, 3), 5, 4, torch.float64, seed=4)
        operand = _block_operand(form, dense, (2, 3), index_dtype=torch.int32)
        rhs = torch.randn(12, 6, dtype=torch.float64)
        assert torch.allclose(scorch.matmul(operand, rhs), dense @ rhs)
        assert len(kernel_calls) == 1

    @pytest.mark.parametrize("form", KERNEL_FORMS)
    def test_no_stored_block_and_no_columns(self, form, kernel_calls):
        dense = torch.zeros(6, 8, dtype=torch.float64)
        operand = _block_operand(form, dense, (2, 2))
        assert torch.equal(
            scorch.matmul(operand, torch.ones(8, 3, dtype=torch.float64)),
            torch.zeros(6, 3, dtype=torch.float64),
        )
        empty = scorch.matmul(operand, torch.ones(8, 0, dtype=torch.float64))
        assert empty.shape == (6, 0)

    def test_a_right_operand_in_any_stride(self, kernel_calls):
        dense = _block_matrix((2, 2), 4, 4, torch.float64, seed=5)
        rhs = torch.randn(9, 8, dtype=torch.float64).t()  # 8 x 9, not row-major
        assert torch.allclose(
            scorch.matmul(dense.to_sparse_bsr((2, 2)), rhs), dense @ rhs
        )
        column = torch.randn(8, 2, dtype=torch.float64)[:, 1]  # a strided vector
        assert torch.allclose(
            scorch.matmul(dense.to_sparse_bsr((2, 2)), column), dense @ column
        )
        assert len(kernel_calls) == 2

    def test_the_operands_are_not_changed(self, kernel_calls):
        dense = _block_matrix((2, 2), 4, 4, torch.float64, seed=6)
        operand = _block_operand("bsr", dense, (2, 2))
        before = [a.clone() for level in operand._storage._mode_indices for a in level]
        values = operand._storage._value.clone()
        rhs = torch.randn(8, 3, dtype=torch.float64)
        kept = rhs.clone()
        scorch.matmul(operand, rhs)
        after = [a for level in operand._storage._mode_indices for a in level]
        assert all(torch.equal(x, y) for x, y in zip(before, after))
        assert torch.equal(operand._storage._value, values) and torch.equal(rhs, kept)


class TestBlockVectorProduct:
    """y = A @ x with block rows of no block, one block, a few blocks and many: the
    vector kernel (bsr.h, matvec_rows_vector) keeps several sets of partial sums in a
    block row of at least twice as many blocks as sets, makes up to two passes over a
    block row, and writes a block row of no block as zeros."""

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=str)
    @pytest.mark.parametrize("form", KERNEL_FORMS)
    @pytest.mark.parametrize(
        "block", [(2, 2), (3, 3), (4, 4), (2, 4), (8, 8), (16, 16), (32, 32)], ids=str
    )
    def test_vector_product_matches_the_reference(
        self, block, form, dtype, kernel_calls
    ):
        br, bc = block
        block_cols = 40
        keep = torch.zeros(4, block_cols, dtype=torch.bool)
        keep[0] = True  # every block of the row: more than twice any number of sets
        keep[1, 3] = True  # one block
        keep[3, ::7] = True  # a few; block row 2 has none
        generator = torch.Generator().manual_seed(br * 100 + bc)
        mask = keep.repeat_interleave(br, 0).repeat_interleave(bc, 1)
        values = torch.randn(4 * br, block_cols * bc, generator=generator)
        dense = (values.to(torch.float64) * mask).to(dtype)
        operand = _block_operand(form, dense, block)
        x = torch.randn(block_cols * bc, generator=generator).to(dtype)
        result = scorch.matmul(operand, x)
        assert kernel_calls == ["block_product"]
        assert result.dtype is dtype and result.shape == (4 * br,)
        tolerance = 1e-4 if dtype is torch.float32 else 1e-12
        reference = dense.to(torch.float64) @ x.to(torch.float64)
        assert torch.allclose(
            result.to(torch.float64), reference, rtol=tolerance, atol=tolerance
        )
        assert torch.all(result[2 * br : 3 * br] == 0)


class TestBlockKernelLeavesToOtherRoutes:
    """Calls the kernel does not take keep the route they had: the unblocked
    counterpart for a blocked STensor, torch for a pair of torch tensors."""

    def test_padding_keywords_and_other_dtypes(self, kernel_calls):
        ragged = _sparse((13, 17))
        padded = scorch.from_torch(ragged).to_sparse(scorch.bsr((2, 3)))
        rhs = torch.randn(17, 4, dtype=torch.float64)
        assert torch.allclose(_dense(scorch.matmul(padded, rhs)), ragged @ rhs)
        dense = _block_matrix((2, 2), 4, 4, torch.float64, seed=8)
        operand = _block_operand("bsr", dense, (2, 2))
        rhs = torch.randn(8, 3, dtype=torch.float64)
        sparse_result = scorch.matmul(operand, rhs, format="ds")
        assert sparse_result.format == TensorFormat("ds")
        assert torch.allclose(_dense(sparse_result), dense @ rhs)
        half = _block_operand("bsr", dense.to(torch.float16), (2, 2))
        result = scorch.matmul(half, rhs.to(torch.float16))
        assert torch.allclose(
            _dense(result).double(), dense @ rhs, atol=5e-2, rtol=5e-2
        )
        assert not kernel_calls

    def test_keywords_that_name_a_dense_result_are_the_plain_call(self, kernel_calls):
        # matmul's keyword rule drops format="dd" and computes out= from the plain call.
        dense = _block_matrix((2, 2), 4, 4, torch.float64, seed=9)
        operand = _block_operand("bsr", dense, (2, 2))
        rhs = torch.randn(8, 3, dtype=torch.float64)
        assert torch.allclose(
            _dense(scorch.matmul(operand, rhs, format="dd")), dense @ rhs
        )
        out = torch.empty(8, 3, dtype=torch.float64)
        returned = scorch.matmul(operand, rhs, out=out)
        assert returned is out and torch.allclose(out, dense @ rhs)
        assert len(kernel_calls) == 2

    def test_dense_pairs_never_reach_it(self, kernel_calls):
        a, b = torch.randn(4, 5), torch.randn(5, 3)
        assert torch.equal(scorch.matmul(a, b), torch.matmul(a, b))
        assert not kernel_calls


SUM_FORMS = ["bsr", "bsc", "bsr column-major"]


def _second_operand(dense, pattern, seed):
    """A matrix of ``dense``'s shape and block size whose stored blocks are ``dense``'s
    (same), partly ``dense``'s (overlap), or none of ``dense``'s (disjoint)."""
    generator = torch.Generator().manual_seed(seed)
    values = torch.randn(dense.shape, generator=generator, dtype=torch.float64)
    values = values.to(dense.dtype)
    if pattern == "same":
        return values * (dense != 0)
    other = torch.rand(dense.shape, generator=generator) < 0.5
    if pattern == "disjoint":
        return values * (dense == 0) * other
    return values * other


def _without_sum_kernel(monkeypatch, call):
    """``call()`` with blocked.block_sum declining every pair, so the sum takes the
    route through the unblocked counterparts (STensor's operators in C, which call the
    kernel themselves, hand every call to the Python methods meanwhile)."""
    with monkeypatch.context() as patched, _python_operators():
        patched.setattr(blocked, "block_sum", lambda *args: None)
        return call()


class TestBlockSum:
    @pytest.mark.parametrize("index_dtype", [torch.int64, torch.int32], ids=str)
    @pytest.mark.parametrize(
        "indices", [[0, 5000, 1, 2], [3, 100000, 4, 5], [1, 0, 2, 3], [0, 1, 1, 2]]
    )
    def test_indices_not_ascending_are_refused(self, indices, index_dtype):
        # The first and last index of the first operand's segment span one 64-index
        # word, which picks the bitmaps; a middle index lies outside that word, or two
        # repeat. The count pass refuses the segment before it sets any bit.
        import scorch_ops

        from scorch._core import _native

        module = _native.load_blocked()
        compressed = torch.tensor([0, 4], dtype=index_dtype)
        given = torch.tensor(indices, dtype=index_dtype)
        ordered = torch.tensor([0, 1, 2, 3], dtype=index_dtype)
        values = torch.ones(4, 2, 2)
        for threads in (1, scorch_ops.thread_ceiling()):
            assert (
                module.block_sum(
                    compressed,
                    given,
                    values,
                    compressed,
                    ordered,
                    values,
                    1.0,
                    1.0,
                    200000,
                    threads,
                )
                == ()
            )
            assert (
                module.block_elementwise_product(
                    compressed,
                    ordered,
                    values,
                    compressed,
                    given,
                    values,
                    200000,
                    threads,
                )
                == ()
            )

    @pytest.mark.parametrize("index_dtype", [torch.int64, torch.int32], ids=str)
    @pytest.mark.parametrize("block", [2, 4])
    @pytest.mark.parametrize("densities", [(0.01, 0.01), (0.2, 0.05)], ids=str)
    def test_two_patterns_on_several_threads(self, densities, block, index_dtype):
        # Large enough that the team rule picks several workers: each counts its own range
        # of block rows, the ranges' totals give each worker its offsets, the calling
        # thread allocates the result, and the fill claims block rows across the ranges
        # (bsr.h, pair_in_one_region).
        import scorch_ops

        from scorch._core import _native

        module = _native.load_blocked()
        n, extent = 2048, 2048 // block
        generator = torch.Generator().manual_seed(block)
        keeps, dense = [], []
        for density in densities:
            keep = torch.rand(extent, extent, generator=generator) < density
            mask = keep.repeat_interleave(block, 0).repeat_interleave(block, 1)
            values = torch.randn(n, n, generator=generator, dtype=torch.float64)
            keeps.append(keep)
            dense.append(values * mask)
        (ca, ia, va), (cb, ib, vb) = (
            (
                m.crow_indices().to(index_dtype),
                m.col_indices().to(index_dtype),
                m.values(),
            )
            for m in (d.to_sparse_bsr((block, block)) for d in dense)
        )
        threads = scorch_ops.thread_ceiling()

        def dense_of(arrays):
            return torch.sparse_bsr_tensor(*arrays, size=(n, n)).to_dense()

        total = module.block_sum(ca, ia, va, cb, ib, vb, 2.0, -1.0, extent, threads)
        assert total[0].dtype == index_dtype
        assert torch.equal(dense_of(total), 2.0 * dense[0] - dense[1])
        assert total[2].shape[0] == int((keeps[0] | keeps[1]).sum())
        product = module.block_elementwise_product(
            ca, ia, va, cb, ib, vb, extent, threads
        )
        assert torch.equal(dense_of(product), dense[0] * dense[1])
        assert product[2].shape[0] == int((keeps[0] & keeps[1]).sum())
        # Two indices swapped in a block row in the middle: refused, whichever worker
        # counts that row.
        rows = (keeps[0].sum(1) >= 2).nonzero().flatten()
        row = int(rows[len(rows) // 2])
        first = int(ca[row])
        swapped = ia.clone()
        swapped[first], swapped[first + 1] = ia[first + 1], ia[first]
        assert (
            module.block_sum(ca, swapped, va, cb, ib, vb, 1.0, 1.0, extent, threads)
            == ()
        )
        assert (
            module.block_elementwise_product(
                ca, swapped, va, cb, ib, vb, extent, threads
            )
            == ()
        )

    @pytest.mark.parametrize("operation", ["add", "subtract", "add alpha"])
    @pytest.mark.parametrize("pattern", ["same", "overlap", "disjoint"])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=str)
    @pytest.mark.parametrize("form", SUM_FORMS)
    @pytest.mark.parametrize("block", KERNEL_BLOCKS, ids=str)
    def test_sum_matches_the_reference(
        self, block, form, dtype, pattern, operation, kernel_calls, monkeypatch
    ):
        first_dense = _block_matrix(block, 6, 5, dtype, seed=sum(block) + 2)
        # The second matrix stores whole blocks: its pattern, read block by block.
        br, bc = block
        blocks = _second_operand(first_dense, pattern, seed=br * 7 + bc)
        keep = blocks.reshape(6, br, 5, bc).ne(0).any(3).any(1)
        generator = torch.Generator().manual_seed(br + 3 * bc)
        values = torch.randn(first_dense.shape, generator=generator).to(dtype)
        second_dense = values * keep.repeat_interleave(br, 0).repeat_interleave(bc, 1)
        first = _block_operand(form, first_dense, block)
        second = _block_operand(form, second_dense, block)
        call = {
            "add": lambda: first + second,
            "subtract": lambda: first - second,
            "add alpha": lambda: first.add(second, alpha=2.5),
        }[operation]
        coefficient = {"add": 1.0, "subtract": -1.0, "add alpha": 2.5}[operation]
        result = call()
        plain = block == (1, 1)  # scorch.bsr((1, 1)) is CSR: no blocks
        assert kernel_calls == ([] if plain else ["block_sum"])
        assert isinstance(result, STensor) and result.format == first.format
        assert result.dtype is dtype
        tolerance = 1e-5 if dtype is torch.float32 else 1e-12
        reference = first_dense.double() + coefficient * second_dense.double()
        assert torch.allclose(
            _dense(result).double(), reference, rtol=tolerance, atol=tolerance
        )
        other_route = _without_sum_kernel(monkeypatch, call)
        assert other_route.format == result.format
        assert torch.allclose(
            _dense(other_route).double(),
            _dense(result).double(),
            rtol=tolerance,
            atol=tolerance,
        )

    @pytest.mark.parametrize("form", SUM_FORMS)
    def test_the_same_blocks_share_the_index_arrays(self, form, kernel_calls):
        dense = _block_matrix((2, 3), 6, 5, torch.float64, seed=21)
        first = _block_operand(form, dense, (2, 3))
        second = _block_operand(form, _second_operand(dense, "same", 22), (2, 3))
        result = first + second
        assert kernel_calls == ["block_sum"]
        for level, given in zip(
            result._storage._mode_indices, first._storage._mode_indices
        ):
            assert [array.data_ptr() for array in level] == [
                array.data_ptr() for array in given
            ]
        assert torch.allclose(_dense(result), dense + _dense(second))

    def test_a_block_both_store_that_sums_to_zero_stays_stored(self, kernel_calls):
        # As torch keeps it: the sum's blocks are the union of the operands'.
        dense = _block_matrix((2, 2), 4, 4, torch.float64, seed=23)
        first = _block_operand("bsr", dense, (2, 2))
        result = first - first
        assert kernel_calls == ["block_sum"]
        assert result._storage._value.numel() == first._storage._value.numel()
        assert not _dense(result).any()


class TestBlockSumLeavesToOtherRoutes:
    """Pairs the sum kernel does not take keep the route through the unblocked
    counterparts, with its result."""

    def test_pairs_of_other_storage(self, kernel_calls):
        dense = _block_matrix((2, 2), 4, 6, torch.float64, seed=24)
        other = _second_operand(dense, "overlap", 25)
        pairs = [
            (
                _block_operand("bsr", dense, (2, 2)),
                _block_operand("bsc", other, (2, 2)),
            ),
            (
                _block_operand("bsr", dense, (2, 2)),
                scorch.from_torch(other).to_sparse(scorch.bsr((4, 2))),
            ),
            (
                _block_operand("bsr", dense, (2, 2)),
                _block_operand("bsr", other.float(), (2, 2)),
            ),
            (_block_operand("bsr", dense, (2, 2)), other),
            (_block_operand("bsr", dense, (2, 2)), scorch.from_torch(other)),
        ]
        for first, second in pairs:
            result = first + second
            assert torch.allclose(_dense(result).double(), dense + other, atol=1e-6)
        assert "block_sum" not in kernel_calls

    def test_a_gradient_and_keywords(self, kernel_calls):
        dense = _block_matrix((2, 2), 4, 4, torch.float64, seed=26)
        other = _second_operand(dense, "overlap", 27)
        first = _block_operand("bsr", dense, (2, 2))
        second = _block_operand("bsr", other, (2, 2))
        formatted = first.add(second, format="ds")
        assert formatted.format == TensorFormat("ds")
        assert torch.allclose(_dense(formatted), dense + other)
        first.requires_grad_(True)
        result = first + second
        assert result.requires_grad
        assert torch.allclose(_dense(result.detach()), dense + other)
        assert "block_sum" not in kernel_calls


def _grad_operands(form, block, side, width, seed):
    """A blocked STensor that requires grad, its dense matrix, and a dense operand that
    requires grad on ``side`` (left: ``S @ dense``; right: ``dense @ S``)."""
    dense = _block_matrix(block, 4, 3, torch.float64, seed=seed)
    stensor = _block_operand(form, dense, block).requires_grad_(True)
    generator = torch.Generator().manual_seed(seed + 1)
    inner = dense.shape[1] if side == "left" else dense.shape[0]
    shape = (
        (inner,)
        if width is None
        else ((inner, width) if side == "left" else (width, inner))
    )
    other = torch.randn(shape, generator=generator, dtype=torch.float64)
    return stensor, dense, other.requires_grad_(True)


def _product(side, stensor, other):
    return (
        scorch.matmul(stensor, other)
        if side == "left"
        else scorch.matmul(other, stensor)
    )


def _dense_gradient(stensor):
    grad = stensor.grad
    return _dense(grad) if isinstance(grad, STensor) else grad.to_dense()


GRAD_BLOCKS = [(2, 3), (4, 4), (1, 5), (3, 1)]


class TestBlockKernelGradients:
    """A product a gradient or tangent is wanted through is recorded on scorch_blocked's
    kernels (autograd._BlockOperand): A @ B and B @ A for the operand's products, A^T
    read from the same arrays, and the values' gradient by the sampled products."""

    @pytest.mark.parametrize("width", [None, 3])
    @pytest.mark.parametrize("side", ["left", "right"])
    @pytest.mark.parametrize("form", SUM_FORMS)
    @pytest.mark.parametrize("block", GRAD_BLOCKS, ids=str)
    def test_first_order(self, block, form, side, width, kernel_calls):
        stensor, dense, other = _grad_operands(form, block, side, width, seed=31)
        result = _product(side, stensor, other)
        upstream = torch.randn(result.shape, dtype=torch.float64)
        result.backward(upstream)
        assert "block_sddmm" in kernel_calls and "block_product" in kernel_calls
        reference_matrix = dense.clone().requires_grad_(True)
        reference_other = other.detach().clone().requires_grad_(True)
        reference = _product(side, reference_matrix, reference_other)
        reference.backward(upstream)
        assert type(result) is torch.Tensor and result.layout is torch.strided
        assert torch.allclose(result, reference)
        assert torch.allclose(other.grad, reference_other.grad)
        # The values' gradient: the dense one at the stored entries.
        assert torch.allclose(
            _dense_gradient(stensor), reference_matrix.grad * (dense != 0)
        )

    @pytest.mark.parametrize("side", ["left", "right"])
    @pytest.mark.parametrize("form", SUM_FORMS)
    def test_second_order(self, form, side, kernel_calls):
        stensor, dense, other = _grad_operands(form, (2, 3), side, 3, seed=33)
        first = torch.autograd.grad(
            _product(side, stensor, other).pow(2).sum(), other, create_graph=True
        )[0]
        first.sum().backward()
        reference_matrix = dense.clone().requires_grad_(True)
        reference_other = other.detach().clone().requires_grad_(True)
        reference_first = torch.autograd.grad(
            _product(side, reference_matrix, reference_other).pow(2).sum(),
            reference_other,
            create_graph=True,
        )[0]
        reference_first.sum().backward()
        assert torch.allclose(first, reference_first)
        assert torch.allclose(other.grad, reference_other.grad)
        assert torch.allclose(
            _dense_gradient(stensor), reference_matrix.grad * (dense != 0)
        )
        assert "block_sddmm" in kernel_calls

    @pytest.mark.parametrize("side", ["left", "right"])
    @pytest.mark.parametrize("width", [None, 3])
    def test_forward_mode(self, side, width, kernel_calls):
        import torch.autograd.forward_ad as fwad

        stensor, dense, other = _grad_operands("bsr", (2, 3), side, width, seed=35)
        stensor = stensor.detach()
        primal = other.detach()
        tangent = torch.randn(primal.shape, dtype=torch.float64)
        with fwad.dual_level():
            dual = fwad.make_dual(primal, tangent)
            unpacked = fwad.unpack_dual(_product(side, stensor, dual))
        assert torch.allclose(unpacked.primal, _product(side, dense, primal))
        assert torch.allclose(unpacked.tangent, _product(side, dense, tangent))
        assert kernel_calls

    def test_a_padded_matrix_keeps_the_route_through_the_unblocked_counterpart(
        self, kernel_calls
    ):
        # 13 x 17 in 2 x 3 blocks is padded, which PyTorch's block layouts cannot hold.
        ragged = _sparse((13, 17))
        stensor = scorch.from_torch(ragged).to_sparse(scorch.bsr((2, 3)))
        stensor.requires_grad_(True)
        other = torch.randn(17, 4, dtype=torch.float64, requires_grad=True)
        scorch.matmul(stensor, other).sum().backward()
        assert not kernel_calls
        assert torch.allclose(
            other.grad, ragged.t() @ torch.ones(13, 4, dtype=torch.float64)
        )


@pytest.fixture
def order_calls(monkeypatch):
    """Each block-row order scorch_blocked's block_order makes during the test."""
    module = blocked._kernels()[0]
    calls = []
    made = module.block_order

    def counted(*args, **kwargs):
        calls.append(1)
        return made(*args, **kwargs)

    monkeypatch.setattr(module, "block_order", counted)
    return calls


def _gathered_operand(form, dense, block, index_dtype):
    """A blocked STensor a dense-matrix product reads by columns: BSC on the left of
    the product (``bsc @ dense``), BSR on its right, read as its transpose."""
    if form == "bsc @ dense":
        return scorch.from_torch(_block_operand("torch bsc", dense, block, index_dtype))
    if form == "dense @ bsr":
        return scorch.from_torch(_block_operand("torch bsr", dense, block, index_dtype))
    return _block_operand("bsr column-major", dense, block)


def _gathered_product(form, operand, other):
    if form == "bsc @ dense":
        return scorch.matmul(operand, other)
    return scorch.matmul(other, operand)


def _unkept_product(form, operand, other):
    """The product as the kernel computes it with its own sort (method 1: gather) and
    no kept order."""
    arrays = blocked.kernel_arrays(operand._storage)
    pattern = (
        arrays.compressed,
        arrays.indices,
        arrays.blocks,
        arrays.shape,
        arrays.by_columns,
    )
    if form == "bsc @ dense":
        return blocked.block_product(*pattern, other, method=1)
    return blocked.dense_block_product(other, *pattern, method=1)


class TestKeptBlockOrder:
    """A product with a dense matrix that reads a pattern by columns gathers its blocks
    in block-row order: a BSC matrix times a dense one, a dense one times a BSR matrix
    (read as its transpose), and a BSR matrix's transpose in a gradient. The order is
    made once per pair of index arrays (blocked.kernel_order) and kept with them, for
    the operand and every result that holds the same arrays; a torch BSR or BSC operand
    keeps it with the tensor, while its arrays' memory and version counts are
    unchanged."""

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=str)
    @pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64], ids=str)
    @pytest.mark.parametrize("block", [(1, 8), (2, 2), (3, 2), (8, 8)], ids=str)
    @pytest.mark.parametrize(
        "form", ["bsc @ dense", "dense @ bsr", "dense @ bsr column-major"]
    )
    def test_made_once_and_equal_to_the_kernels_own_sort(
        self, form, block, index_dtype, dtype, order_calls, kernel_calls
    ):
        dense = _block_matrix(block, 7, 6, dtype, seed=sum(block) + 50)
        operand = _gathered_operand(form, dense, block, index_dtype)
        generator = torch.Generator().manual_seed(51)
        shape = (dense.shape[1], 5) if form == "bsc @ dense" else (5, dense.shape[0])
        other = torch.randn(shape, generator=generator, dtype=torch.float64).to(dtype)
        first = _gathered_product(form, operand, other)
        second = _gathered_product(form, operand, other)
        assert len(order_calls) == 1
        # A value map keeps the operand's arrays, and so its order.
        scaled = _gathered_product(form, operand * 2.0, other)
        assert len(order_calls) == 1
        assert torch.equal(first, _unkept_product(form, operand, other))
        assert torch.equal(second, first) and torch.equal(scaled, 2.0 * first)
        tolerance = 1e-4 if dtype is torch.float32 else 1e-12
        reference = _product(
            "left" if form == "bsc @ dense" else "right",
            dense.to(torch.float64),
            other.to(torch.float64),
        )
        assert torch.allclose(
            first.to(torch.float64), reference, rtol=tolerance, atol=tolerance
        )

    def test_another_pattern_has_its_own_order(self, order_calls):
        first = _block_matrix((2, 2), 6, 6, torch.float64, seed=52)
        second = _block_matrix((2, 2), 6, 6, torch.float64, seed=53)
        other = torch.randn(12, 4, dtype=torch.float64)
        for dense in (first, second, first):
            operand = scorch.from_torch(dense.to_sparse_bsc((2, 2)))
            assert torch.allclose(scorch.matmul(operand, other), dense @ other)
        # Each conversion makes new arrays: three operands, three orders.
        assert len(order_calls) == 3

    def test_products_that_read_by_rows_or_a_vector_make_none(
        self, order_calls, kernel_calls
    ):
        dense = _block_matrix((2, 3), 5, 4, torch.float64, seed=54)
        bsr = scorch.from_torch(dense.to_sparse_bsr((2, 3)))
        bsc = scorch.from_torch(dense.to_sparse_bsc((2, 3)))
        right = torch.randn(12, 3, dtype=torch.float64)
        left = torch.randn(3, 10, dtype=torch.float64)
        assert torch.allclose(scorch.matmul(bsr, right), dense @ right)
        assert torch.allclose(scorch.matmul(left, bsc), left @ dense)
        # A vector product reads a by-columns pattern in its stored order (scatter).
        assert torch.allclose(scorch.matmul(bsc, right[:, 0]), dense @ right[:, 0])
        assert torch.allclose(scorch.matmul(left[0], bsr), left[0] @ dense)
        assert len(kernel_calls) == 4 and not order_calls

    @pytest.mark.parametrize("side", ["left", "right"])
    def test_a_gradient_reads_the_kept_order(self, side, order_calls, kernel_calls):
        stensor, dense, other = _grad_operands("bsr", (2, 3), side, 3, seed=55)
        upstream = None
        grads = []
        for _ in range(2):
            other.grad = None
            result = _product(side, stensor, other)
            if upstream is None:
                upstream = torch.randn(result.shape, dtype=torch.float64)
            result.backward(upstream)
            grads.append(other.grad.clone())
        # S @ X: the gradient of X is S^T @ upstream, S read by columns. X @ S: the
        # product itself reads S^T by columns, and the gradient of X reads S by rows.
        assert len(order_calls) == 1
        reference_other = other.detach().clone().requires_grad_(True)
        _product(side, dense, reference_other).backward(upstream)
        assert torch.equal(grads[0], grads[1])
        assert torch.allclose(grads[0], reference_other.grad)

    @pytest.mark.parametrize("form", ["torch bsc @ dense", "dense @ torch bsr"])
    def test_a_torch_operand_keeps_its_order(self, form, order_calls, kernel_calls):
        # Torch gives a BSR or BSC tensor's index arrays as new objects on every read:
        # the order is kept with the tensor itself.
        dense = _block_matrix((2, 3), 6, 5, torch.float64, seed=56)
        left = form == "torch bsc @ dense"
        operand = _block_operand("torch bsc" if left else "torch bsr", dense, (2, 3))
        if left:
            other = torch.randn(15, 4, dtype=torch.float64)
            reference = dense @ other
        else:
            other = torch.randn(4, 12, dtype=torch.float64)
            reference = other @ dense
        for _ in range(3):
            result = (
                scorch.matmul(operand, other) if left else scorch.matmul(other, operand)
            )
            assert torch.allclose(result, reference)
        assert len(kernel_calls) == 3 and len(order_calls) == 1

    def test_a_torch_operand_whose_indices_change_in_place_is_sorted_again(
        self, order_calls
    ):
        # Block row 0 stores block columns 0 and 2 of three, block row 1 column 1; then
        # block row 0's first block moves to column 1, through an alias of the array.
        values = torch.randn(3, 2, 2, dtype=torch.float64)
        operand = torch.sparse_bsr_tensor(
            torch.tensor([0, 2, 3]), torch.tensor([0, 2, 1]), values, (4, 6)
        )
        other = torch.randn(3, 4, dtype=torch.float64)
        assert torch.allclose(scorch.matmul(other, operand), other @ operand.to_dense())
        operand.col_indices()[0] = 1
        assert torch.allclose(scorch.matmul(other, operand), other @ operand.to_dense())
        assert torch.allclose(scorch.matmul(other, operand), other @ operand.to_dense())
        assert len(order_calls) == 2

    def test_an_inference_tensor_is_sorted_on_every_call(self, order_calls):
        # An inference tensor counts no versions of its arrays: nothing is kept.
        dense = _block_matrix((2, 2), 4, 4, torch.float64, seed=57)
        with torch.inference_mode():
            operand = dense.to_sparse_bsr((2, 2))
            other = torch.randn(3, 8, dtype=torch.float64)
            for _ in range(2):
                assert torch.allclose(scorch.matmul(other, operand), other @ dense)
        assert len(order_calls) == 2

    def test_torch_tensors_over_the_same_arrays_share_an_order(self, order_calls):
        dense = _block_matrix((2, 2), 4, 4, torch.float64, seed=59)
        other = torch.randn(3, 8, dtype=torch.float64)
        source = dense.to_sparse_bsr((2, 2))
        crow, col = source.crow_indices().clone(), source.col_indices().clone()
        # A new tensor over the caller's index arrays on each call, as a learned weighting
        # makes.
        for scale in (1.0, 2.0, 3.0):
            weighted = torch.sparse_bsr_tensor(
                crow, col, source.values() * scale, (8, 8)
            )
            assert torch.allclose(
                scorch.matmul(other, weighted), other @ (dense * scale)
            )
        assert len(order_calls) == 1

    def test_a_torch_operands_order_is_dropped_with_its_arrays(self):
        import scorch_ops

        dense = _block_matrix((2, 2), 4, 4, torch.float64, seed=61)
        other = torch.randn(3, 8, dtype=torch.float64)
        operand = dense.to_sparse_bsr((2, 2))
        scorch.matmul(other, operand)
        state = scorch_ops.torch_structure_state(operand)
        assert state is not None
        (order,) = state[blocked.TORCH_BLOCK_ORDERS].values()
        kept = weakref.ref(order[0])
        del operand, state, order
        gc.collect()
        assert kept() is None

    def test_a_kept_order_does_not_keep_its_tensor(self, order_calls):
        dense = _block_matrix((2, 2), 4, 4, torch.float64, seed=58)
        other = torch.randn(8, 3, dtype=torch.float64)
        torch_operand = dense.to_sparse_bsc((2, 2))
        stensor = scorch.from_torch(dense.to_sparse_bsc((2, 2)))
        assert torch.allclose(scorch.matmul(torch_operand, other), dense @ other)
        assert torch.allclose(scorch.matmul(stensor, other), dense @ other)
        assert len(order_calls) == 2
        held = [weakref.ref(torch_operand), weakref.ref(stensor)]
        del torch_operand, stensor
        gc.collect()
        assert all(reference() is None for reference in held)


class TestBlockDense:
    """A blocked matrix the kernels read is made dense by scorch_blocked's export, in
    to_dense and to_torch(layout=torch.strided) alike."""

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=str)
    @pytest.mark.parametrize("form", SUM_FORMS)
    @pytest.mark.parametrize("block", KERNEL_BLOCKS, ids=str)
    def test_dense_matches(self, block, form, dtype, kernel_calls):
        dense = _block_matrix(block, 6, 5, dtype, seed=sum(block) + 5)
        operand = _block_operand(form, dense, block)
        exported = operand.to_torch(layout=torch.strided)
        made = operand.to_dense()
        plain = block == (1, 1)  # CSR or CSC: no blocks
        assert kernel_calls == ([] if plain else ["block_to_dense"] * 2)
        assert torch.equal(exported, dense)
        assert made.format == TensorFormat("dd") and made.name == operand.name
        assert torch.equal(_dense(made), dense)

    def test_in_place(self, kernel_calls):
        dense = _block_matrix((2, 3), 4, 4, torch.float64, seed=43)
        operand = _block_operand("bsr", dense, (2, 3))
        assert operand.to_dense(in_place=True) is operand
        assert operand.format == TensorFormat("dd")
        assert torch.equal(_dense(operand), dense)
        assert kernel_calls == ["block_to_dense"]

    def test_a_padded_matrix_keeps_the_reference_conversion(self, kernel_calls):
        ragged = _sparse((13, 17))
        padded = scorch.from_torch(ragged).to_sparse(scorch.bsr((2, 3)))
        assert torch.equal(padded.to_torch(layout=torch.strided), ragged)
        assert not kernel_calls

    def test_values_with_history_keep_their_gradient(self, kernel_calls):
        dense = _block_matrix((2, 3), 4, 4, torch.float64, seed=44)
        operand = _block_operand("bsr", dense, (2, 3)).requires_grad_(True)
        operand.to_torch(layout=torch.strided).sum().backward()
        assert torch.equal(_dense_gradient(operand), (dense != 0).to(torch.float64))


@pytest.mark.parametrize("batched", [False, True])
def test_one_by_one_blocks_of_bsc_are_stored_as_csc(batched):
    # A map that only orders dimensions is stored as plain levels over a mode order.
    mask = torch.rand(4, 6, generator=torch.Generator().manual_seed(45)) < 0.4
    dense = torch.randn(2, 4, 6, dtype=torch.float64) * mask
    dense = dense if batched else dense[0]
    stensor = STensor.from_torch(dense.to_sparse_bsc((1, 1)))
    assert torch.equal(stensor.to_torch(layout=torch.strided), dense)
    assert not stensor.format.is_blocked
    if not batched:
        assert stensor.to_torch().layout is torch.sparse_csc
        x = torch.randn(6, dtype=torch.float64)
        assert torch.allclose(scorch.matmul(stensor, x), dense @ x)


def _shares_arrays(result, operand):
    return [
        array.data_ptr() for level in result._storage._mode_indices for array in level
    ] == [
        array.data_ptr() for level in operand._storage._mode_indices for array in level
    ]


class TestBlockElementwiseProduct:
    @pytest.mark.parametrize("pattern", ["same", "overlap", "disjoint"])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=str)
    @pytest.mark.parametrize("form", SUM_FORMS)
    @pytest.mark.parametrize("block", KERNEL_BLOCKS, ids=str)
    def test_two_blocked_matrices(
        self, block, form, dtype, pattern, kernel_calls, monkeypatch
    ):
        first_dense = _block_matrix(block, 6, 5, dtype, seed=sum(block) + 7)
        br, bc = block
        blocks = _second_operand(first_dense, pattern, seed=br * 5 + bc)
        keep = blocks.reshape(6, br, 5, bc).ne(0).any(3).any(1)
        generator = torch.Generator().manual_seed(br + 7 * bc)
        values = torch.randn(first_dense.shape, generator=generator).to(dtype)
        second_dense = values * keep.repeat_interleave(br, 0).repeat_interleave(bc, 1)
        first = _block_operand(form, first_dense, block)
        second = _block_operand(form, second_dense, block)
        result = first * second
        plain = block == (1, 1)
        assert ("block_elementwise_product" in kernel_calls) is not plain
        assert isinstance(result, STensor) and result.format == first.format
        tolerance = 1e-5 if dtype is torch.float32 else 1e-12
        reference = first_dense.double() * second_dense.double()
        assert torch.allclose(
            _dense(result).double(), reference, rtol=tolerance, atol=tolerance
        )
        with monkeypatch.context() as patched, _python_operators():
            patched.setattr(blocked, "block_elementwise_product", lambda *args: None)
            other_route = first * second
        assert other_route.format == result.format
        assert torch.allclose(
            _dense(other_route).double(), _dense(result).double(), atol=tolerance
        )
        if pattern == "same" and not plain:
            assert _shares_arrays(result, first)

    @pytest.mark.parametrize(
        "dense_form", ["matrix", "row", "column", "dense STensor", "transposed"]
    )
    @pytest.mark.parametrize("order", ["blocked first", "dense first"])
    @pytest.mark.parametrize("form", SUM_FORMS)
    def test_a_blocked_matrix_and_a_dense_one(
        self, form, order, dense_form, kernel_calls
    ):
        dense = _block_matrix((2, 3), 6, 5, torch.float64, seed=47)
        operand = _block_operand(form, dense, (2, 3))
        generator = torch.Generator().manual_seed(48)
        full = torch.randn(12, 15, generator=generator, dtype=torch.float64)
        other = {
            "matrix": full,
            "row": full[0],
            "column": full[:, :1],
            "dense STensor": STensor.from_torch(full),
            "transposed": full.t().contiguous().t(),
        }[dense_form]
        result = operand * other if order == "blocked first" else other * operand
        plain_other = _dense(other) if isinstance(other, STensor) else other
        assert kernel_calls == ["block_sample"]
        assert result.format == operand.format and _shares_arrays(result, operand)
        assert torch.allclose(_dense(result), dense * plain_other)

    def test_value_maps_share_the_index_arrays(self, kernel_calls):
        dense = _block_matrix((2, 3), 4, 4, torch.float64, seed=49)
        operand = _block_operand("bsr", dense, (2, 3))
        for result, reference in (
            (operand * 2.5, dense * 2.5),
            (-operand, -dense),
            (operand / 4, dense / 4),
        ):
            assert result.format == operand.format and _shares_arrays(result, operand)
            assert torch.allclose(_dense(result), reference)
        assert kernel_calls.count("scaled_values") == 3


class TestBlockElementwiseProductLeavesToOtherRoutes:
    def test_pairs_of_other_storage(self, kernel_calls):
        dense = _block_matrix((2, 2), 4, 6, torch.float64, seed=50)
        other = _second_operand(dense, "overlap", 51)
        pairs = [
            (
                _block_operand("bsr", dense, (2, 2)),
                _block_operand("bsc", other, (2, 2)),
            ),
            (
                _block_operand("bsr", dense, (2, 2)),
                scorch.from_torch(other).to_sparse(scorch.bsr((4, 2))),
            ),
            (_block_operand("bsr", dense, (2, 2)), other.float()),
            (
                _block_operand("bsr", dense, (2, 2)),
                torch.randn(3, 8, 12, dtype=torch.float64),
            ),
        ]
        for first, second in pairs:
            result = first * second
            plain = _dense(second) if isinstance(second, STensor) else second
            assert torch.allclose(
                _dense(result).double(), (dense * plain).double(), atol=1e-6
            )
        assert "block_elementwise_product" not in kernel_calls
        assert "block_sample" not in kernel_calls

    def test_a_gradient(self, kernel_calls):
        dense = _block_matrix((2, 2), 4, 4, torch.float64, seed=52)
        operand = _block_operand("bsr", dense, (2, 2)).requires_grad_(True)
        other = torch.randn(8, 8, dtype=torch.float64)
        result = operand * other
        assert result.requires_grad
        assert torch.allclose(_dense(result.detach()), dense * other)
        assert "block_sample" not in kernel_calls


def _bits(tensor):
    """The bit patterns of a float tensor, every NaN made one pattern."""
    tensor = torch.where(torch.isnan(tensor), torch.nan, tensor)
    return tensor.view(torch.int32 if tensor.dtype is torch.float32 else torch.int64)


# Values the value maps must give torch's results for, bit for bit: signed zeros,
# infinities, NaN, subnormals, values near the largest finite value.
_SPECIAL_VALUES = [
    0.0,
    -0.0,
    math.inf,
    -math.inf,
    math.nan,
    1e-45,
    1e-310,
    3.4e38,
    1.7e308,
]


_MAP_NUMBERS = [2.5, -3, 0.1, 1 / 3, 3.0000001, 2**53, -(2**53), 1e-300, 1e300, 0.0]
# Each operation with each number; negation takes none.
_VALUE_MAPS = [
    (operation, number)
    for operation in ("mul", "rmul", "div", "true_divide")
    for number in _MAP_NUMBERS
] + [("neg", None)]


class TestBlockValueMaps:
    @pytest.mark.parametrize(("operation", "number"), _VALUE_MAPS)
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=str)
    @pytest.mark.parametrize("form", ["bsr", "bsc", "bsr column-major", "padded"])
    def test_torch_values_bit_for_bit(
        self, form, dtype, operation, number, kernel_calls
    ):
        if form == "padded":
            dense = _block_matrix((3, 3), 4, 3, dtype, seed=60)[:10, :8]
            operand = scorch.from_torch(dense).to_sparse(scorch.bsr((3, 3)))
        else:
            dense = _block_matrix((2, 3), 6, 4, dtype, seed=61)
            operand = _block_operand(form, dense, (2, 3))
        storage = operand._storage
        padding = blocked.padding_mask(
            storage.layout, storage._mode_indices, storage._value.numel()
        )
        inside = (
            torch.ones(storage._value.numel(), dtype=torch.bool)
            if padding is None
            else ~padding
        )
        # Put the special values among the stored ones inside the shape.
        keep = (storage._value.ne(0) & inside).nonzero().flatten()
        keep = keep[: len(_SPECIAL_VALUES)]
        storage._value[keep] = torch.tensor(
            _SPECIAL_VALUES[: keep.numel()], dtype=dtype
        )
        values = storage._value.clone()
        plain = _dense(operand)
        kernel_calls.clear()
        result = {
            "mul": lambda: operand * number,
            "rmul": lambda: number * operand,
            "div": lambda: operand / number,
            "true_divide": lambda: scorch._core.elementwise.true_divide(
                operand, number
            ),
            "neg": lambda: -operand,
        }[operation]()
        calls = list(kernel_calls)
        # torch's operation on each stored value: what every stored value of the
        # result must be, bit for bit. (An implicit zero stays +0 in a sparse result,
        # as in torch's, where dense 0 * -3 is -0.)
        torch_operation = {
            "mul": lambda x: x * number,
            "rmul": lambda x: number * x,
            "div": lambda x: x / number,
            "true_divide": lambda x: torch.true_divide(x, number),
            "neg": lambda x: -x,
        }[operation]
        # The general route takes a padded operand whose padding the number, cast to
        # the values' dtype, would leave nonzero (0 * inf, 0 / 0).
        cast = torch.tensor(
            1.0 if number is None else float(number), dtype=torch.float64
        ).to(dtype)
        dividing = operation in ("div", "true_divide")
        keeps_zero = operation == "neg" or (
            bool(torch.isfinite(cast)) and not (dividing and cast == 0)
        )
        expected = ["scaled_values"] if keeps_zero or form != "padded" else []
        assert calls == expected
        assert result.format == operand.format
        if expected:
            assert _shares_arrays(result, operand)
        assert result.dtype == dtype
        got = result._storage._value
        assert torch.equal(_bits(got[inside]), _bits(torch_operation(values)[inside]))
        assert got[~inside].eq(0).all()
        if bool(torch.isfinite(cast)) and cast != 0:
            # The implicit zeros map to zeros (-0 where dense 0 * -3 gives it).
            assert torch.allclose(
                _dense(result), torch_operation(plain), equal_nan=True, atol=0, rtol=0
            )

    @pytest.mark.parametrize(
        "number",
        [math.inf, -math.inf, math.nan, 0.0],
        ids=["inf", "-inf", "nan", "zero"],
    )
    def test_padding_left_zero_by_the_general_route(self, number, kernel_calls):
        dense = _block_matrix((3, 3), 4, 3, torch.float64, seed=62)[:10, :8]
        operand = scorch.from_torch(dense).to_sparse(scorch.bsr((3, 3)))
        result = operand / number if number == 0.0 else operand * number
        assert kernel_calls == []
        padding = blocked.padding_mask(
            result._storage.layout,
            result._storage._mode_indices,
            result._storage._value.numel(),
        )
        assert padding is not None and padding.any()
        assert result._storage._value[padding].eq(0).all()
        unpadded = _block_operand(
            "bsr", _block_matrix((2, 2), 3, 3, torch.float64, 63), (2, 2)
        )
        reference = unpadded._storage._value * math.inf
        kernel_calls.clear()
        scaled = unpadded * math.inf
        assert kernel_calls == ["scaled_values"]
        assert torch.equal(_bits(scaled._storage._value), _bits(reference))

    def test_calls_left_to_the_general_route(self, kernel_calls):
        dense = _block_matrix((2, 2), 3, 3, torch.float64, seed=64)
        operand = _block_operand("bsr", dense, (2, 2))
        half = _block_operand("bsr", dense.half(), (2, 2))
        others = [
            (lambda: operand * True, dense * True),
            (lambda: operand * (2**53 + 2), dense * (2**53 + 2)),
            (lambda: operand * torch.tensor(2.5), dense * 2.5),
            (lambda: operand * (1 + 2j), dense * (1 + 2j)),
            (lambda: operand // 2, dense // 2),
            (
                lambda: scorch._core.elementwise.div(operand, 2, rounding_mode="floor"),
                dense // 2,
            ),
            (lambda: half * 2.5, (dense.half() * 2.5)),
        ]
        for compute, reference in others:
            kernel_calls.clear()
            result = compute()
            assert "scaled_values" not in kernel_calls
            assert torch.allclose(
                _dense(result).to(reference.dtype), reference, equal_nan=True
            )

    def test_a_gradient_is_recorded_by_the_general_route(self, kernel_calls):
        dense = _block_matrix((2, 2), 3, 3, torch.float64, seed=65)
        operand = _block_operand("bsr", dense, (2, 2)).requires_grad_(True)
        result = operand * 2.5
        assert result.requires_grad and kernel_calls == []
        with torch.no_grad():
            unrecorded = operand * 2.5
        assert not unrecorded.requires_grad
        assert kernel_calls == ["scaled_values"]
        kernel_calls.clear()
        assert torch.equal(_dense(unrecorded), _dense(result.detach()))


@pytest.fixture
def walks(monkeypatch):
    """Every walk of a storage's index arrays (storage._validate_index_storage) during
    the test, counted."""
    from scorch._core import storage as storage_module

    counted = []
    walk = storage_module._validate_index_storage

    def counting(*args, **kwargs):
        counted.append(1)
        return walk(*args, **kwargs)

    monkeypatch.setattr(storage_module, "_validate_index_storage", counting)
    return counted


@pytest.fixture
def kernel_results_walked():
    """Sets whether kernel results are walked (storage._VALIDATE_KERNEL_RESULTS, on for
    the whole suite by tests/conftest.py); restored after the test."""
    from scorch._core import storage as storage_module

    cell = storage_module._VALIDATE_KERNEL_RESULTS
    saved = cell[0]

    def set_walked(walked):
        cell[0] = walked

    yield set_walked
    cell[0] = saved


class TestKernelResultStorage:
    """The storage of a blocked kernel's result (SparseStorage._kernel_result): built
    without the constructor's checks, it keeps the operand's validation stamp for the
    arrays the two share and computes it for the arrays the kernel made."""

    def _operand(self, seed=70):
        dense = _block_matrix((2, 2), 4, 4, torch.float64, seed)
        return dense, _block_operand("bsr", dense, (2, 2))

    def test_a_value_map_shares_the_operands_arrays_and_their_stamp(
        self, walks, kernel_results_walked
    ):
        from scorch._core.storage import _validation_stamp

        kernel_results_walked(False)
        dense, operand = self._operand()
        operand._storage.validate()
        walks.clear()
        for result in (operand * 2.5, -operand, operand / 4.0):
            storage = result._storage
            assert storage._mode_indices is operand._storage._mode_indices
            assert storage.layout is operand._storage.layout
            assert result._metadata is operand._metadata
            assert storage._checked == _validation_stamp(
                storage._mode_indices, storage._value
            )
            assert storage._checked[0] is operand._storage._checked[0]
            result._storage.validate_unless_already_checked()
        assert walks == []
        assert torch.equal(_dense(operand * 2.5), dense * 2.5)

    def test_arrays_written_in_place_since_their_check_are_walked_again(
        self, walks, kernel_results_walked
    ):
        kernel_results_walked(False)
        dense, operand = self._operand(71)
        operand._storage.validate()
        # A write that leaves the arrays valid, but moves their version count.
        operand._storage._mode_indices[1][1].add_(0)
        walks.clear()
        result = operand * 2.5
        assert walks == []
        result._storage.validate_unless_already_checked()
        assert walks == [1]
        # The walk passed and recorded the arrays as they are now.
        result._storage.validate_unless_already_checked()
        assert walks == [1]
        assert torch.equal(_dense(result), dense * 2.5)

    def test_an_operand_without_a_stamp_gives_a_result_without_one(
        self, walks, kernel_results_walked
    ):
        kernel_results_walked(False)
        _, operand = self._operand(72)
        object.__delattr__(operand._storage, "_checked")
        result = -operand
        assert getattr(result._storage, "_checked", None) is None
        walks.clear()
        result._storage.validate_unless_already_checked()
        assert walks == [1]

    @pytest.mark.parametrize("walked", [False, True])
    def test_the_kernel_results_flag_walks_the_result(
        self, walked, walks, kernel_results_walked
    ):
        kernel_results_walked(walked)
        _, operand = self._operand(73)
        walks.clear()
        operand * 2.5
        assert walks == ([1] if walked else [])

    @pytest.mark.parametrize("pattern", ["same", "overlap"])
    def test_arrays_a_kernel_made_are_stamped_as_they_are(
        self, pattern, walks, kernel_results_walked
    ):
        from scorch._core.storage import _validation_stamp

        kernel_results_walked(False)
        dense, operand = self._operand(74)
        other_dense = _second_operand(dense, pattern, 75)
        other = _block_operand("bsr", other_dense, (2, 2))
        operand._storage.validate()
        walks.clear()
        results = [
            (operand + other, dense + other_dense),
            (operand * other, dense * other_dense),
        ]
        for result, _ in results:
            storage = result._storage
            assert storage._checked == _validation_stamp(
                storage._mode_indices, storage._value
            )
            result._storage.validate_unless_already_checked()
        assert walks == []
        for result, expected in results:
            assert torch.equal(_dense(result), expected)

    def test_a_result_under_no_grad_has_metadata_of_its_own(self):
        _, operand = self._operand(76)
        operand.requires_grad_(True)
        with torch.no_grad():
            result = operand * 2.5
        assert result._metadata is not operand._metadata
        assert not result.requires_grad
        assert result._metadata.layout is result._storage.layout
        assert result.dtype == operand.dtype


def _served():
    """Products scorch.matmul's C entry point has made itself so far (planned_matmul.h,
    planned_matmul_blocked), once scorch_blocked is loaded."""
    from scorch._core import _native

    blocked._kernels()
    return _native.load().planned_matmul_blocked_served()


def _python_matmul(a, b):
    """The product as the Python function makes it, with no C entry point in front."""
    from scorch._core import ops

    return ops._matmul_python(a, b)


# (form, index dtype): STensors adopted from torch BSR and BSC tensors of either index dtype,
# column-major blocks (int64, which conversions make), and torch tensors of either.
C_PRODUCT_FORMS = [
    (form, index_dtype)
    for form in ("bsr", "bsc", "torch bsr", "torch bsc")
    for index_dtype in (torch.int64, torch.int32)
] + [("bsr column-major", torch.int64)]


def _c_product_operand(form, dense, block, index_dtype):
    if form in ("bsr", "bsc"):
        return scorch.from_torch(
            _block_operand("torch " + form, dense, block, index_dtype)
        )
    return _block_operand(form, dense, block, index_dtype)


class TestBlockedProductsInC:
    """scorch.matmul's C entry point makes a blocked operand's product with a strided
    tensor itself when the Python function would make it by the same kernel call
    (planned_matmul.h, planned_matmul_blocked): the same result, bit for bit, and every
    other call goes to the Python function."""

    @pytest.mark.parametrize("width", [None, 1, 5], ids=["vector", "k1", "k5"])
    @pytest.mark.parametrize("side", ["A @ x", "x @ A"])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=str)
    @pytest.mark.parametrize(("form", "index_dtype"), C_PRODUCT_FORMS, ids=str)
    @pytest.mark.parametrize("block", [(1, 1), (2, 3), (4, 4), (1, 3)], ids=str)
    def test_made_in_c_bit_for_bit(self, block, form, index_dtype, dtype, side, width):
        dense = _block_matrix(block, 5, 4, dtype, seed=80)
        operand = _c_product_operand(form, dense, block, index_dtype)
        generator = torch.Generator().manual_seed(81)
        extent = dense.shape[1] if side == "A @ x" else dense.shape[0]
        shape = (
            (extent,)
            if width is None
            else ((extent, width) if side == "A @ x" else (width, extent))
        )
        other = torch.randn(shape, generator=generator, dtype=dtype)

        def product():
            if side == "A @ x":
                return scorch.matmul(operand, other)
            return scorch.matmul(other, operand)

        # A product that gathers a by-columns read of a matrix (BSC @ X, X @ BSR) needs the
        # kept order, which the first call makes in Python: an STensor's in its storage's
        # reading, a torch tensor's in its index arrays' structure.
        by_columns = form in ("bsc", "torch bsc")
        gathers = width is not None and (
            by_columns if side == "A @ x" else not by_columns
        )
        product()
        before = _served()
        result = product()
        # An STensor of 1 x 1 blocks is stored unblocked (CSR or CSC), which is the CSR
        # products' business, not this path's.
        blocked_operand = not isinstance(operand, STensor) or (
            operand._metadata.layout.format._level_map is not None
        )
        made_in_c = blocked_operand
        assert _served() - before == (1 if made_in_c else 0)
        expected = (
            _python_matmul(operand, other)
            if side == "A @ x"
            else _python_matmul(other, operand)
        )
        assert torch.equal(result, expected)
        reference = (
            dense.double() @ other.double()
            if side == "A @ x"
            else (other.double() @ dense.double())
        )
        tol = 1e-4 if dtype is torch.float32 else 1e-10
        assert torch.allclose(result.double(), reference, rtol=tol, atol=tol)

    def test_a_value_maps_result_is_made_in_c_on_its_first_product(self):
        dense = _block_matrix((2, 2), 6, 6, torch.float64, seed=82)
        operand = _block_operand("bsr", dense, (2, 2))
        other = torch.randn(8, 12, dtype=torch.float64)
        scorch.matmul(other, operand)  # makes the reading and the kept order
        for mapped in (operand * 2.5, -operand, operand / 3.0, operand * operand):
            before = _served()
            result = scorch.matmul(other, mapped)
            assert _served() - before == 1
            assert torch.allclose(result, other @ _dense(mapped))

    def test_new_values_are_read_again(self):
        dense = _block_matrix((2, 2), 4, 4, torch.float64, seed=83)
        operand = _block_operand("bsr", dense, (2, 2))
        x = torch.randn(8, dtype=torch.float64)
        scorch.matmul(operand, x)
        storage = operand._storage
        replaced = storage._value * 2
        object.__setattr__(storage, "_value", replaced)
        before = _served()
        # The reading names the old values: the Python function reads the storage again,
        # and the next call is made in C with the new ones.
        first = scorch.matmul(operand, x)
        assert _served() == before
        second = scorch.matmul(operand, x)
        assert _served() - before == 1
        assert torch.equal(first, second)
        assert torch.allclose(second, (dense * 2) @ x)

    def test_values_written_in_place_are_read(self):
        dense = _block_matrix((2, 2), 4, 4, torch.float64, seed=84)
        operand = _block_operand("bsr", dense, (2, 2))
        x = torch.randn(8, dtype=torch.float64)
        scorch.matmul(operand, x)
        operand._storage._value.mul_(3)
        before = _served()
        result = scorch.matmul(operand, x)
        assert _served() - before == 1
        assert torch.allclose(result, (dense * 3) @ x)

    def test_a_torch_operand_that_requires_grad_is_recorded_by_the_python_function(
        self,
    ):
        """The C entry point records no torch operand's product: a call in which a torch
        operand requires grad goes to the Python function, which records the einsum
        derivative on the product of the detached operands, made by the C entry point
        (served once per call). A torch BSR operand's gradient is the unmasked one, dense
        and strided, as torch's mv gives it."""
        dense = _block_matrix((2, 2), 4, 4, torch.float64, seed=85)
        x = torch.randn(8, dtype=torch.float64)
        torch_weight = dense.to_sparse_bsr((2, 2)).requires_grad_(True)
        scorch.matmul(torch_weight.detach(), x)
        before = _served()
        result = scorch.matmul(torch_weight, x)
        assert type(result.grad_fn).__name__ == "_EinsumValuesBackward"
        assert _served() - before == 1
        upstream = torch.randn(8, dtype=torch.float64)
        (grad,) = torch.autograd.grad(result, torch_weight, upstream)
        assert grad.layout is torch.strided
        torch.testing.assert_close(grad, torch.outer(upstream, x), rtol=0, atol=1e-12)
        with torch.no_grad():
            unrecorded = scorch.matmul(torch_weight, x)
        assert not unrecorded.requires_grad and _served() - before == 2
        xg = x.clone().requires_grad_(True)
        recorded = scorch.matmul(torch_weight.detach(), xg)
        assert type(recorded.grad_fn).__name__ == "_EinsumValuesBackward"
        assert _served() - before == 3
        (grad_x,) = torch.autograd.grad(recorded, xg, upstream)
        torch.testing.assert_close(grad_x, dense.t() @ upstream, rtol=0, atol=1e-12)

    def test_a_forward_mode_tangent_goes_to_the_python_function(self):
        import torch.autograd.forward_ad as fwad

        dense = _block_matrix((2, 2), 4, 4, torch.float64, seed=86)
        operand = _block_operand("bsr", dense, (2, 2))
        x = torch.randn(8, dtype=torch.float64)
        scorch.matmul(operand, x)
        before = _served()
        with fwad.dual_level():
            dual = fwad.make_dual(x, torch.ones_like(x))
            result = scorch.matmul(operand, dual)
            tangent = fwad.unpack_dual(result).tangent
        assert _served() == before
        assert tangent is not None
        assert torch.allclose(tangent, dense @ torch.ones_like(x))

    def test_other_operands_go_to_the_python_function(self):
        dense = _block_matrix((2, 2), 4, 4, torch.float64, seed=87)
        operand = _block_operand("bsr", dense, (2, 2))
        x = torch.randn(8, dtype=torch.float64)
        scorch.matmul(operand, x)
        before = _served()
        # A subclass, a dense STensor, another dtype, another length.
        parameter = torch.nn.Parameter(x.clone(), requires_grad=False)
        assert torch.allclose(scorch.matmul(operand, parameter), dense @ x)
        assert torch.allclose(
            _dense(scorch.matmul(operand, scorch.from_torch(x))), dense @ x
        )
        for other in (x.float(), torch.randn(6, dtype=torch.float64)):
            with pytest.raises(Exception) as made:
                scorch.matmul(operand, other)
            with pytest.raises(type(made.value)) as python:
                _python_matmul(operand, other)
            assert str(made.value) == str(python.value)
        assert _served() == before

    def test_with_plans_off_every_call_goes_to_the_python_function(self):
        from scorch._core import ops

        dense = _block_matrix((2, 2), 4, 4, torch.float64, seed=88)
        operand = _block_operand("bsr", dense, (2, 2))
        x = torch.randn(8, dtype=torch.float64)
        scorch.matmul(operand, x)
        saved = ops._PLAN_ENABLED[0]
        ops._PLAN_ENABLED[0] = False
        try:
            before = _served()
            result = scorch.matmul(operand, x)
            assert _served() == before
        finally:
            ops._PLAN_ENABLED[0] = saved
        assert torch.allclose(result, dense @ x)


def _transposed_operand_variants(x):
    """``x`` (m x rows) in the layouts ``dense @ A`` can receive it: its transpose's own
    memory (``x^T`` stored row-major, so the kernel reads it with no copy), row-major
    (copied by the blocked transpose), a column window of a wider row-major matrix (the
    same, rows further apart than its width) and every other column of a wider matrix
    (columns not unit-strided: copied by torch)."""
    m, rows = x.shape
    wide = torch.zeros(m, rows + 7, dtype=x.dtype)
    wide[:, 3 : 3 + rows] = x
    spread = torch.zeros(m, 2 * rows, dtype=x.dtype)
    spread[:, ::2] = x
    return {
        "transpose's memory": x.t().contiguous().t(),
        "row-major": x.contiguous(),
        "column window": wide[:, 3 : 3 + rows],
        "every other column": spread[:, ::2],
    }


class TestTransposedDenseOperand:
    """``dense @ A`` reads ``dense`` by columns, as ``A^T @ dense^T``: a ``dense`` that is
    not already the transpose of a row-major matrix is copied into one first, by the
    blocked transpose (csrc/transpose.h) when its columns are unit-strided. A transpose is
    exact and the kernel reads the copy in the order it reads ``dense^T``'s own memory, so
    every layout gives the product bit for bit, in each of the products' methods, at shapes
    with and without whole micro-tiles and cache blocks of the transpose, and above the size
    at which the transpose splits over torch's threads."""

    @pytest.mark.parametrize("method", [1, 2], ids=["gather", "scatter"])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=str)
    @pytest.mark.parametrize("form", ["bsr", "bsc", "bsr column-major"])
    @pytest.mark.parametrize(
        ("block", "block_rows", "m"),
        [((2, 3), 7, 5), ((4, 4), 20, 70), ((3, 1), 9, 9), ((8, 8), 9, 17)],
        ids=["2x3 m5", "4x4 m70", "3x1 m9", "8x8 m17"],
    )
    def test_every_layout_gives_the_same_bits(
        self, block, block_rows, m, form, dtype, method
    ):
        dense = _block_matrix(block, block_rows, 4, dtype, seed=90)
        operand = _block_operand(form, dense, block)
        arrays = blocked.kernel_arrays(operand._storage)
        pattern = (
            arrays.compressed,
            arrays.indices,
            arrays.blocks,
            arrays.shape,
            arrays.by_columns,
        )
        x = torch.randn(
            m, dense.shape[0], generator=torch.Generator().manual_seed(91), dtype=dtype
        )
        results = {
            name: blocked.dense_block_product(variant, *pattern, method=method)
            for name, variant in _transposed_operand_variants(x).items()
        }
        expected = results["transpose's memory"]
        reference = (x.double() @ dense.double()).to(dtype)
        assert torch.allclose(expected, reference, rtol=1e-4, atol=1e-4)
        for name, result in results.items():
            assert result.is_contiguous(), name
            assert torch.equal(result, expected), name
        for name, variant in _transposed_operand_variants(x).items():
            assert torch.equal(scorch.matmul(variant, operand), expected), name

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=str)
    def test_a_transpose_split_over_threads_gives_the_same_bits(self, dtype):
        # 128 x 4096 = 524,288 elements: above the size at which the transpose splits over
        # torch's pool when the call may use more than one thread.
        dense = _block_matrix((4, 4), 1024, 2, dtype, seed=92)
        operand = _block_operand("bsr", dense, (4, 4))
        x = torch.randn(
            128,
            dense.shape[0],
            generator=torch.Generator().manual_seed(93),
            dtype=dtype,
        )
        saved = torch.get_num_threads()
        try:
            torch.set_num_threads(max(saved, 2))
            results = {
                name: scorch.matmul(variant, operand)
                for name, variant in _transposed_operand_variants(x).items()
            }
        finally:
            torch.set_num_threads(saved)
        expected = results["transpose's memory"]
        reference = (x.double() @ dense.double()).to(dtype)
        assert torch.allclose(expected, reference, rtol=1e-4, atol=1e-4)
        for name, result in results.items():
            assert torch.equal(result, expected), name


def _grad_served():
    from scorch._core import _native

    return _native.load().planned_matmul_blocked_grad_served()


def _backward_served():
    from scorch._core import _native

    return _native.load().planned_matmul_blocked_backward_served()


# Blocked STensors made both ways: converted by scorch (to_sparse) and from a torch BSR or
# BSC tensor (from_torch).
RECORDED_FORMS = ["bsr", "bsc", "bsr column-major", "from torch bsr", "from torch bsc"]


def _recorded_operand(form, dense, block):
    if form.startswith("from "):
        return scorch.from_torch(_block_operand(form[len("from ") :], dense, block))
    return _block_operand(form, dense, block)


def _recorded_setup(form, block, dtype, side, width, wants, seed):
    """Two identical (STensor, dense operand) pairs for one recorded product, so the C
    entry point's and the Python function's gradients accumulate apart; ``wants`` names
    which operands require grad."""
    dense = _block_matrix(block, 5, 4, dtype, seed=seed)
    generator = torch.Generator().manual_seed(seed + 1)
    extent = dense.shape[1] if side == "A @ x" else dense.shape[0]
    shape = (
        (extent,)
        if width is None
        else ((extent, width) if side == "A @ x" else (width, extent))
    )
    other = torch.randn(shape, generator=generator, dtype=dtype)
    pairs = []
    for _ in range(2):
        operand = _recorded_operand(form, dense, block)
        assert type(operand) is STensor
        if wants in ("values", "both"):
            operand = operand.requires_grad_(True)
        x = other.clone().requires_grad_(wants in ("dense", "both"))
        pairs.append((operand, x))
    return dense, pairs


def _side_product(side, operand, x, matmul):
    return matmul(operand, x) if side == "A @ x" else matmul(x, operand)


def _gradients(operand, x):
    grad = operand.grad
    if grad is not None:
        grad = _dense(grad) if isinstance(grad, STensor) else grad.to_dense()
    return grad, x.grad


class TestBlockedProductsRecordedInC:
    """A blocked STensor's product that autograd must record is made and recorded by
    scorch.matmul's C entry point (planned_matmul.h, BlockedMatmulGrad): the forward is
    the kernel call the Python Functions make, and the backward their kernel calls, made
    in C when no graph of the backward is built and by their code
    (autograd.blocked_mm_backward) when one is, so the product and every gradient are
    those of the Python function bit for bit."""

    @pytest.mark.parametrize("wants", ["values", "dense", "both"])
    @pytest.mark.parametrize("width", [None, 1, 5], ids=["vector", "k1", "k5"])
    @pytest.mark.parametrize("side", ["A @ x", "x @ A"])
    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64], ids=str)
    @pytest.mark.parametrize("form", RECORDED_FORMS)
    @pytest.mark.parametrize("block", [(2, 3), (4, 4), (1, 3), (3, 1)], ids=str)
    def test_recorded_in_c_bit_for_bit(self, block, form, dtype, side, width, wants):
        dense, ((c_operand, c_x), (p_operand, p_x)) = _recorded_setup(
            form, block, dtype, side, width, wants, seed=100
        )
        # A first product and backward fill the operand's kept order (each gathering
        # product's), as they do for the Python function; the C entry point makes every
        # product and backward after them.
        warm = _side_product(side, c_operand, c_x, scorch.matmul)
        warm.backward(torch.ones_like(warm))
        if wants in ("values", "both"):
            c_operand.grad = None
        c_x.grad = None
        before = _grad_served()
        made = _side_product(side, c_operand, c_x, scorch.matmul)
        assert _grad_served() - before == 1
        python = _side_product(side, p_operand, p_x, _python_matmul)
        assert _grad_served() - before == 1
        assert made.requires_grad and made.is_contiguous()
        assert torch.equal(made.detach(), python.detach())
        reference = (
            dense.double() @ c_x.detach().double()
            if side == "A @ x"
            else c_x.detach().double() @ dense.double()
        )
        assert torch.allclose(made.detach().double(), reference, atol=1e-4)
        upstream = torch.randn(
            made.shape, generator=torch.Generator().manual_seed(7), dtype=dtype
        )
        backwards = _backward_served()
        made.backward(upstream)
        assert _backward_served() - backwards == 1
        python.backward(upstream)
        assert _backward_served() - backwards == 1
        made_grads = _gradients(c_operand, c_x)
        python_grads = _gradients(p_operand, p_x)
        for got, expected in zip(made_grads, python_grads):
            assert (got is None) == (expected is None)
            if got is not None:
                assert torch.equal(got, expected)
        if wants in ("values", "both"):
            assert made_grads[0] is not None
        if wants in ("dense", "both"):
            assert made_grads[1] is not None

    @pytest.mark.parametrize("side", ["A @ x", "x @ A"])
    @pytest.mark.parametrize("form", ["bsr", "bsc"])
    def test_a_second_derivative_is_the_python_functions(self, form, side):
        dense, ((c_operand, c_x), (p_operand, p_x)) = _recorded_setup(
            form, (2, 2), torch.float64, side, 3, "both", seed=110
        )
        with torch.no_grad():
            _side_product(side, c_operand, c_x, scorch.matmul)
        results = []
        for operand, x, matmul in (
            (c_operand, c_x, scorch.matmul),
            (p_operand, p_x, _python_matmul),
        ):
            out = _side_product(side, operand, x, matmul)
            (gx,) = torch.autograd.grad(out.sin().sum(), x, create_graph=True)
            (ggx,) = torch.autograd.grad(gx.square().sum(), x)
            results.append((out.detach(), gx.detach(), ggx))
        for got, expected in zip(*results):
            assert torch.equal(got, expected)

    def test_a_dense_operand_written_before_the_backward_raises(self):
        _, ((operand, x), (p_operand, p_x)) = _recorded_setup(
            "bsr", (2, 2), torch.float64, "A @ x", 3, "both", seed=120
        )
        with torch.no_grad():
            scorch.matmul(operand, x)
        for matmul, op, dense in (
            (scorch.matmul, operand, x),
            (_python_matmul, p_operand, p_x),
        ):
            out = matmul(op, dense)
            with torch.no_grad():
                dense.mul_(2)
            with pytest.raises(RuntimeError, match="modified by an inplace operation"):
                out.sum().backward()

    def test_values_written_before_the_backward_raise(self):
        _, ((operand, x), (p_operand, p_x)) = _recorded_setup(
            "bsr", (2, 2), torch.float64, "A @ x", 3, "dense", seed=121
        )
        with torch.no_grad():
            scorch.matmul(operand, x)
        for matmul, op, dense in (
            (scorch.matmul, operand, x),
            (_python_matmul, p_operand, p_x),
        ):
            out = matmul(op, dense)
            op._storage._value.mul_(2)
            with pytest.raises(RuntimeError, match="modified by an inplace operation"):
                out.sum().backward()

    def test_the_graph_releases_the_operand(self):
        _, ((operand, x), _) = _recorded_setup(
            "bsr", (2, 2), torch.float64, "A @ x", 3, "values", seed=122
        )
        with torch.no_grad():
            scorch.matmul(operand, x)
        storage = weakref.ref(operand._storage)
        out = scorch.matmul(operand, x)
        out.sum().backward()
        out = scorch.matmul(operand, x)
        del operand, out
        gc.collect()
        assert storage() is None

    def test_other_recorded_products_go_to_the_python_function(self):
        import torch.autograd.forward_ad as fwad

        dense, ((operand, x), _) = _recorded_setup(
            "bsr", (2, 2), torch.float64, "A @ x", 3, "values", seed=123
        )
        with torch.no_grad():
            scorch.matmul(operand, x)
        before = _grad_served()
        # A dense operand that is not contiguous, a Parameter, one with a tangent.
        wide = torch.randn(3, dense.shape[1], dtype=torch.float64)
        assert torch.allclose(
            scorch.matmul(operand, wide.t()).detach(), dense @ wide.t()
        )
        parameter = torch.nn.Parameter(x.detach().clone())
        assert scorch.matmul(operand, parameter).requires_grad
        with fwad.dual_level():
            dual = fwad.make_dual(x.detach(), torch.ones_like(x))
            tangent = fwad.unpack_dual(scorch.matmul(operand, dual)).tangent
        assert torch.allclose(tangent, dense @ torch.ones_like(x))
        assert _grad_served() == before

    def test_with_plans_off_a_recorded_product_goes_to_the_python_function(self):
        from scorch._core import ops

        _, ((operand, x), _) = _recorded_setup(
            "bsr", (2, 2), torch.float64, "A @ x", 3, "values", seed=124
        )
        with torch.no_grad():
            scorch.matmul(operand, x)
        saved = ops._PLAN_ENABLED[0]
        ops._PLAN_ENABLED[0] = False
        try:
            before = _grad_served()
            assert scorch.matmul(operand, x).requires_grad
            assert _grad_served() == before
        finally:
            ops._PLAN_ENABLED[0] = saved

    @pytest.mark.parametrize("form", ["bsr", "bsc"])
    def test_a_backward_without_its_kept_order_is_the_python_functions(self, form):
        # A @ X for a BSR A gathers in its backward (A^T @ G reads A by columns), and
        # nothing has kept that order yet; for a BSC A, X @ A does the same.
        side = "A @ x" if form == "bsr" else "x @ A"
        _, ((operand, x), _) = _recorded_setup(
            form, (2, 2), torch.float64, side, 3, "both", seed=125
        )
        grads = []
        for _ in range(2):
            operand.grad = None
            x.grad = None
            backwards = _backward_served()
            out = _side_product(side, operand, x, scorch.matmul)
            out.backward(torch.ones_like(out))
            grads.append((_backward_served() - backwards, _gradients(operand, x)))
        # The first backward is the Python function's, which keeps the order; the second
        # is made in C, with the same gradients.
        assert [served for served, _ in grads] == [0, 1]
        for got, expected in zip(grads[1][1], grads[0][1]):
            assert torch.equal(got, expected)


def _with_negative_bit(t):
    """``t``'s values in a tensor with PyTorch's negative bit set: its memory holds -t."""
    view = torch._neg_view(t.neg())
    assert view.is_neg() and torch.equal(view, t)
    return view


class TestNegativeBit:
    """A tensor with PyTorch's negative bit holds its values negated and reads them through
    the bit. Each kernel entry resolves it (blocked_ops.cpp, as_stored), so a result is the
    one the same values without the bit give, bit for bit."""

    @staticmethod
    def _arrays(dtype, seed, block=(2, 2)):
        dense = _block_matrix(block, 4, 3, dtype, seed=seed)
        bsr = dense.to_sparse_bsr(block)
        return dense, bsr.crow_indices(), bsr.col_indices(), bsr.values()

    @pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
    @pytest.mark.parametrize(
        "binding,argument",
        [
            ("block_matmul", "B"),
            ("block_matmul", "values"),
            ("dense_block_matmul", "X"),
            ("dense_block_matmul", "values"),
            ("block_sum", "values_a"),
            ("block_sum", "values_b"),
            ("block_elementwise_product", "values_a"),
            ("block_elementwise_product", "values_b"),
            ("scaled_values", "values"),
            ("block_sample", "values"),
            ("block_sample", "D"),
            ("block_sddmm", "X"),
            ("block_sddmm", "Y"),
            ("block_to_dense", "values"),
        ],
    )
    def test_each_binding_reads_the_values_a_tensor_has(self, binding, argument, dtype):
        module, ceiling = blocked._kernels()
        dense, crow, col, values = self._arrays(dtype, 90)
        _, crow_b, col_b, values_b = self._arrays(dtype, 91)
        rows, cols = dense.shape
        g = torch.Generator().manual_seed(92)
        B = torch.randn(cols, 3, generator=g).to(dtype)
        X = torch.randn(5, rows, generator=g).to(dtype)
        D = torch.randn(rows, cols, generator=g).to(dtype)
        Xs = torch.randn(rows, 4, generator=g).to(dtype)
        Ys = torch.randn(cols, 4, generator=g).to(dtype)
        args = {
            "block_matmul": dict(
                compressed=crow,
                indices=col,
                values=values,
                rows=rows,
                cols=cols,
                by_columns=False,
                B=B,
                thread_ceiling=ceiling(),
            ),
            "dense_block_matmul": dict(
                X=X,
                compressed=crow,
                indices=col,
                values=values,
                rows=rows,
                cols=cols,
                by_columns=False,
                thread_ceiling=ceiling(),
            ),
            "block_sum": dict(
                compressed_a=crow,
                indices_a=col,
                values_a=values,
                compressed_b=crow_b,
                indices_b=col_b,
                values_b=values_b,
                alpha=1.0,
                beta=-2.0,
                extent=cols // 2,
                thread_ceiling=ceiling(),
            ),
            "block_elementwise_product": dict(
                compressed_a=crow,
                indices_a=col,
                values_a=values,
                compressed_b=crow_b,
                indices_b=col_b,
                values_b=values_b,
                extent=cols // 2,
                thread_ceiling=ceiling(),
            ),
            "scaled_values": dict(
                values=values.reshape(-1), c=3.0, op=0, thread_ceiling=ceiling()
            ),
            "block_sample": dict(
                compressed=crow,
                indices=col,
                values=values,
                rows=rows,
                cols=cols,
                by_columns=False,
                D=D,
                thread_ceiling=ceiling(),
            ),
            "block_sddmm": dict(
                compressed=crow,
                indices=col,
                count=col.numel(),
                br=2,
                bc=2,
                column_inner=False,
                by_columns=False,
                X=Xs,
                Y=Ys,
                thread_ceiling=ceiling(),
            ),
            "block_to_dense": dict(
                compressed=crow,
                indices=col,
                values=values,
                rows=rows,
                cols=cols,
                by_columns=False,
                thread_ceiling=ceiling(),
            ),
        }[binding]
        want = getattr(module, binding)(**args)
        args[argument] = _with_negative_bit(args[argument])
        got = getattr(module, binding)(**args)
        want = want if isinstance(want, tuple) else (want,)
        got = got if isinstance(got, tuple) else (got,)
        assert len(got) == len(want) > 0
        for g_part, w_part in zip(got, want):
            assert not g_part.is_neg()
            assert torch.equal(g_part, w_part)

    @pytest.mark.parametrize(
        "form", ["torch bsr", "torch bsc", "bsr", "bsc", "bsr column-major"]
    )
    @pytest.mark.parametrize(
        "case", ["A @ x", "A @ X", "X @ A", "x @ A", "A * D", "D * A", "A.T @ X"]
    )
    def test_products_with_an_operand_with_the_negative_bit(self, form, case):
        dense = _block_matrix((2, 2), 4, 4, torch.float64, seed=93)
        operand = _block_operand(form, dense, (2, 2))
        g = torch.Generator().manual_seed(94)
        x = torch.randn(8, generator=g, dtype=torch.float64)
        X = torch.randn(8, 3, generator=g, dtype=torch.float64)
        D = torch.randn(8, 8, generator=g, dtype=torch.float64)

        def run(x, X, D):
            if case == "A @ x":
                return scorch.matmul(operand, x)
            if case == "A @ X":
                return scorch.matmul(operand, X)
            if case == "X @ A":
                return scorch.matmul(X.t(), operand)
            if case == "x @ A":
                return scorch.matmul(x, operand)
            if case == "A.T @ X":
                return scorch.matmul(operand.t(), X)
            if isinstance(operand, torch.Tensor):
                pytest.skip("torch's own elementwise product with a dense tensor")
            return operand * D if case == "A * D" else D * operand

        def dense_of(r):
            if isinstance(r, STensor):
                return r.to_torch(layout=torch.strided)
            return r.to_dense() if r.layout is not torch.strided else r

        want = dense_of(run(x, X, D))
        got = dense_of(
            run(_with_negative_bit(x), _with_negative_bit(X), _with_negative_bit(D))
        )
        assert torch.equal(got, want)

    def test_an_upstream_gradient_with_the_negative_bit(self):
        """Both backwards: the first is the Python function's, the second is made in C
        (planned_matmul_blocked_grad), each reading the upstream gradient's values."""
        dense = _block_matrix((2, 2), 4, 4, torch.float64, seed=95)
        g = torch.Generator().manual_seed(96)
        X = torch.randn(8, 3, generator=g, dtype=torch.float64)
        upstream = torch.randn(8, 3, generator=g, dtype=torch.float64)
        grads = []
        for given in (upstream, _with_negative_bit(upstream)) * 2:
            operand = _block_operand("bsr", dense, (2, 2)).requires_grad_(True)
            scorch.matmul(operand, X).backward(given)
            grads.append(operand.grad.to_torch(layout=torch.strided))
        for got in grads[1:]:
            assert torch.equal(got, grads[0])
