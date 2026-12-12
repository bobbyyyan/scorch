"""A format or a level format as the argument of a call that torch.fx traces.

torch.fx used to record a ``TensorFormat`` argument as a call of the class with its
dataclass fields as keywords, which the class does not take, so a traced
``scorch.matmul(a, b, format=TensorFormat("ds"))`` failed when the graph ran. A format
now records one call of the constructor that rebuilds it (``__fx_create_arg__``;
format.py, "torch.fx and formats"), and ``scorch.fuse`` evaluates that call to read it.
"""

import copy
import pickle

import pytest
import torch
import torch._dynamo
import torch.fx

import scorch
from scorch import STensor, TensorFormat
from scorch._core.format import LevelFormat, LevelType
from scorch._core.trace import _folded, _symbolic_trace, analyze_fx_graph


def _operands():
    generator = torch.Generator().manual_seed(7)
    a = torch.rand(6, 9, generator=generator)
    a = a * (a < 0.4)
    b = torch.rand(9, 5, generator=generator)
    b = b * (b < 0.4)
    return a, b


def _dense(result):
    if isinstance(result, torch.Tensor):
        return result
    return result.to_torch(layout=torch.strided)


FORMATS = [
    TensorFormat("dd"),
    TensorFormat("ds"),
    TensorFormat("ss"),
    TensorFormat([LevelFormat("d"), LevelFormat("s", 32)]),
]


@pytest.mark.parametrize("tensor_format", FORMATS, ids=repr)
def test_a_traced_call_runs_with_the_format_it_was_given(tensor_format):
    a, b = _operands()

    def product(x, y):
        return scorch.matmul(x, y, format=tensor_format)

    graph = torch.fx.symbolic_trace(product)
    (call,) = [
        node
        for node in graph.graph.nodes
        if node.op == "call_function" and node.target is scorch.matmul
    ]
    built = call.kwargs["format"]
    assert isinstance(built, torch.fx.Node) and built.target is TensorFormat
    assert _folded(built) == tensor_format
    traced = graph(STensor.from_torch(a.to_sparse_csr()), b)
    direct = scorch.matmul(
        STensor.from_torch(a.to_sparse_csr()), b, format=tensor_format
    )
    torch.testing.assert_close(_dense(traced), _dense(direct))
    torch.testing.assert_close(_dense(traced), a @ b)
    if isinstance(direct, STensor):
        assert traced.format == direct.format


def test_the_traced_module_pickles_and_copies():
    a, b = _operands()
    tensor_format = TensorFormat([LevelFormat("d"), LevelFormat("s", 32)])

    def product(x, y):
        return scorch.matmul(x, y, format=tensor_format)

    graph = torch.fx.symbolic_trace(product)
    for again in (pickle.loads(pickle.dumps(graph)), copy.deepcopy(graph)):
        result = again(STensor.from_torch(a.to_sparse_csr()), b)
        torch.testing.assert_close(_dense(result), a @ b)


class _FormatSubclass(TensorFormat):
    pass


@pytest.mark.parametrize(
    "value",
    [
        TensorFormat(),
        TensorFormat("ds"),
        TensorFormat("sdso"),
        TensorFormat([LevelFormat("s", 16), LevelFormat(LevelType.DENSE)]),
        LevelFormat("s"),
        LevelFormat("o", 64),
        _FormatSubclass("ds"),
    ],
    ids=repr,
)
def test_the_recorded_call_rebuilds_an_equal_exact_value(value):
    tracer = torch.fx.Tracer()
    tracer.graph = torch.fx.Graph()
    tracer.graph.output(tracer.create_arg(value))
    rebuilt = torch.fx.GraphModule(torch.nn.Module(), tracer.graph)()
    # A subclass is rebuilt as the exact value it holds, as owned_format makes it.
    if type(value) is _FormatSubclass:
        exact = TensorFormat(value.get_level_formats())
    else:
        exact = value
    assert type(rebuilt) is type(exact)
    assert rebuilt == exact
    if isinstance(value, TensorFormat):
        assert [level.bit_width for level in rebuilt.get_level_formats()] == [
            level.bit_width for level in value.get_level_formats()
        ]


def test_fuse_reads_a_format_object():
    torch.manual_seed(3)
    dense = torch.rand(64, 64) * (torch.rand(64, 64) < 0.1)
    adjacency = STensor.from_csr(dense.to_sparse_csr(), "A")
    x = torch.rand(64, 16)
    bias = torch.rand(16)
    dd = TensorFormat("dd")

    def layer(adjacency, x, bias):
        h = scorch.matmul(adjacency, x, format=dd)
        return torch.relu(h + bias)

    spec = analyze_fx_graph(_symbolic_trace(layer).graph, (adjacency, x, bias))
    assert spec.matmul_kwargs == {"format": dd}
    assert [op.kind for op in spec.post_ops.ops] == ["add", "relu"]
    result = scorch.fuse(layer)(adjacency, x, bias)
    torch.testing.assert_close(result, torch.relu(dense @ x + bias))


def test_torch_compile_takes_a_format_object():
    # TorchDynamo traces into Scorch's Python code, which reads the format's fields;
    # the formats must stay ordinary objects for it (format.py, "torch.fx and formats").
    a, b = _operands()
    operand = STensor.from_torch(a.to_sparse_csr())
    for tensor_format in (TensorFormat("dd"), TensorFormat("ds")):

        def product(x, y):
            return scorch.matmul(x, y, format=tensor_format)

        torch._dynamo.reset()
        result = torch.compile(product, backend="eager")(operand, b)
        torch.testing.assert_close(_dense(result), a @ b)
    torch._dynamo.reset()
