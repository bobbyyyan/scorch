"""A caller's tensor and workspace names cannot capture the names generated code uses.

A generated kernel's function reads its arguments through csrc/kernel_runtime.h's helpers
(``scorch_input_shape``, ``scorch_array_empty``, ...) and its one parameter, and it
declares locals named after the caller's tensors (``<name>_shape``, ``<name>_val``) and
workspaces (``<name>`` itself). Two rules keep the two sets apart, so that no legal CIN
name changes what a generated name refers to (variable capture):

* every helper and the result array type are named from the global namespace
  (``::scorch_input_shape``, ``::scorch_array``), which no local can hide;
* the parameter has an LLIR name that is not an identifier (``llir.KERNEL_CALL``), and
  codegen spells it with the first of ``scorch_call``, ``scorch_call_1``, ... that no
  other word of the rendered function and no macro of the kernel's translation unit is
  (``codegen._spell_kernel_call``).

The caller's names stay the caller's: the interface table and the messages name the
tensors as the caller did.

Two programs run through every lowering that accepts them: a dense vector
copy whose input is named ``scorch_input`` (both compilers, both register-blocking
settings), and SpGEMM whose workspace takes a generated name (the shipped compiler;
LoopIR refuses a ``Where`` with a structured code).

Two more ways a legal name can change what generated code means:

* a name the generated code declares is a macro where the kernel's code begins (one of
  csrc/kernel_abi.h's ``SCORCH_KERNEL_*``, or the C library's ``EOF``): codegen asks the
  kernel's compiler which macros there are (``utils.kernel_macro_names``) and undefines
  each such name for the function's body;
* two of the caller's names give one generated name (an index ``data1_size`` over a
  tensor ``data``, whose extent is ``data1_size``): the loop variable would hide the
  extent and the kernel would compute a wrong result, so codegen refuses a declaration
  that hides another (``generated_name_collision``), as LoopIR does.

Each is tested by renaming alone: the same program, operands and result, with one name
changed, through every lowering that accepts it.
"""

from __future__ import annotations

import pathlib
import re

import pytest
import torch

import scorch
from scorch import STensor
from scorch._core.compiler import llir
from scorch._core.compiler.cin import (
    ForAll,
    IndexVar,
    Operation,
    TensorAssign,
    TensorVar,
    Where,
    Workspace,
)
from scorch._core.compiler.cin_lowerer import CINLowerer
from scorch._core.compiler.codegen import (
    KERNEL_CALL_IDENTIFIER,
    KERNEL_INTERFACE_HEADING,
    LLIRLowerer,
    _KERNEL_CALL_SENTINEL,
    _spell_kernel_call,
    generated_name_conflicts,
    generated_names,
)
from scorch._core.compiler.compile_options import CompileOptions
from scorch._core.compiler.diagnostics import CodegenError
from scorch._core.compiler.loopir.pipeline import execute_cin_via_loopir
from scorch.exceptions import ScorchTypeError, defect_code
from scorch._core.ops import lower_and_exec_cin

# Names a caller may give that, before the two rules, named something the generated code
# also uses: a helper's prefix (``scorch_input`` makes ``scorch_input_shape``), the
# parameter, the result array type, and helpers themselves.
_INPUT_NAMES = (
    "scorch_input",
    "scorch_result",
    "scorch_extra",
    "scorch_call",
    "scorch_array",
)
_WORKSPACE_NAMES = (
    "scorch_call",
    "scorch_call_1",
    "scorch_array",
    "scorch_array_empty",
    "scorch_result_assign",
    "scorch_input_level",
)


def _kernel_library(timing: scorch.KernelTiming) -> pathlib.Path:
    """The library of the last generated kernel a timed block ran: the call's own, after
    any kernel that converted its operands."""

    paths = [record.path for record in timing.records if record.kind == "generated"]
    assert paths, timing.records
    return pathlib.Path(paths[-1])


def _kernel_source(timing: scorch.KernelTiming) -> str:
    return (_kernel_library(timing).parent / "main.cpp").read_text()


def _vector_copy(name: str):
    i = IndexVar("i")
    source = TensorVar(name, fmt="d", dtype=torch.float32)
    out = TensorVar("out", fmt="d", dtype=torch.float32)
    return ForAll(i, TensorAssign(out[i], source[i]))


@pytest.mark.parametrize("name", _INPUT_NAMES)
def test_an_input_named_like_generated_code_is_copied_by_the_shipped_compiler(
    name: str,
) -> None:
    values = torch.tensor([1.0, -2.0, 3.5])
    result = lower_and_exec_cin(_vector_copy(name), [3], STensor.from_torch(values))
    assert torch.equal(result.to_torch(layout=torch.strided), values)


@pytest.mark.parametrize("regblock_enabled", (False, True))
@pytest.mark.parametrize("name", _INPUT_NAMES)
def test_an_input_named_like_generated_code_is_copied_by_loopir(
    name: str, regblock_enabled: bool
) -> None:
    values = torch.tensor([1.0, -2.0, 3.5])
    options = CompileOptions.from_environment().with_regblock_enabled(regblock_enabled)
    result, _ = execute_cin_via_loopir(
        _vector_copy(name), [3], STensor.from_torch(values), compile_options=options
    )
    assert torch.equal(result.to_torch(layout=torch.strided), values)


def test_the_caller_names_the_tensor_in_the_interface_and_in_messages() -> None:
    function = CINLowerer().lower_IndexStmt(_vector_copy("scorch_input"))
    assert [tensor.name for tensor in function.interface.inputs] == ["scorch_input"]
    cpp = LLIRLowerer().lower_llir(function)
    assert '{"scorch_input", SCORCH_KERNEL_FLOAT32,' in cpp
    # The locals take the caller's name; the helpers they read through are global.
    assert "scorch_input_shape = ::scorch_input_shape(scorch_call, 0, 1);" in cpp

    # A wrong argument is refused in the caller's terms.
    with pytest.raises(RuntimeError, match="scorch_input"):
        _refused_copy()


def _refused_copy() -> None:
    """Run the copy's kernel on an input of the wrong length, so scorch_ops refuses it
    against the interface table, which names the input."""

    from scorch._core import utils

    function = CINLowerer().lower_IndexStmt(_vector_copy("scorch_input"))
    source = utils.jit_preamble_text() + "\n" + LLIRLowerer().lower_llir(function)
    kernel = utils._load_kernel(
        "names_refused_copy",
        [source],
        ["evaluate"],
        list(utils._resolve_compile_options(None).build.extra_cflags),
        list(utils._resolve_compile_options(None).build.extra_ldflags),
    )
    values = STensor.from_torch(torch.tensor([1.0, 2.0]))
    kernel.evaluate([3], [3], values.index.mode_indices, values.values)


def _spgemm_k_outer(workspace_name: str):
    """A(i,j) = sum_k B(i,k) C(k,j) with B read column by column (k outer), so the
    workspace is a top-level 2-D array named ``workspace_name``."""

    i, j, k = IndexVar("i"), IndexVar("j"), IndexVar("k")
    a = TensorVar("A", fmt="ds", dtype=torch.float32)
    b = TensorVar("B", fmt="ds", dtype=torch.float32, mode_order=[1, 0])
    c = TensorVar("C", fmt="ds", dtype=torch.float32)
    w = Workspace(workspace_name, dim=2, dtype=torch.float32)
    return Where(
        producer=ForAll(
            k,
            ForAll(
                i,
                ForAll(j, TensorAssign(w[i, j], b[i, k] * c[k, j], op=Operation.ADD)),
            ),
        ),
        consumer=ForAll(i, ForAll(j, TensorAssign(a[i, j], w[i, j], op=Operation.ADD))),
    )


def _spgemm_row_wise(workspace_name: str):
    """Gustavson's form: one row's workspace inside the row loop."""

    i, j, k = IndexVar("i"), IndexVar("j"), IndexVar("k")
    a = TensorVar("A", fmt="ds", dtype=torch.float32)
    b = TensorVar("B", fmt="ds", dtype=torch.float32)
    c = TensorVar("C", fmt="ds", dtype=torch.float32)
    w = Workspace(workspace_name, dim=1, dtype=torch.float32)
    return ForAll(
        i,
        Where(
            producer=ForAll(
                k, ForAll(j, TensorAssign(w[j], b[i, k] * c[k, j], op=Operation.ADD))
            ),
            consumer=ForAll(j, TensorAssign(a[i, j], w[j])),
        ),
    )


def _spgemm_operands(b_mode_order):
    generator = torch.Generator().manual_seed(7)
    b = (torch.rand(5, 6, generator=generator) < 0.4) * torch.rand(
        5, 6, generator=generator
    )
    c = (torch.rand(6, 4, generator=generator) < 0.4) * torch.rand(
        6, 4, generator=generator
    )
    operands = [
        STensor.from_torch(b, "B", b_mode_order).to_sparse("ds"),
        STensor.from_torch(c).to_sparse("ds"),
    ]
    return operands, (b.double() @ c.double())


@pytest.mark.parametrize("name", _WORKSPACE_NAMES)
@pytest.mark.parametrize(
    "program, b_mode_order",
    ((_spgemm_k_outer, [1, 0]), (_spgemm_row_wise, [0, 1])),
    ids=("k_outer", "row_wise"),
)
def test_a_workspace_named_like_generated_code_is_lowered_by_the_shipped_compiler(
    program, b_mode_order, name: str
) -> None:
    operands, reference = _spgemm_operands(b_mode_order)
    result = lower_and_exec_cin(program(name), [5, 4], *operands)
    dense = result.to_torch(layout=torch.strided)
    dense = dense.to_dense() if dense.is_sparse else dense
    torch.testing.assert_close(dense.double(), reference, rtol=1e-6, atol=1e-7)


def test_a_workspace_named_scorch_call_moves_the_parameter_spelling() -> None:
    """The k-outer program declares a local ``scorch_call``; the parameter takes the next
    spelling, everywhere it is read, and the local keeps the caller's name."""

    function = CINLowerer().lower_IndexStmt(_spgemm_k_outer("scorch_call"))
    cpp = LLIRLowerer().lower_llir(function)
    body = cpp[: cpp.index("SCORCH_KERNEL_EXPORT")]
    assert "evaluate(const ScorchKernelCall* scorch_call_1)" in body
    assert "::scorch_result_shape(scorch_call_1, 2)" in body
    assert "::scorch_result_shape(scorch_call," not in body
    assert " scorch_call[" in body or " scorch_call(" in body or "scorch_call." in body


def test_loopir_refuses_the_workspace_program_with_a_structured_code() -> None:
    operands, _ = _spgemm_operands([1, 0])
    with pytest.raises(Exception) as refused:
        execute_cin_via_loopir(_spgemm_k_outer("scorch_call"), [5, 4], *operands)
    assert defect_code(refused.value) == "unsupported_statement"


@pytest.mark.parametrize(
    "words, spelling",
    (
        ((), "scorch_call"),
        (("scorch_call",), "scorch_call_1"),
        (("scorch_call", "scorch_call_1"), "scorch_call_2"),
        (("scorch_call_1",), "scorch_call"),
        # Only whole words conflict: a longer identifier or a string's word does not.
        (("my_scorch_call", "scorch_callx"), "scorch_call"),
        (('"scorch_call"',), "scorch_call_1"),
        (("// scorch_call",), "scorch_call_1"),
    ),
)
def test_the_parameter_takes_the_first_spelling_no_word_of_the_function_is(
    words, spelling: str
) -> None:
    text = (
        f"void evaluate(const ScorchKernelCall* {_KERNEL_CALL_SENTINEL}) {{\n"
        + "".join(f"  {word};\n" for word in words)
        + f"  f({_KERNEL_CALL_SENTINEL});\n}}"
    )
    spelled, chosen = _spell_kernel_call(text, frozenset())
    assert chosen == spelling
    assert _KERNEL_CALL_SENTINEL not in spelled
    assert f"const ScorchKernelCall* {spelling})" in spelled
    assert f"  f({spelling});" in spelled
    assert KERNEL_CALL_IDENTIFIER == "scorch_call"


def test_the_parameter_takes_no_spelling_the_translation_unit_defines_as_a_macro() -> (
    None
):
    """The kernel's preamble may define ``scorch_call`` as a macro (a tuning header the
    build includes): the parameter takes the first spelling that is neither a word of
    the function nor a macro (``occupied``)."""

    text = (
        f"void evaluate(const ScorchKernelCall* {_KERNEL_CALL_SENTINEL}) {{\n"
        f"  f({_KERNEL_CALL_SENTINEL});\n}}"
    )
    spelled, chosen = _spell_kernel_call(
        text, frozenset({"scorch_call", "scorch_call_1"})
    )
    assert chosen == "scorch_call_2"
    assert "const ScorchKernelCall* scorch_call_2)" in spelled


def test_a_raw_statement_is_emitted_verbatim_but_for_the_parameter() -> None:
    """``llir.RawStmt`` text is the C++ as written: a quoted string that holds the
    parameter's LLIR name, or begins with it, is not read as the parameter. Only the
    character no C++ text holds (``llir.RAW_KERNEL_CALL``) is."""

    quoted = (
        'const char* label = "@scorch_callback";',
        'const char* other = "@scorch_call";',
        "// @scorch_call in a comment",
    )
    for code in quoted:
        assert LLIRLowerer().lower_llir(
            llir.RawStmt(code=code, add_semicolon=False)
        ) == (code)

    function = CINLowerer().lower_IndexStmt(_vector_copy("x"))
    function.body = list(function.body) + [
        llir.RawStmt(code=code, add_semicolon=False) for code in quoted
    ]
    cpp = LLIRLowerer().lower_llir(function)
    for code in quoted:
        assert code in cpp
    # The texts hold the word scorch_call, so the parameter takes the next spelling
    # (_spell_kernel_call counts every word, quoted ones included).
    assert "evaluate(const ScorchKernelCall* scorch_call_1)" in cpp


def test_a_raw_statement_uses_the_parameter_by_its_spelling() -> None:
    """The text marks the parameter with ``llir.RAW_KERNEL_CALL``, and codegen writes the
    spelling of the function it is rendered in: the next one when a local takes
    ``scorch_call``."""

    function = CINLowerer().lower_IndexStmt(_vector_copy("x"))
    function.body = list(function.body) + [
        llir.RawStmt(
            code="int64_t scorch_call = 0;\n(void)scorch_call;", add_semicolon=False
        ),
        llir.RawStmt(
            code=f"(void)::scorch_result_shape({llir.RAW_KERNEL_CALL}, 1);",
            add_semicolon=False,
        ),
    ]
    cpp = LLIRLowerer().lower_llir(function)
    assert "(void)::scorch_result_shape(scorch_call_1, 1);" in cpp
    assert "evaluate(const ScorchKernelCall* scorch_call_1)" in cpp
    assert llir.RAW_KERNEL_CALL not in cpp


@pytest.mark.parametrize("workspace_ctype", ("int", "long long"))
def test_the_raw_value_allocation_names_the_parameter_past_a_conflicting_local(
    workspace_ctype: str,
) -> None:
    """The one raw statement the compiler writes with the parameter in it, the value
    array of a compressed result whose workspace C type is not the result's own
    (``compressed_where_openmp_pass._legacy_value_allocation``), rendered in a function
    that declares a local ``scorch_call``: the allocation passes the parameter."""

    from scorch._core.compiler.compressed_where_openmp_pass import (
        CompressedWhereOpenMPContext,
        _legacy_value_allocation,
    )
    from scorch._core.compiler.identity import SymbolId
    from tests.test_scorch.test_compressed_where_openmp_pass import _result_assembler

    context = CompressedWhereOpenMPContext(
        result_name="Result",
        result_id=SymbolId(1),
        compressed_levels=(1,),
        result_assembler=_result_assembler(dtype=torch.int32),
        workspace_name="scorch_call",
        workspace_ctype=workspace_ctype,
    )
    allocation = _legacy_value_allocation(context)
    function = CINLowerer().lower_IndexStmt(_vector_copy("x"))
    function.body = list(function.body) + [
        llir.RawStmt(code="int64_t _total1 = 0;", add_semicolon=False),
        llir.RawStmt(code="float scorch_call[1] = {0};", add_semicolon=False),
        allocation,
    ]
    cpp = LLIRLowerer().lower_llir(function)
    assert (
        f"::scorch_array Result_values_array = ::scorch_array_empty<{workspace_ctype}>"
        "(scorch_call_1, (int64_t)_total1);"
    ) in cpp
    assert "evaluate(const ScorchKernelCall* scorch_call_1)" in cpp


@pytest.mark.parametrize(
    "var",
    (
        llir.Var(llir.KERNEL_CALL, llir.DataType.INT64),
        llir.Var("scorch_call", llir.DataType.CONST_PTR_SCORCH_KERNEL_CALL),
    ),
    ids=("parameter_name_other_type", "parameter_type_other_name"),
)
def test_only_the_parameter_has_its_name_and_its_type(var: llir.Var) -> None:
    with pytest.raises(CodegenError) as refused:
        LLIRLowerer().lower_llir(llir.FunctionCallStmt(name="use", args=[var]))
    assert defect_code(refused.value) == "invalid_llir_value"


# --- Macros and generated names ---------------------------------------------------

# Macros of the kernel's preamble on every host: csrc/kernel_abi.h's, kernel_runtime.h's,
# kernel_support.h's include guard, and the C library's.
_MACRO_NAMES = (
    "SCORCH_KERNEL_ABI_VERSION",
    "SCORCH_KERNEL_EXPORT",
    "SCORCH_KERNEL_BODY",
    "SCORCH_KERNEL_RUNTIME",
    "SCORCH_KERNEL_SUPPORT_H",
    "EOF",
    "NULL",
    "INT64_MAX",
)


def _copy_2d(source_name: str, outer: str, inner: str):
    i, j = IndexVar(outer), IndexVar(inner)
    source = TensorVar(source_name, fmt="dd", dtype=torch.float64)
    out = TensorVar("out", fmt="dd", dtype=torch.float64)
    return ForAll(i, ForAll(j, TensorAssign(out[i, j], source[i, j])))


def _csr_times_vector(matrix_name: str, outer: str, inner: str):
    i, j = IndexVar(outer), IndexVar(inner)
    a = TensorVar(matrix_name, fmt="ds", dtype=torch.float64)
    x = TensorVar("x", fmt="d", dtype=torch.float64)
    y = TensorVar("y", fmt="d", dtype=torch.float64)
    return ForAll(i, ForAll(j, TensorAssign(y[i], a[i, j] * x[j], op=Operation.ADD)))


def _copy_operands():
    dense = torch.arange(1.0, 13.0, dtype=torch.float64).reshape(3, 4) - 6.0
    return [3, 4], [STensor.from_torch(dense)], dense


def _csr_operands():
    generator = torch.Generator().manual_seed(3)
    matrix = torch.randn(5, 7, generator=generator, dtype=torch.float64)
    matrix = matrix * (torch.rand(5, 7, generator=generator) < 0.5)
    vector = torch.randn(7, generator=generator, dtype=torch.float64)
    operands = [STensor.from_torch(matrix).to_sparse("ds"), STensor.from_torch(vector)]
    return [5], operands, matrix @ vector


_PROGRAMS = {
    "dense_copy": (_copy_2d, "src", _copy_operands),
    "csr_times_vector": (_csr_times_vector, "A", _csr_operands),
}


def _every_lowering(statement, shape, operands):
    """The result of each lowering, or its structured refusal code."""

    results = {}
    try:
        results["shipped"] = lower_and_exec_cin(statement, shape, *operands).to_torch(layout=torch.strided)
    except Exception as error:
        results["shipped"] = defect_code(error) or repr(error)
    for regblock_enabled in (False, True):
        options = CompileOptions.from_environment().with_regblock_enabled(
            regblock_enabled
        )
        try:
            result, _ = execute_cin_via_loopir(
                statement, shape, *operands, compile_options=options
            )
            results[f"loopir_regblock_{regblock_enabled}"] = result.to_torch(layout=torch.strided)
        except Exception as error:
            results[f"loopir_regblock_{regblock_enabled}"] = defect_code(error) or repr(
                error
            )
    return results


def test_the_macro_names_are_macros_of_the_kernel_preamble() -> None:
    from scorch._core import utils

    macros = utils.kernel_macro_names(utils._resolve_compile_options(None).build)
    assert set(_MACRO_NAMES) <= macros
    assert "x" not in macros and "out" not in macros


@pytest.mark.parametrize("role", ("tensor", "outer_index", "inner_index"))
@pytest.mark.parametrize("name", _MACRO_NAMES)
@pytest.mark.parametrize("program", sorted(_PROGRAMS))
def test_a_name_that_is_a_macro_gives_the_same_result_in_every_lowering(
    program: str, name: str, role: str
) -> None:
    build, tensor, operands_of = _PROGRAMS[program]
    shape, operands, reference = operands_of()
    names = {"tensor": tensor, "outer_index": "i", "inner_index": "j"}
    plain = _every_lowering(build(names["tensor"], "i", "j"), shape, operands)
    names[role] = name
    renamed = _every_lowering(
        build(names["tensor"], names["outer_index"], names["inner_index"]),
        shape,
        operands,
    )
    for lowering, result in plain.items():
        assert isinstance(result, torch.Tensor), (lowering, result)
        torch.testing.assert_close(result, reference, rtol=1e-12, atol=1e-12)
        # Renaming alone: the same values, bit for bit.
        assert isinstance(renamed[lowering], torch.Tensor), (
            lowering,
            renamed[lowering],
        )
        assert torch.equal(renamed[lowering], result), lowering


def test_the_macros_of_a_packaged_header_are_in_the_inventory() -> None:
    """A kernel that names a type of a packaged header has that header's text ahead of
    its function, so its macros are the kernel's too."""

    from scorch._core import utils

    build = utils._resolve_compile_options(None).build
    assert "SCORCH_WORKSPACE_POOL_H" not in utils.kernel_macro_names(build)
    assert "SCORCH_WORKSPACE_POOL_H" in utils.kernel_macro_names(
        build, ("workspace_pool.h",)
    )


def test_the_macro_inventory_follows_the_headers_the_preprocessor_read(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A header the preamble includes changes. The names kept in the process stay until
    the build snapshots are cleared, which asks the compiler again
    (test_kernel_macro_inventory covers the disk entry)."""

    import dataclasses

    from scorch._core import utils
    from scorch._core.compiler import compile_options

    header = tmp_path / "probe.h"
    header.write_text("#define SCORCH_TEST_PROBE_FIRST 1\n")
    build = dataclasses.replace(
        utils._resolve_compile_options(None).build,
        preamble_source=f'#include "{header}"\n',
    )
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "extensions"))
    compile_options.clear_build_snapshot_cache()
    first = utils.kernel_macro_names(build)
    assert "SCORCH_TEST_PROBE_FIRST" in first

    header.write_text("#define SCORCH_TEST_PROBE_SECOND 22\n")
    assert utils.kernel_macro_names(build) == first
    compile_options.clear_build_snapshot_cache()
    second = utils.kernel_macro_names(build)
    assert "SCORCH_TEST_PROBE_SECOND" in second
    assert "SCORCH_TEST_PROBE_FIRST" not in second

    compile_options.clear_build_snapshot_cache()


_GUARD_LINE = re.compile(
    r'^(?:#pragma (?:push|pop)_macro\("[^"]*"\)|#undef \S+)\n', re.MULTILINE
)


def _without_guards(cpp: str) -> str:
    """A kernel's source without the lines that undefine its names as macros around
    its function, its declarator and its interface (``_macro_guarded``,
    ``_with_fixed_declarator``), the declarator's brace back on its line."""

    return _GUARD_LINE.sub("", cpp).replace(")\n{\n", ") {\n", 1)


def test_a_variable_named_like_a_macro_is_renamed_with_its_reads() -> None:
    plain = LLIRLowerer().lower_llir(
        CINLowerer().lower_IndexStmt(_copy_2d("src", "i", "j"))
    )
    cpp = LLIRLowerer().lower_llir(
        CINLowerer().lower_IndexStmt(_copy_2d("src", "EOF", "SCORCH_KERNEL_BODY"))
    )
    function, _, table = _without_guards(cpp).partition(KERNEL_INTERFACE_HEADING)
    plain_function, _, plain_table = _without_guards(plain).partition(
        KERNEL_INTERFACE_HEADING
    )
    # The renamed variables, not the macros, are undefined around the function.
    assert "#undef EOF_1\n" in cpp and "#undef EOF\n" not in cpp
    # The function is the plain program's, with the two indices renamed in every
    # declaration and read; its linkage keeps the macro.
    assert function == re.sub(
        r"\bj\b", "SCORCH_KERNEL_BODY_1", re.sub(r"\bi\b", "EOF_1", plain_function)
    )
    assert len(re.findall(r"\bSCORCH_KERNEL_BODY\b", function)) == 1
    # The interface table names the caller's indices, in strings.
    assert table == plain_table.replace('"i"', '"EOF"').replace(
        '"j"', '"SCORCH_KERNEL_BODY"'
    )


def test_a_function_argument_named_like_a_macro_is_renamed() -> None:
    function = llir.Function(
        name="first_of",
        args=[llir.Var("EOF", llir.DataType.INT64)],
        body=[
            llir.VarInit(
                llir.Var("copy", llir.DataType.INT64),
                llir.Var("EOF", llir.DataType.INT64),
            )
        ],
        return_type=llir.DataType.VOID,
    )
    cpp = LLIRLowerer().lower_llir(function)
    assert not re.search(r"\bEOF\b", cpp), cpp
    assert "first_of(int64_t EOF_1)" in cpp and "copy = EOF_1;" in cpp


def test_a_fixed_array_named_like_a_macro_is_renamed_with_its_reads() -> None:
    """A fixed-size array (``llir.FixedStackArrayDecl``, a frozen statement) is renamed
    by a new statement, with its reads."""

    array = llir.FixedStackArrayDecl(
        name="EOF",
        element_type=llir.DataType.FLOAT32,
        extent=llir.Literal(4, llir.DataType.INT64),
        initializer=llir.Array((), llir.DataType.FLOAT32),
    )
    read = llir.VarInit(
        llir.Var("first", llir.DataType.FLOAT32),
        llir.ArrayAccess(
            llir.Var("EOF", llir.DataType.FLOAT32), llir.Literal(0, llir.DataType.INT64)
        ),
    )
    function = llir.Function(
        name="evaluate", args=[], body=[array, read], return_type=llir.DataType.VOID
    )
    cpp = LLIRLowerer().lower_llir(function)
    assert not re.search(r"\bEOF\b", cpp), cpp
    assert "EOF_1[4]" in cpp and "EOF_1[0]" in cpp
    # The function's own statement is left as it was.
    assert function.body[0] is array and array.name == "EOF"


def test_a_macro_name_declared_in_one_block_is_the_macro_in_another() -> None:
    """A variable named like a macro is renamed where it is declared and where its
    declaration is in scope; a read of the name where no declaration of it is in scope
    means the macro, and keeps its name."""

    def block(statement):
        return llir.IfThenElse(
            cond=llir.Literal(True, llir.DataType.BOOL), then_body=[statement]
        )

    declares = llir.VarInit(
        llir.Var("INT64_MAX", llir.DataType.INT64),
        llir.Literal(0, llir.DataType.INT64),
    )
    reads = llir.VarInit(
        llir.Var("limit", llir.DataType.INT64),
        llir.Var("INT64_MAX", llir.DataType.INT64),
    )
    alone = llir.Function(
        name="evaluate",
        args=[],
        body=[block(declares)],
        return_type=llir.DataType.VOID,
    )
    assert "INT64_MAX_1" in LLIRLowerer().lower_llir(alone)
    both = llir.Function(
        name="evaluate",
        args=[],
        body=[block(declares), block(reads)],
        return_type=llir.DataType.VOID,
    )
    cpp = LLIRLowerer().lower_llir(both)
    # The declaration and its own reads are renamed; the read in the other block,
    # where no declaration of the name is in scope, is the macro and keeps it.
    assert "int64_t INT64_MAX_1 = 0;" in cpp
    assert "int64_t limit = INT64_MAX;" in cpp


def test_a_function_renders_where_the_compiler_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without the build's compiler a function still renders: the compiler that builds
    the source later has macros nobody can list here, so every name the function
    declares is undefined as a macro for the function's length."""

    from scorch._core.compiler import compile_options

    function = llir.Function(name="f", args=[], body=[], return_type=llir.DataType.VOID)
    kernel = CINLowerer().lower_IndexStmt(_copy_2d("src", "EOF", "j"))
    monkeypatch.setenv("CXX", "/nonexistent/scorch-test-compiler")
    compile_options.clear_build_snapshot_cache()
    try:
        assert LLIRLowerer().lower_llir(function) == "void f() {\n\n}"
        cpp = LLIRLowerer().lower_llir(kernel)
        opening = cpp.index('#pragma push_macro("EOF")\n#undef EOF\n')
        assert (
            opening
            < cpp.index("SCORCH_KERNEL_BODY")
            < cpp.index('#pragma pop_macro("EOF")')
        )
    finally:
        monkeypatch.undo()
        compile_options.clear_build_snapshot_cache()


# A name that equals one lowering derives from another of the program's names: the
# extent of a tensor's level (<tensor><level>_size), and a CSR matrix's position
# variable (p<tensor><level>).
_COLLIDING = (
    ("dense_copy", "data", "outer_index", "data0_size"),
    ("dense_copy", "data", "inner_index", "data1_size"),
    ("dense_copy", "data", "outer_index", "out0_size"),
    ("csr_times_vector", "M", "inner_index", "pM1"),
    ("csr_times_vector", "M", "outer_index", "M0_size"),
)


@pytest.mark.parametrize(
    "program, tensor, role, name",
    _COLLIDING,
    ids=[f"{program}_{name}" for program, _, _, name in _COLLIDING],
)
def test_a_name_lowering_also_derives_gives_the_plain_result(
    program: str, tensor: str, role: str, name: str
) -> None:
    """The shipped compiler used to build these as written: the inner index
    ``data1_size`` made the copy's inner loop ``for (data1_size = 0; data1_size <
    data1_size; ...)``, which runs no iteration, and the result was all zeros. It now
    lowers them again with its indices renamed and computes the plain program's
    result, bit for bit; ``out0_size`` hid only an extent no loop read, and runs as
    before. The new compiler refuses each with a structured code."""

    build, _, operands_of = _PROGRAMS[program]
    shape, operands, reference = operands_of()
    names = {"outer_index": "i", "inner_index": "j"}
    control = _every_lowering(build(tensor, "i", "j"), shape, operands)
    for lowering, result in control.items():
        assert isinstance(result, torch.Tensor), (lowering, result)
        torch.testing.assert_close(result, reference, rtol=1e-12, atol=1e-12)
    names[role] = name
    outcome = _every_lowering(
        build(tensor, names["outer_index"], names["inner_index"]), shape, operands
    )
    assert isinstance(outcome["shipped"], torch.Tensor), outcome["shipped"]
    assert torch.equal(outcome["shipped"], control["shipped"])
    assert {
        lowering: result
        for lowering, result in outcome.items()
        if lowering != "shipped"
    } == {
        lowering: "generated_name_collision"
        for lowering in control
        if lowering != "shipped"
    }


def _scatter_product(row: str, column: str, workspace: str = "w"):
    """C = A B for a 7x6 CSR A and a 6x5 CSR B, row by row through a sparse workspace
    scattered into the dense C: the program whose rows the atomic work-sharing loop
    runs and whose kernel keeps a pool of workspaces (workspace_pool.h)."""

    i, j, k = IndexVar(row), IndexVar(column), IndexVar("k")
    c = TensorVar("C", fmt="dd", shape=(7, 5), dtype=torch.float64)
    a = TensorVar("A", fmt="ds", shape=(7, 6), dtype=torch.float64)
    b = TensorVar("B", fmt="ds", shape=(6, 5), dtype=torch.float64)
    w = Workspace(name=workspace, dim=1, dtype=torch.float64, dense=False)
    return ForAll(
        i,
        Where(
            producer=ForAll(
                k, ForAll(j, TensorAssign(w[j], a[i, k] * b[k, j], op=Operation.ADD))
            ),
            consumer=ForAll(j, TensorAssign(c[i, j], w[j])),
        ),
    )


def _scatter_operands():
    generator = torch.Generator().manual_seed(16)
    a = torch.randn(7, 6, generator=generator, dtype=torch.float64)
    a *= torch.rand(7, 6, generator=generator) < 0.5
    a[1] = 0.0
    b = torch.randn(6, 5, generator=generator, dtype=torch.float64)
    b *= torch.rand(6, 5, generator=generator) < 0.6
    operands = [
        STensor.from_torch(a).to_sparse("ds"),
        STensor.from_torch(b).to_sparse("ds"),
    ]
    return operands, a @ b


def _run_direct(statement, shape, operands, options: CompileOptions):
    """``lower_and_exec_cin`` with the snapshot ``options``, compiled in this call (no
    kernel the process kept for an earlier call serves it): the result and the kernel's
    source. The entry takes a snapshot as ``_compile_options`` and ignores keywords it
    does not know, so the compilation is checked to receive ``options`` itself."""

    import scorch._core.ops as ops_module
    import scorch._core.stensor as stensor_module

    received: list = []
    compile_direct_cin = ops_module._compile_direct_cin

    def recording(*arguments):
        received.append(arguments[3])
        return compile_direct_cin(*arguments)

    with pytest.MonkeyPatch.context() as patch, scorch.timing() as times:
        patch.setattr(stensor_module, "_GENERATED_KERNELS", {})
        patch.setattr(ops_module, "_compile_direct_cin", recording)
        result = lower_and_exec_cin(
            statement, shape, *operands, _compile_options=options
        ).to_torch(layout=torch.strided)
    assert len(received) == 1 and received[0] is options
    return result, _kernel_source(times)


def _run_scatter(row: str, column: str, options: CompileOptions, workspace: str = "w"):
    operands, _ = _scatter_operands()
    return _run_direct(
        _scatter_product(row, column, workspace), [7, 5], operands, options
    )


@pytest.mark.parametrize("regblock_enabled", (False, True))
def test_an_index_named_like_the_parallel_loops_chunk_end_computes_the_product(
    regblock_enabled: bool,
) -> None:
    """The atomic work-sharing loop over the rows named its chunk's end ``_end``, so a
    row index of that name was compared with itself, the loop ran no iteration and
    every entry was zero. The loop's own identifiers now take names nothing else in
    the function has."""

    options = CompileOptions.from_environment().with_regblock_enabled(regblock_enabled)
    _, reference = _scatter_operands()
    plain, plain_source = _run_scatter("i", "j", options)
    result, source = _run_scatter("_end", "j", options)
    assert "fetch_add" in plain_source and "fetch_add" in source
    assert int((reference != 0).sum()) > 0
    torch.testing.assert_close(plain, reference, rtol=1e-12, atol=1e-12)
    assert torch.equal(result, plain)
    # The row index keeps its name; the chunk's end takes another.
    assert re.search(r"\bconst \w+ _end_1 = ", source)
    assert not re.search(r"\bconst \w+ _end = ", source)


def test_an_index_named_like_a_packaged_headers_guard_computes_the_product() -> None:
    """The kernel's source has workspace_pool.h ahead of its function, include guard
    ``SCORCH_WORKSPACE_POOL_H`` included: an index of that name is renamed, where its
    declaration used to lose its name to the empty macro."""

    options = CompileOptions.from_environment()
    plain, _ = _run_scatter("i", "j", options)
    result, source = _run_scatter("i", "SCORCH_WORKSPACE_POOL_H", options)
    assert "#define SCORCH_WORKSPACE_POOL_H" in source
    assert not re.search(
        r"\b(?:int|int32_t|int64_t)\s+SCORCH_WORKSPACE_POOL_H\b", source
    )
    assert torch.equal(result, plain)


@pytest.mark.parametrize("workspace", ("EOF", "INT64_MAX"))
def test_a_workspace_named_like_a_macro_computes_the_product(workspace: str) -> None:
    """The workspace's name is in text codegen copies unchanged (``EOF.insert``,
    ``EOF_pool``), which no renaming of its variable reaches: the direct path lowers
    the statement again with the workspace renamed."""

    options = CompileOptions.from_environment()
    plain, _ = _run_scatter("i", "j", options)
    result, source = _run_scatter("i", "j", options, workspace)
    function = source[source.index("SCORCH_KERNEL_BODY void evaluate(") :]
    function = function[: function.index(KERNEL_INTERFACE_HEADING)]
    assert not re.search(rf"\b{workspace}\b", function)
    assert torch.equal(result, plain)


def _call(
    name: str, *args: llir.Expr, local_callable: bool = False
) -> llir.FunctionCallStmt:
    return llir.FunctionCallStmt(
        name=name, args=list(args), local_callable=local_callable
    )


def test_a_called_lambda_is_a_use_of_its_variable() -> None:
    """A call of a lambda the function declares (``local_callable``) uses the
    variable, so the lambda is not a function its own declaration hides. A lambda named
    like a macro is renamed with the calls of it."""

    def with_lambda(name: str) -> llir.Function:
        return llir.Function(
            name="evaluate",
            args=[],
            body=[
                llir.LambdaDef(
                    var=llir.Var(name, llir.DataType.AUTO),
                    params=[_int64("lo")],
                    body=[],
                ),
                _call(name, _zero(), local_callable=True),
            ],
            return_type=llir.DataType.VOID,
        )

    cpp = LLIRLowerer().lower_llir(with_lambda("body_of_chunk"))
    assert re.search(r"\bauto body_of_chunk = \[&\]\(int64_t lo\)", cpp), cpp
    assert "body_of_chunk(0);" in cpp
    cpp = LLIRLowerer().lower_llir(with_lambda("EOF"))
    assert re.search(r"\bauto EOF_1 = \[&\]\(int64_t lo\)", cpp), cpp
    assert "EOF_1(0);" in cpp and not re.search(r"\bEOF\b", cpp)


def test_a_variable_named_like_a_function_called_in_its_scope_is_renamed() -> None:
    """In C++ the variable would hide the function from the call."""

    function = llir.Function(
        name="evaluate",
        args=[],
        body=[
            llir.VarInit(_int64("helper"), _zero()),
            _call("helper", _int64("helper")),
        ],
        return_type=llir.DataType.VOID,
    )
    cpp = LLIRLowerer().lower_llir(function)
    assert "int64_t helper_1 = 0;" in cpp and "helper(helper_1);" in cpp


def test_rename_apart_renames_a_branch_s_declarations_and_their_reads() -> None:
    """A branch placed in a function that already declares ``end`` and ``n``: the
    branch's own ``end`` and its reads are renamed, its read of ``n`` is left; in a
    branch that reads the enclosing ``end`` before declaring its own, that read keeps
    the name; a branch with no clash is returned as it is."""

    from scorch._core.compiler.codegen import rename_apart

    enclosing = llir.Function(
        name="evaluate",
        args=[_int64("n")],
        body=[llir.VarInit(_int64("end"), _int64("n")), llir.Comment("the branch")],
        return_type=llir.DataType.VOID,
    )
    branch = [
        _loop(
            "j",
            [
                llir.VarInit(_int64("end"), _zero()),
                _call("use", _int64("end"), _int64("n")),
            ],
        )
    ]
    renamed = rename_apart(branch, enclosing, 1)
    assert renamed is not None
    cpp = LLIRLowerer().lower_llir(
        llir.Function(name="f", args=[], body=renamed, return_type=llir.DataType.VOID)
    )
    assert "int64_t end_1 = 0;" in cpp and "use(end_1, n);" in cpp
    assert not re.search(r"\bend\b", cpp)

    reads_outer = [_call("use", _int64("end")), llir.VarInit(_int64("end"), _zero())]
    renamed_after = rename_apart(reads_outer, enclosing, 1)
    assert renamed_after is not None
    cpp = LLIRLowerer().lower_llir(
        llir.Function(
            name="f", args=[], body=renamed_after, return_type=llir.DataType.VOID
        )
    )
    assert "use(end);" in cpp and "int64_t end_1 = 0;" in cpp
    plain = [_loop("j", [llir.VarInit(_int64("other"), _zero())])]
    assert rename_apart(plain, enclosing, 1) is plain


@pytest.mark.parametrize("width", (3, 70))
def test_a_row_sparse_matrix_times_a_dense_matrix_builds(width: int) -> None:
    """The register-block kernel of an ``sd`` matrix times a dense one joins two loop
    nests that both declare ``pA0_end``, one at function scope and one in the else
    branch: the branch's is renamed apart, so the kernel builds and computes the
    product, cold and warm."""

    generator = torch.Generator().manual_seed(0)
    dense = torch.randn(40, 33, generator=generator, dtype=torch.float64)
    dense *= torch.rand(40, 33, generator=generator) < 0.5
    a = STensor.from_torch(dense).to_sparse("sd")
    x = torch.randn(33, width, generator=generator, dtype=torch.float64)
    for _ in range(3):
        with scorch.timing() as times:
            result = scorch.matmul(a, x)
        torch.testing.assert_close(result, dense @ x, rtol=1e-12, atol=1e-12)
    assert "pA0_end_1" in _kernel_source(times)


def test_a_raw_statements_declarations_are_checked() -> None:
    """A raw statement declaring the loop's own variable inside the loop hides it."""

    def loop(declares):
        return llir.Function(
            name="evaluate",
            args=[],
            body=[
                llir.ForLoop(
                    init=llir.VarInit(
                        llir.Var("x", llir.DataType.INT64),
                        llir.Literal(0, llir.DataType.INT64),
                    ),
                    cond=llir.BinOp(
                        "<",
                        llir.Var("x", llir.DataType.INT64),
                        llir.Literal(3, llir.DataType.INT64),
                    ),
                    update=llir.Increment(llir.Var("x", llir.DataType.INT64)),
                    body=[
                        llir.RawStmt(
                            code="int64_t x = 0;",
                            add_semicolon=False,
                            declares=declares,
                        )
                    ],
                )
            ],
            return_type=llir.DataType.VOID,
        )

    from scorch._core.compiler.codegen import _hidden_declaration

    assert _hidden_declaration(loop(())) is None
    assert _hidden_declaration(loop(("x",))) == "x"


def test_sibling_scopes_may_declare_one_name() -> None:
    """Only a declaration that hides another is refused: two loops one after the
    other each declare their own position variable."""

    def loop(variable: str):
        return llir.ForLoop(
            init=llir.VarInit(
                llir.Var(variable, llir.DataType.INT64),
                llir.Literal(0, llir.DataType.INT64),
            ),
            cond=llir.BinOp(
                "<",
                llir.Var(variable, llir.DataType.INT64),
                llir.Literal(3, llir.DataType.INT64),
            ),
            update=llir.Increment(llir.Var(variable, llir.DataType.INT64)),
            body=[
                llir.VarInit(
                    llir.Var("p", llir.DataType.INT64),
                    llir.Var(variable, llir.DataType.INT64),
                )
            ],
        )

    function = llir.Function(
        name="evaluate",
        args=[],
        body=[loop("k"), loop("k")],
        return_type=llir.DataType.VOID,
    )
    from scorch._core.compiler.codegen import _hidden_declaration

    assert _hidden_declaration(function) is None
    function.body.append(
        llir.ForLoop(
            init=llir.VarInit(
                llir.Var("q", llir.DataType.INT64), llir.Literal(0, llir.DataType.INT64)
            ),
            cond=llir.BinOp(
                "<",
                llir.Var("q", llir.DataType.INT64),
                llir.Literal(3, llir.DataType.INT64),
            ),
            update=llir.Increment(llir.Var("q", llir.DataType.INT64)),
            body=[loop("q")],
        )
    )
    assert _hidden_declaration(function) == "q"


def _int64(name: str) -> llir.Var:
    return llir.Var(name, llir.DataType.INT64)


def _zero() -> llir.Literal:
    return llir.Literal(0, llir.DataType.INT64)


def _lambda_function(params, lambda_body) -> llir.Function:
    """A function that declares ``buffer``, ``cursor`` and ``extent`` and defines a
    lambda with ``params`` and ``lambda_body``, the shape of LoopIR's parallel chunk
    assembly (loopir/parallel_chunk_assembly.py)."""

    return llir.Function(
        name="evaluate",
        args=[],
        body=[
            llir.VarInit(_int64("buffer"), _zero()),
            llir.VarInit(_int64("cursor"), _zero()),
            llir.VarInit(_int64("extent"), _zero()),
            llir.LambdaDef(
                var=llir.Var("body_of_chunk", llir.DataType.AUTO),
                params=params,
                body=lambda_body,
            ),
        ],
        return_type=llir.DataType.VOID,
    )


def _loop(variable: str, body) -> llir.ForLoop:
    return llir.ForLoop(
        init=llir.VarInit(_int64(variable), _zero()),
        cond=llir.BinOp("<", _int64(variable), _int64("extent")),
        update=llir.Increment(_int64(variable)),
        body=body,
    )


def test_a_lambda_may_bind_the_names_of_the_function_it_is_in() -> None:
    """A lambda's parameters and the declarations directly in its body may hide the
    enclosing function's variables: that is how one loop nest runs on a chunk's
    buffers and on the whole result. A declaration nested deeper in the lambda may
    hide neither those nor the function's, and the lambda's own bindings may not hide
    each other."""

    from scorch._core.compiler.codegen import _hidden_declaration

    def parameters(*names: str):
        return [_int64("lo"), *(llir.Var(n, llir.DataType.AUTO_REF) for n in names)]

    rebinding = _lambda_function(
        parameters("buffer"),
        [llir.VarInit(_int64("cursor"), _int64("lo")), _loop("i", [])],
    )
    assert _hidden_declaration(rebinding) is None
    assert "auto& buffer" in LLIRLowerer().lower_llir(rebinding)

    nested = _lambda_function(
        parameters("buffer"), [_loop("i", [llir.VarInit(_int64("extent"), _zero())])]
    )
    assert _hidden_declaration(nested) == "extent"
    nested_over_own = _lambda_function(
        parameters("buffer"), [_loop("i", [llir.VarInit(_int64("buffer"), _zero())])]
    )
    assert _hidden_declaration(nested_over_own) == "buffer"
    parameter_again = _lambda_function(
        parameters("buffer"), [llir.VarInit(_int64("buffer"), _zero())]
    )
    assert _hidden_declaration(parameter_again) == "buffer"
    two_parameters = _lambda_function(parameters("buffer", "buffer"), [])
    assert _hidden_declaration(two_parameters) == "buffer"
    # The function's own declarations after the lambda are checked as before.
    after = _lambda_function(parameters("buffer"), [])
    after.body.append(_loop("cursor", []))
    assert _hidden_declaration(after) == "cursor"


def _cxx() -> str:
    """The compiler Scorch builds kernels with, to build hand-written test programs.

    The programs check how that compiler reads the text Scorch generates, so they must
    not use another one found on ``PATH``: compilers differ in what they read as an
    identifier (GCC before 10 reads a character outside ASCII as a stray byte)."""

    return CompileOptions.from_environment().build.cxx_compiler_path


def _run_program(source: str, tmp_path: pathlib.Path) -> str:
    """Build ``source`` as C++17 with ``_cxx()`` and return what it prints."""

    import subprocess

    (tmp_path / "program.cpp").write_text(source)
    built = subprocess.run(
        [_cxx(), "-std=c++17", "-o", str(tmp_path / "program"), "program.cpp"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert built.returncode == 0, built.stderr
    return subprocess.run(
        [str(tmp_path / "program")], capture_output=True, text=True, check=True
    ).stdout.strip()


def _dense_workspace_in_a_reduction(column: str):
    """C(i, j) += sum_k A(i, k) B(k, j) for a 7x6 and a 6x5 CSR operand, through a dense
    workspace inside the k loop: its consumer adds the workspace's entry at the column
    index into the result (``C_values[pC1] += w[j]``)."""

    i, j, k = IndexVar("i"), IndexVar(column), IndexVar("k")
    c = TensorVar("C", fmt="dd", shape=(7, 5), dtype=torch.float64)
    a = TensorVar("A", fmt="ds", shape=(7, 6), dtype=torch.float64)
    b = TensorVar("B", fmt="ds", shape=(6, 5), dtype=torch.float64)
    w = Workspace(name="w", dim=1, dtype=torch.float64, dense=True)
    return ForAll(
        i,
        ForAll(
            k,
            Where(
                producer=ForAll(
                    j, TensorAssign(w[j], a[i, k] * b[k, j], op=Operation.ADD)
                ),
                consumer=ForAll(j, TensorAssign(c[i, j], w[j], op=Operation.ADD)),
            ),
        ),
    )


@pytest.mark.parametrize("regblock_enabled", (False, True))
@pytest.mark.parametrize("column", ("j", "EXIT_SUCCESS"))
def test_a_dense_workspace_read_at_an_index_named_like_a_macro(
    column: str, regblock_enabled: bool
) -> None:
    """The consumer's read of the workspace was one variable named ``w[<index>]``: the
    renaming of an index named like a macro reached the producer's ``w[EXIT_SUCCESS_1]``
    and not that text, which read ``w[0]`` for every column. The read is an array
    access now, renamed with its index; ``j`` is the control."""

    options = CompileOptions.from_environment().with_regblock_enabled(regblock_enabled)
    operands, reference = _scatter_operands()
    result, source = _run_direct(
        _dense_workspace_in_a_reduction(column), [7, 5], operands, options
    )
    torch.testing.assert_close(result, reference, rtol=1e-12, atol=1e-12)
    if column != "j":
        assert re.search(r"\bw\[EXIT_SUCCESS_1\]", source), source
        assert not re.search(r"\bw\[EXIT_SUCCESS\]", source)


def test_a_variable_name_holding_an_expression_is_text_the_renaming_cannot_reach() -> (
    None
):
    """A variable whose name is an expression (``w[EOF]``) is text: the variables it
    names cannot be renamed apart from it, so a function that would need that is
    refused rather than renamed in part. A number's suffix is no name (``0.0f``)."""

    def reads(text: str) -> llir.Function:
        return llir.Function(
            name="evaluate",
            args=[],
            body=[
                llir.VarInit(_int64("EOF"), _zero()),
                llir.VarInit(_int64("f"), _zero()),
                llir.VarInit(
                    llir.Var("first", llir.DataType.FLOAT64),
                    llir.Var(text, llir.DataType.NO_TYPE),
                ),
            ],
            return_type=llir.DataType.VOID,
        )

    with pytest.raises(CodegenError) as refused:
        LLIRLowerer().lower_llir(reads("w[EOF]"))
    assert defect_code(refused.value) == "generated_name_collision"
    assert generated_name_conflicts(reads("w[EOF]")) == {"EOF"}
    cpp = LLIRLowerer().lower_llir(reads("0.0f"))
    assert "int64_t EOF_1 = 0;" in cpp and "double first = 0.0f;" in cpp


_ADDER = (
    "#include <cstdio>\n#include <functional>\n"
    "int combine(int a, int b) { return a * b; }\n"
    "std::plus<int> make_adder() { return {}; }\n"
)


def _calls_through(name: str, alias: str) -> llir.Function:
    """``auto <name> = make_adder(); auto <alias> = <name>;`` and the sum of the calls
    ``<name>(2, 3)`` and ``<alias>(1, 1)``; a global ``combine`` multiplies."""

    i32 = llir.DataType.INT32

    def two(a: int, b: int):
        return (llir.Literal(a, i32), llir.Literal(b, i32))

    return llir.Function(
        name="evaluate",
        args=[],
        body=[
            llir.VarInit(
                llir.Var(name, llir.DataType.AUTO), llir.FunctionCall("make_adder", ())
            ),
            llir.VarInit(
                llir.Var(alias, llir.DataType.AUTO), llir.Var(name, llir.DataType.AUTO)
            ),
            llir.Return(
                llir.BinOp(
                    op="+",
                    left=llir.FunctionCall(name, two(2, 3), local_callable=True),
                    right=llir.FunctionCall(alias, two(1, 1), local_callable=True),
                )
            ),
        ],
        return_type=i32,
    )


@pytest.mark.parametrize(
    "name, alias", (("combine", "alias"), ("EOF", "combine"), ("combine", "EOF"))
)
def test_a_call_through_a_bound_object_calls_that_object(
    name: str, alias: str, tmp_path: pathlib.Path
) -> None:
    """A call of a callable object the function declares (``local_callable``: here an
    object a factory returns, and an alias of it) calls that variable, even where a
    function of that name exists: the variable is not renamed for the call, and when
    it is renamed for a macro its calls are renamed with it. 2 + 3 plus 1 + 1 is 7; the
    global ``combine`` would make it 6 + 1 or 5 + 1."""

    cpp = LLIRLowerer().lower_llir(_calls_through(name, alias))
    assert (
        _run_program(
            _ADDER + cpp + '\nint main() { std::printf("%d\\n", evaluate()); }\n',
            tmp_path,
        )
        == "7"
    )


def test_a_range_based_loop_reads_its_range_before_its_variable() -> None:
    """``for (auto items : items)`` reads the enclosing ``items`` as its range: a
    renaming apart of the loop's variable leaves the range as it is, and a renaming of
    an enclosing variable named like a macro reaches the range."""

    from scorch._core.compiler.codegen import rename_apart

    vector = llir.DataType.AUTO
    enclosing = llir.Function(
        name="evaluate",
        args=[llir.Var("items", vector)],
        body=[],
        return_type=llir.DataType.VOID,
    )
    loop = llir.ForLoopAuto(
        var=llir.Var("items", vector),
        array=llir.Var("items", vector),
        body=[_call("use", llir.Var("items", vector))],
    )
    renamed = rename_apart([loop], enclosing, 0)
    assert renamed is not None
    placed = cast_loop(renamed[0])
    assert (placed.var.name, placed.array.name) == ("items_1", "items")

    over_macro = llir.Function(
        name="evaluate",
        args=[llir.Var("EOF", vector)],
        body=[
            llir.ForLoopAuto(
                var=llir.Var("x", vector),
                array=llir.Var("EOF", vector),
                body=[_call("use", llir.Var("x", vector))],
            )
        ],
        return_type=llir.DataType.VOID,
    )
    cpp = LLIRLowerer().lower_llir(over_macro)
    assert "auto EOF_1" in cpp and ": EOF_1)" in cpp and not re.search(r"\bEOF\b", cpp)


def cast_loop(statement: llir.Stmt) -> llir.ForLoopAuto:
    assert type(statement) is llir.ForLoopAuto
    return statement


@pytest.mark.parametrize(
    "name, spelling",
    (
        ("template", "template_1"),
        ("and", "and_1"),
        ("__LINE__", "LINE_1"),
        ("__COUNTER__", "COUNTER_1"),
        ("_Pragma", "Pragma_1"),
        ("__func__", "func_1"),
    ),
)
def test_a_variable_named_like_a_keyword_or_predefined_identifier_is_renamed(
    name: str, spelling: str
) -> None:
    """Keywords name no variable, and the preprocessor and the compiler give some
    identifiers a meaning without listing them as macros (``__LINE__``, ``_Pragma``,
    ``__func__``). The new name is no identifier reserved to the implementation."""

    function = llir.Function(
        name="evaluate",
        args=[],
        body=[
            llir.VarInit(_int64(name), _zero()),
            _call("use", _int64(name)),
        ],
        return_type=llir.DataType.VOID,
    )
    cpp = LLIRLowerer().lower_llir(function)
    assert f"int64_t {spelling} = 0;" in cpp and f"use({spelling});" in cpp
    assert not re.search(rf"(?<![\w]){re.escape(name)}(?![\w])", cpp)


def _four_input_sum(index: str, inputs):
    i = IndexVar(index)
    tensors = [
        TensorVar(name, shape=(3,), fmt="d", dtype=torch.float32) for name in inputs
    ]
    out = TensorVar("out", shape=(3,), fmt="d", dtype=torch.float32)
    total = tensors[0][i] + tensors[1][i] + tensors[2][i] + tensors[3][i]
    return ForAll(i, TensorAssign(out[i], total))


@pytest.mark.parametrize(
    "inputs",
    (
        ("i_out0_size", "i1_out0_size", "i2_out0_size", "i3_out0_size"),
        ("i_out0_size", "i1_out0_size", "i2_out0_size", "ordinary"),
    ),
)
def test_an_index_renamed_past_every_name_the_program_uses(inputs) -> None:
    """The index ``out0_size`` hides the result's extent of that name, so the direct path
    lowers the statement again with the index spelled by a marker no name of the
    program contains: the inputs' names took the markers ``i_`` to ``i3_``."""

    values = [torch.tensor([1.0, -2.0, 4.0]) * (k + 1) for k in range(4)]
    with scorch.timing() as times:
        result = lower_and_exec_cin(
            _four_input_sum("out0_size", inputs),
            [3],
            *[STensor.from_torch(value) for value in values],
        ).to_torch(layout=torch.strided)
    assert torch.equal(result, torch.tensor([10.0, -20.0, 40.0]))
    source = _kernel_source(times)
    marker = "i4_" if inputs[-1] == "i3_out0_size" else "i3_"
    assert re.search(rf"\b{marker}0_out0_size\b", source), source


@pytest.mark.parametrize("name", ("__LINE__", "__FILE__", "template", "class"))
def test_an_index_named_like_a_keyword_or_a_predefined_macro_is_copied(
    name: str,
) -> None:
    values = torch.tensor([1.0, -2.0, 4.0])
    i = IndexVar(name)
    data = TensorVar("data", shape=(3,), fmt="d", dtype=torch.float32)
    out = TensorVar("out", shape=(3,), fmt="d", dtype=torch.float32)
    result = lower_and_exec_cin(
        ForAll(i, TensorAssign(out[i], data[i])), [3], STensor.from_torch(values)
    ).to_torch(layout=torch.strided)
    assert torch.equal(result, values)


def test_a_function_rendered_without_a_compiler_builds_with_one_later(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """Rendered where no compiler is installed, a function with a parameter named
    ``EOF`` and a local named ``NULL`` builds later beside ``<cstdio>``: its names are
    undefined as macros for its length."""

    from scorch._core.compiler import compile_options

    int64 = llir.DataType.INT64
    function = llir.Function(
        name="evaluate",
        args=[llir.Var("EOF", int64), llir.Var("x", int64)],
        body=[
            llir.VarInit(llir.Var("NULL", int64), llir.Var("EOF", int64)),
            llir.Return(llir.Var("NULL", int64)),
        ],
        return_type=int64,
    )
    monkeypatch.setenv("CXX", "/nonexistent/scorch-test-compiler")
    compile_options.clear_build_snapshot_cache()
    try:
        cpp = LLIRLowerer().lower_llir(function)
    finally:
        monkeypatch.undo()
        compile_options.clear_build_snapshot_cache()
    program = (
        "#include <cstdio>\n#include <cstdint>\n#include <cstddef>\n"
        + cpp
        + '\nint main() { std::printf("%lld %d\\n", (long long)evaluate(7, 0), EOF); }\n'
    )
    assert _run_program(program, tmp_path) == "7 -1"


def test_a_generated_identifier_reserved_to_the_implementation_keeps_its_name() -> None:
    """Lowering names some variables with an underscore and an uppercase letter first
    (``_A_val_ptr``); they are not macros and keep their names, so the emitted code of
    an ordinary program does not change."""

    function = llir.Function(
        name="evaluate",
        args=[],
        body=[
            llir.VarInit(_int64("_A_val_ptr"), _zero()),
            _call("use", _int64("_A_val_ptr")),
        ],
        return_type=llir.DataType.VOID,
    )
    cpp = LLIRLowerer().lower_llir(function)
    assert "int64_t _A_val_ptr = 0;" in cpp and "use(_A_val_ptr);" in cpp


def test_a_renamed_index_keeps_the_caller_s_name_in_the_kernel_interface() -> None:
    """The native extent check names an index whose extents disagree by the name the
    kernel interface holds: after a lowering with indices renamed, the caller's."""

    from scorch._core.ops import _name_caller_indices_in_interfaces

    interface = llir.KernelInterface(
        function_name="evaluate",
        result_dtype="SCORCH_KERNEL_FLOAT32",
        result_level_types=(0,),
        result_level_kinds=(0,),
        result_shape=(),
        inputs=(),
        extent_argument_names=("result", "data"),
        extent_index_names=("i3_0_out0_size", "unrelated"),
        extent_bindings=(0, 0, 0, 1, 1, 0),
    )
    function = llir.Function(
        name="evaluate",
        args=[],
        body=[],
        return_type=llir.DataType.VOID,
        interface=interface,
    )
    _name_caller_indices_in_interfaces([function], {"out0_size": "i3_0_out0_size"})
    assert function.interface.extent_index_names == ("out0_size", "unrelated")
    assert function.interface.extent_bindings == interface.extent_bindings


@pytest.mark.parametrize(
    "data_type, local_callable, result",
    (
        # An integer cannot be called: the call means the global, whatever the flag.
        (llir.DataType.INT32, None, "6"),
        (llir.DataType.INT32, False, "6"),
        # An object a factory returns can be: unset, the call is C++'s, the object's.
        (llir.DataType.AUTO, None, "5"),
        (llir.DataType.AUTO, True, "5"),
        (llir.DataType.AUTO, False, "6"),
    ),
)
def test_a_call_by_one_identifier_calls_what_its_flag_says(
    data_type: llir.DataType,
    local_callable,
    result: str,
    tmp_path: pathlib.Path,
) -> None:
    """``combine(2, 3)`` beside a variable ``combine`` and a global ``combine`` that
    multiplies. Unset, the call means what C++'s lookup gives it: the variable where it
    can be called (an object a factory returns, which adds: 5), else the global (an
    integer: 6), the variable then renamed away from the call. False: the global, the
    variable renamed whatever it holds. True: the variable."""

    i32 = llir.DataType.INT32
    value = (
        llir.FunctionCall("make_adder", (), local_callable=False)
        if data_type is llir.DataType.AUTO
        else llir.Literal(1, i32)
    )
    function = llir.Function(
        name="evaluate",
        args=[],
        body=[
            llir.VarInit(llir.Var("combine", data_type), value),
            llir.Return(
                llir.FunctionCall(
                    "combine",
                    (llir.Literal(2, i32), llir.Literal(3, i32)),
                    local_callable=local_callable,
                )
            ),
        ],
        return_type=i32,
    )
    cpp = LLIRLowerer().lower_llir(function)
    assert "return combine(2, 3);" in cpp, cpp
    assert bool(re.search(r"\bcombine_1 = ", cpp)) is (result == "6"), cpp
    program = _ADDER + cpp + '\nint main() { std::printf("%d\\n", evaluate()); }\n'
    assert _run_program(program, tmp_path) == result


def _lookup_in_a_lambda(parameter: str, call: llir.Stmt) -> llir.Function:
    """``auto lookup = [&]() { return 5; };`` then ``auto worker = [&](int <parameter>)
    { <call> };`` and ``return worker(0);``: a call in the inner lambda, where the
    enclosing ``lookup`` is captured."""

    integer, auto = llir.DataType.INT, llir.DataType.AUTO
    return llir.Function(
        name="evaluate",
        args=[],
        body=[
            llir.LambdaDef(
                llir.Var("lookup", auto), [], [llir.Return(llir.Literal(5, integer))]
            ),
            llir.LambdaDef(
                llir.Var("worker", auto), [llir.Var(parameter, integer)], [call]
            ),
            llir.Return(
                llir.FunctionCall(
                    "worker", [llir.Literal(0, integer)], local_callable=True
                )
            ),
        ],
        return_type=integer,
    )


def _return_lookup(local_callable) -> llir.Stmt:
    return llir.Return(llir.FunctionCall("lookup", [], local_callable=local_callable))


@pytest.mark.parametrize(
    "parameter, call, result",
    (
        ("lookup", _return_lookup(False), "9"),
        ("other", _return_lookup(False), "9"),
        ("other", _return_lookup(None), "5"),
        ("other", llir.RawStmt("return lookup();"), "5"),
        ("lookup", _return_lookup(None), "ambiguous_function_call"),
        ("lookup", llir.RawStmt("return lookup();"), "ambiguous_function_call"),
    ),
)
def test_a_call_in_a_lambda_is_resolved_across_every_enclosing_scope(
    parameter: str, call: llir.Stmt, result: str, tmp_path: pathlib.Path
) -> None:
    """A call of the global ``lookup`` (9) in a lambda whose parameter is ``lookup``
    was renamed away from the parameter alone, and then called the enclosing lambda
    ``lookup`` (5) the inner lambda captures. Every variable of the name in scope at an
    outside call is renamed now, the captured one included.

    Unset, in an LLIR call or in raw text, the call means what C++'s lookup gives it:
    the enclosing lambda where nothing hides it; where the parameter, an integer, hides
    it, C++ calls neither, and codegen refuses the call."""

    function = _lookup_in_a_lambda(parameter, call)
    if not result.isdigit():
        with pytest.raises(CodegenError) as refused:
            LLIRLowerer().lower_llir(function)
        assert defect_code(refused.value) == result
        return
    cpp = LLIRLowerer().lower_llir(function)
    program = (
        "#include <cstdio>\nint lookup() { return 9; }\n"
        + cpp
        + '\nint main() { std::printf("%d\\n", evaluate()); }\n'
    )
    assert _run_program(program, tmp_path) == result


_CHOICE = (
    "#include <cstdio>\n"
    'extern "C" int omp_get_num_threads(void);\n'
    "int choose() { return 1; }\n"
    "struct Choice { int operator()() const { return 2; } };\n"
    "Choice make_choice() { return Choice{}; }\n"
)


def _run_openmp_program(source: str, tmp_path: pathlib.Path) -> str:
    """Build ``source`` as C++17 with OpenMP, by the kernels' compiler and flags, and
    return what it prints."""

    import os
    import subprocess

    from scorch._core import utils

    build = utils._resolve_compile_options(None).build
    (tmp_path / "program.cpp").write_text(source)
    built = subprocess.run(
        [
            build.cxx_compiler_path,
            "-std=c++17",
            *build.extra_cflags,
            "-o",
            str(tmp_path / "program"),
            "program.cpp",
            *build.extra_ldflags,
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert built.returncode == 0, built.stderr
    # The program finds PyTorch's OpenMP runtime where the kernels' process does.
    environment = dict(
        os.environ,
        DYLD_FALLBACK_LIBRARY_PATH=build.torch_library_path,
        LD_LIBRARY_PATH=build.torch_library_path,
        OMP_DYNAMIC="false",
    )
    environment.pop("OMP_THREAD_LIMIT", None)
    return subprocess.run(
        [str(tmp_path / "program")],
        capture_output=True,
        text=True,
        check=True,
        env=environment,
    ).stdout.strip()


@pytest.mark.parametrize(
    "form, local_callable, result",
    (
        ("call", None, "2"),
        ("call", True, "2"),
        ("call", False, "1"),
        ("raw statement", None, "2"),
        ("thread count clause", None, "2"),
    ),
)
def test_a_call_left_to_lookup_calls_the_callable_object_in_scope(
    form: str, local_callable, result: str, tmp_path: pathlib.Path
) -> None:
    """``auto choose = make_choice();`` beside a global ``choose`` (1); the object
    returns 2. A call of ``choose`` with the flag unset, in an LLIR call, in a raw
    statement or in a parallel loop's thread count, calls the object as C++ has it, and
    the variable keeps its name; False calls the global. The thread count is the size
    of the team that runs the loop."""

    integer, auto = llir.DataType.INT, llir.DataType.AUTO
    choose = llir.VarInit(
        llir.Var("choose", auto),
        llir.FunctionCall("make_choice", [], local_callable=False),
    )
    team = llir.Var("team", integer)
    q = llir.Var("q", integer)
    if form == "call":
        body = [
            choose,
            llir.Return(llir.FunctionCall("choose", [], local_callable=local_callable)),
        ]
    elif form == "raw statement":
        body = [choose, llir.RawStmt("return choose();")]
    else:
        body = [
            choose,
            llir.VarInit(team, llir.Literal(0, integer)),
            llir.ForLoop(
                llir.VarInit(q, llir.Literal(0, integer)),
                llir.BinOp("<", q, llir.Literal(1, integer)),
                llir.Increment(q),
                [
                    llir.Assign(
                        team,
                        llir.FunctionCall(
                            "omp_get_num_threads", [], local_callable=False
                        ),
                    )
                ],
                omp_parallel_for=True,
                omp_num_threads="choose()",
            ),
            llir.Return(team),
        ]
    cpp = LLIRLowerer().lower_llir(
        llir.Function(name="evaluate", args=[], body=body, return_type=integer)
    )
    assert bool(re.search(r"\bchoose_1\b", cpp)) is (result == "1"), cpp
    program = _CHOICE + cpp + '\nint main() { std::printf("%d\\n", evaluate()); }\n'
    run = _run_openmp_program if form == "thread count clause" else _run_program
    assert run(program, tmp_path) == result


def test_a_call_of_a_local_callable_needs_a_variable_of_its_name_in_scope() -> None:
    """A call that names a local callable with no variable of that name in scope is
    refused, and only one identifier can name a local callable."""

    function = llir.Function(
        name="evaluate",
        args=[],
        body=[_call("body_of_chunk", _zero(), local_callable=True)],
        return_type=llir.DataType.VOID,
    )
    with pytest.raises(CodegenError) as refused:
        LLIRLowerer().lower_llir(function)
    assert defect_code(refused.value) == "local_callable_not_in_scope"
    with pytest.raises(ScorchTypeError) as invalid:
        llir.FunctionCall("std::min", (), local_callable=True)
    assert defect_code(invalid.value) == "invalid_function_call_local_callable"


def _workspace_row_product(workspace: str):
    """C(i, j) = sum_k A(i, k) B(k, j) for a 7x6 and a 6x5 CSR operand, through a
    dense workspace named ``workspace`` per row of C: lowering zeroes the workspace
    with ``memset`` and copies it into C's row with ``memcpy``."""

    i, j, k = IndexVar("i"), IndexVar("j"), IndexVar("k")
    c = TensorVar("C", fmt="dd", shape=(7, 5), dtype=torch.float64)
    a = TensorVar("A", fmt="ds", shape=(7, 6), dtype=torch.float64)
    b = TensorVar("B", fmt="ds", shape=(6, 5), dtype=torch.float64)
    w = Workspace(name=workspace, dim=1, dtype=torch.float64, dense=True)
    return ForAll(
        i,
        Where(
            producer=ForAll(
                k, ForAll(j, TensorAssign(w[j], a[i, k] * b[k, j], op=Operation.ADD))
            ),
            consumer=ForAll(j, TensorAssign(c[i, j], w[j])),
        ),
    )


@pytest.mark.parametrize("regblock_enabled", (False, True))
@pytest.mark.parametrize("workspace", ("w", "memcpy", "memset"))
def test_a_dense_workspace_named_like_a_library_function_lowering_calls(
    workspace: str, regblock_enabled: bool
) -> None:
    """A dense workspace is a pointer: one named ``memcpy`` or ``memset`` hid the C
    library's function from the calls lowering writes to zero and copy it, and the
    kernel did not build. It is renamed, and the calls reach the library; ``w`` is the
    control."""

    options = CompileOptions.from_environment().with_regblock_enabled(regblock_enabled)
    generator = torch.Generator().manual_seed(29)
    a = torch.randn(7, 6, generator=generator, dtype=torch.float64)
    a = a * (torch.rand(7, 6, generator=generator) < 0.5)
    a[1] = 0.0
    b = torch.randn(6, 5, generator=generator, dtype=torch.float64)
    b = b * (torch.rand(6, 5, generator=generator) < 0.6)
    result, source = _run_direct(
        _workspace_row_product(workspace),
        [7, 5],
        [STensor.from_torch(a).to_sparse("ds"), STensor.from_torch(b).to_sparse("ds")],
        options,
    )
    torch.testing.assert_close(result, a @ b, rtol=1e-12, atol=1e-12)
    if workspace != "w":
        assert re.search(rf"\b{workspace}_1\b", source), source
        assert re.search(rf"\b{workspace}\(", source), source


def _region_loop(bound: str, *, post: bool) -> llir.ForLoop:
    """A loop run by one thread in an OpenMP parallel region whose prelude declares
    the loop's bound ``<bound> = 3``; the loop counts its iterations, and the postlude,
    when there is one, adds the bound once more."""

    int_ = llir.DataType.INT
    return llir.ForLoop(
        llir.VarInit(llir.Var("i", int_), llir.Literal(0, int_)),
        llir.BinOp("<", llir.Var("i", int_), llir.Var(bound, int_)),
        llir.Increment(llir.Var("i", int_)),
        [llir.Increment(llir.Var("count", int_))],
        omp_parallel_for=True,
        omp_num_threads="1",
        pre_parallel_body=[llir.VarInit(llir.Var(bound, int_), llir.Literal(3, int_))],
        post_parallel_body=(
            [
                llir.Assign(
                    llir.Var("count", int_),
                    llir.Add(llir.Var("count", int_), llir.Var(bound, int_)),
                )
            ]
            if post
            else None
        ),
    )


@pytest.mark.parametrize("post", (False, True))
@pytest.mark.parametrize("bound", ("limit", "EXIT_SUCCESS"))
def test_a_parallel_region_s_prelude_is_in_scope_in_its_loop(
    bound: str, post: bool, tmp_path: pathlib.Path
) -> None:
    """In C++ a parallel region's prelude (``pre_parallel_body``) is declared ahead of
    the loop's header, in the region's block, and its postlude follows the loop there.
    A loop placed beside an enclosing ``limit = 1`` renames its prelude's ``limit``
    apart, and the condition and the postlude read the renamed one: three iterations
    (six with the postlude), as the loop alone. ``EXIT_SUCCESS`` is a macro of
    ``<cstdlib>``, renamed with its reads too. The pragmas need no OpenMP to compile
    and one thread runs the region either way."""

    from scorch._core.compiler.codegen import rename_apart

    int_ = llir.DataType.INT
    expected = "6" if post else "3"

    def function(body: list) -> llir.Function:
        return llir.Function(
            name="evaluate",
            args=[],
            body=[
                llir.VarInit(llir.Var("limit", int_), llir.Literal(1, int_)),
                llir.VarInit(llir.Var("count", int_), llir.Literal(0, int_)),
                *body,
                llir.Return(llir.Var("count", int_)),
            ],
            return_type=int_,
        )

    def run(cpp: str) -> str:
        program = (
            "#include <cstdio>\n#include <cstdlib>\n"
            + cpp
            + '\nint main() { std::printf("%d\\n", evaluate()); }\n'
        )
        return _run_program(program, tmp_path)

    alone = llir.Function(
        name="evaluate",
        args=[],
        body=[
            llir.VarInit(llir.Var("count", int_), llir.Literal(0, int_)),
            _region_loop(bound, post=post),
            llir.Return(llir.Var("count", int_)),
        ],
        return_type=int_,
    )
    assert run(LLIRLowerer().lower_llir(alone)) == expected
    enclosing = function([])
    placed = rename_apart([_region_loop(bound, post=post)], enclosing, 2)
    assert placed is not None
    merged = function(placed)
    assert run(LLIRLowerer().lower_llir(merged)) == expected


def test_a_loop_s_statements_its_form_does_not_render_are_refused() -> None:
    """A loop renders its prelude and postlude only in a parallel region, and the
    statements ahead of it only with a pragma; statements it would drop are refused,
    and so are declarations a pass left to hoist."""

    int_ = llir.DataType.INT

    def loop(**fields) -> llir.ForLoop:
        return llir.ForLoop(
            llir.VarInit(llir.Var("i", int_), llir.Literal(0, int_)),
            llir.BinOp("<", llir.Var("i", int_), llir.Literal(3, int_)),
            llir.Increment(llir.Var("i", int_)),
            [],
            **fields,
        )

    declaration = [llir.VarInit(llir.Var("x", int_), llir.Literal(0, int_))]
    serial_prelude = loop(pre_parallel_body=list(declaration))
    pragmas_postlude = loop(simd=True, post_parallel_body=list(declaration))
    plain_before = loop(before_parallel_body=list(declaration))
    hoisted = loop()
    setattr(hoisted, "_hoisted_ptr_decls", list(declaration))
    for value in (serial_prelude, pragmas_postlude, plain_before, hoisted):
        with pytest.raises(CodegenError) as refused:
            LLIRLowerer().lower_llir(value)
        assert defect_code(refused.value) == "unrendered_for_loop_statements"
    rendered = LLIRLowerer().lower_llir(
        loop(simd=True, before_parallel_body=declaration)
    )
    assert "int x = 0;\n#pragma omp simd" in rendered


@pytest.mark.parametrize(
    "name, renamed", (("int64_t", True), ("size_t", False), ("uint8_t", False))
)
def test_an_index_named_like_a_type_is_copied(name: str, renamed: bool) -> None:
    """A loop variable named ``int64_t`` hid the type from every declaration in its
    scope (``int64_t j = 0;``), and the kernel did not build: a variable named like a
    type the function spells is renamed. The copy's function spells no ``size_t`` or
    ``uint8_t``, so an index of either name keeps it, as C++ allows."""

    sizes, operands, expected = _copy_operands()
    with scorch.timing() as times:
        result = lower_and_exec_cin(_copy_2d("src", name, "j"), sizes, *operands)
    torch.testing.assert_close(result.to_torch(layout=torch.strided), expected)
    source = _kernel_source(times)
    function = source[source.index("SCORCH_KERNEL_BODY void evaluate(") :]
    function = function[: function.index(KERNEL_INTERFACE_HEADING)]
    assert bool(re.search(rf"\b{name}_1\b", function)) is renamed, function
    assert bool(re.search(rf"\bint64_t {name}\b", function)) is not renamed, function


def test_a_macro_read_outside_a_local_of_its_name_survives_rendering_without_a_compiler(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """Rendered where no compiler is installed, the declared names are undefined as
    macros around the function; a local ``EOF`` in a branch, with ``EOF`` read as the
    macro after it, is renamed instead, so the read keeps the macro: 9 and -1, as
    rendered with the compiler."""

    from scorch._core.compiler import compile_options

    int_ = llir.DataType.INT
    function = llir.Function(
        name="evaluate",
        args=[llir.Var("b", int_)],
        body=[
            llir.IfThenElse(
                llir.Var("b", int_),
                [
                    llir.VarInit(llir.Var("EOF", int_), llir.Literal(9, int_)),
                    llir.Return(llir.Var("EOF", int_)),
                ],
                None,
            ),
            llir.Return(llir.Var("EOF", int_)),
        ],
        return_type=int_,
    )
    main = '\nint main() { std::printf("%d %d\\n", evaluate(1), evaluate(0)); }\n'
    with_compiler = LLIRLowerer().lower_llir(function)
    monkeypatch.setenv("CXX", "/nonexistent/scorch-test-compiler")
    compile_options.clear_build_snapshot_cache()
    try:
        without = LLIRLowerer().lower_llir(function)
    finally:
        monkeypatch.undo()
        compile_options.clear_build_snapshot_cache()
    assert "#undef EOF\n" not in without
    for cpp in (with_compiler, without):
        assert _run_program("#include <cstdio>\n" + cpp + main, tmp_path) == "9 -1"


def test_a_function_called_in_clause_text_is_not_taken_by_a_variable_of_its_name() -> (
    None
):
    """An OpenMP clause calls the kernel runtime's helpers by name, in text no
    renaming reaches: a variable of a helper's name in scope there would be called
    instead, so the variable is renamed and the clause keeps calling the helper. A
    member's name in text (``pool.size``) means no variable."""

    int_ = llir.DataType.INT
    loop = llir.ForLoop(
        llir.VarInit(llir.Var("i", int_), llir.Literal(0, int_)),
        llir.BinOp("<", llir.Var("i", int_), llir.Var("size", int_)),
        llir.Increment(llir.Var("i", int_)),
        [llir.RawStmt("consume(pool.size);")],
        omp_parallel_for=True,
        omp_num_threads="scorch_nthreads(size, size)",
    )
    function = llir.Function(
        name="evaluate",
        args=[llir.Var("size", int_)],
        body=[
            llir.VarInit(llir.Var("scorch_nthreads", int_), llir.Literal(4, int_)),
            llir.Increment(llir.Var("scorch_nthreads", int_)),
            loop,
        ],
        return_type=llir.DataType.VOID,
    )
    words = generated_names(function)
    assert {"scorch_nthreads", "consume", "pool", "size"} <= words
    cpp = LLIRLowerer().lower_llir(function)
    assert "int scorch_nthreads_1 = 4;" in cpp and "scorch_nthreads_1++;" in cpp, cpp
    assert "num_threads(scorch_nthreads(size, size))" in cpp


def test_lower_and_exec_cin_refuses_a_keyword_it_does_not_take() -> None:
    """A snapshot passed as ``compile_options=`` was ignored, and the kernel compiled
    with the environment's options: the entry takes it as ``_compile_options`` only."""

    from scorch.exceptions import KeywordArgumentError

    options = CompileOptions.from_environment()
    with pytest.raises(KeywordArgumentError) as refused:
        lower_and_exec_cin(
            _vector_copy("x"),
            [3],
            STensor.from_torch(torch.tensor([1.0, 2.0, 3.0])),
            compile_options=options,
        )
    assert defect_code(refused.value) == "unknown_keyword_argument"
    assert "compile_options" in str(refused.value)


def _with_preamble_macros(options: CompileOptions, *names: str) -> CompileOptions:
    """``options`` with each of ``names`` defined as ``7`` at the end of the kernels'
    preamble, as a tuning header the build includes would."""

    import dataclasses

    defines = "".join(f"#define {name} 7\n" for name in names)
    return dataclasses.replace(
        options,
        build=dataclasses.replace(
            options.build,
            preamble_source=options.build.preamble_source + "\n" + defines,
        ),
    )


@pytest.mark.parametrize("regblock_enabled", (False, True))
@pytest.mark.parametrize("name", ("_start", "_end", "scorch_call"))
def test_codegen_s_own_identifiers_are_no_macro_of_the_kernel(
    name: str, regblock_enabled: bool
) -> None:
    """The atomic work-sharing loop's ``_start`` and ``_end`` and the kernel's parameter
    ``scorch_call`` took the first spelling no word of the function was: a macro of that
    name in the kernel's preamble replaced them, and the kernel did not build. They also
    avoid the translation unit's macros now."""

    from scorch._core.compiler import compile_options as compile_options_module

    options = _with_preamble_macros(
        CompileOptions.from_environment().with_regblock_enabled(regblock_enabled), name
    )
    _, reference = _scatter_operands()
    compile_options_module.clear_build_snapshot_cache()
    try:
        result, source = _run_scatter("i", "j", options)
    finally:
        compile_options_module.clear_build_snapshot_cache()
    torch.testing.assert_close(result, reference, rtol=1e-12, atol=1e-12)
    assert f"#define {name} 7" in source and "fetch_add" in source
    function = source[source.index("SCORCH_KERNEL_BODY void evaluate(") :]
    assert re.search(rf"\b{name}_1\b", function), function
    assert not re.search(rf"\b{name}\b", function)


def test_codegen_s_own_identifiers_are_undefined_without_a_compiler(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """Rendered where no compiler is installed, the kernel's later compiler may define
    any name as a macro: codegen's own identifiers are undefined for the function's
    length with the names it declares, and the kernel builds after a preamble that
    defines them."""

    import subprocess

    from scorch._core import utils
    from scorch._core.compiler import compile_options as compile_options_module

    statement = CINLowerer().lower_IndexStmt(_scatter_product("i", "j"))
    build = utils._resolve_compile_options(None).build
    monkeypatch.setenv("CXX", "/nonexistent/scorch-test-compiler")
    compile_options_module.clear_build_snapshot_cache()
    try:
        cpp = LLIRLowerer().lower_llir(statement)
    finally:
        monkeypatch.undo()
        compile_options_module.clear_build_snapshot_cache()
    assert "fetch_add" in cpp
    for name in ("_start", "_end", "scorch_call"):
        assert f'#pragma push_macro("{name}")' in cpp, cpp
    source = (
        utils.jit_preamble_text()
        + "\n#define _start 7\n#define _end 7\n#define scorch_call 7\n"
        + cpp
    )
    (tmp_path / "kernel.cpp").write_text(source)
    built = subprocess.run(
        [
            build.cxx_compiler_path,
            "-std=c++17",
            "-fsyntax-only",
            *build.extra_cflags,
            "kernel.cpp",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert built.returncode == 0, built.stderr[-2000:]


@pytest.mark.parametrize("member_in_text", (False, True))
def test_a_member_named_like_a_macro_keeps_its_macro_without_a_compiler(
    member_in_text: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """``st_mtime`` is a member of ``struct stat`` that the C library spells through a
    macro (``st_mtim.tv_sec`` on glibc and on macOS). A function that declares a local
    ``st_mtime`` and reads the member, rendered where no compiler is installed, undefined
    the macro for its length and the member was not found. The member's word is no
    variable, so the local is renamed away from it, and the macro stays."""

    from scorch._core.compiler import compile_options as compile_options_module

    int64, auto = llir.DataType.INT64, llir.DataType.AUTO
    member = llir.MemberAccess(llir.Var("info", auto), "st_mtime")
    if member_in_text:
        setup = [
            llir.RawStmt("struct stat info{}; info.st_mtime = 17;", declares=("info",))
        ]
    else:
        setup = [
            llir.RawStmt("struct stat info{};", declares=("info",)),
            llir.Assign(member, llir.Literal(17, int64)),
        ]
    function = llir.Function(
        name="evaluate",
        args=[],
        body=[
            *setup,
            llir.VarInit(llir.Var("st_mtime", int64), member),
            llir.Return(llir.Var("st_mtime", int64)),
        ],
        return_type=int64,
    )
    monkeypatch.setenv("CXX", "/nonexistent/scorch-test-compiler")
    compile_options_module.clear_build_snapshot_cache()
    try:
        cpp = LLIRLowerer().lower_llir(function)
    finally:
        monkeypatch.undo()
        compile_options_module.clear_build_snapshot_cache()
    assert "int64_t st_mtime_1 = info.st_mtime;" in cpp, cpp
    assert 'push_macro("st_mtime")' not in cpp
    program = (
        "#include <cstdio>\n#include <cstdint>\n#include <sys/stat.h>\n"
        + cpp
        + '\nint main() { std::printf("%lld\\n", (long long)evaluate()); }\n'
    )
    assert _run_program(program, tmp_path) == "17"


def test_a_type_name_the_function_never_spells_can_name_a_variable(
    tmp_path: pathlib.Path,
) -> None:
    """``int size_t = 4;`` in a raw statement, which declares it, and a return of it: the
    function spells no type ``size_t``, so the variable keeps its name, as C++ allows. A
    function that spells the type (a ``size_t`` local) renames a variable of that name,
    which would hide the type there."""

    integer = llir.DataType.INT
    function = llir.Function(
        name="evaluate",
        args=[],
        body=[
            llir.RawStmt("int size_t = 4;", declares=("size_t",)),
            llir.Return(llir.Var("size_t", integer)),
        ],
        return_type=integer,
    )
    cpp = LLIRLowerer().lower_llir(function)
    assert "int size_t = 4;" in cpp and "return size_t;" in cpp, cpp
    program = (
        "#include <cstdio>\n"
        + cpp
        + '\nint main() { std::printf("%d\\n", evaluate()); }\n'
    )
    assert _run_program(program, tmp_path) == "4"

    spelled = llir.Function(
        name="evaluate",
        args=[],
        body=[
            llir.VarInit(llir.Var("size_t", integer), llir.Literal(4, integer)),
            llir.VarInit(
                llir.Var("count", llir.DataType.SIZE_T),
                llir.Literal(2, llir.DataType.SIZE_T),
            ),
            llir.Return(llir.Var("size_t", integer)),
        ],
        return_type=integer,
    )
    cpp = LLIRLowerer().lower_llir(spelled)
    assert "int size_t_1 = 4;" in cpp and "size_t count = 2;" in cpp, cpp
    program = (
        "#include <cstdio>\n#include <cstddef>\n"
        + cpp
        + '\nint main() { std::printf("%d\\n", evaluate()); }\n'
    )
    assert _run_program(program, tmp_path) == "4"


def test_the_type_names_of_every_coordinate_workspace_rank_are_type_names() -> None:
    """``DataType`` makes a rank-N coordinate workspace's member on demand
    (``coo_workspace<double, 6>``); the names its spelling looks up are recorded when a
    function holds it, and are among the type names of the listed members, so no new
    one can be chosen as a spelling."""

    from scorch._core.compiler.codegen import _TYPE_NAMES, _analyze_names

    rank_six = llir.DataType("coo_workspace<double, 6>")
    function = llir.Function(
        name="evaluate",
        args=[],
        body=[llir.VarDecl(llir.Var("w", rank_six))],
        return_type=llir.DataType.VOID,
    )
    # ``double`` is a keyword, which no variable can be named.
    assert _analyze_names(function).type_words == {"coo_workspace"}
    assert "coo_workspace" in _TYPE_NAMES


@pytest.mark.parametrize("name", ("ordinary", "π", "xπ"))
def test_an_index_named_like_a_unicode_macro_of_the_tuning_header_is_copied(
    name: str, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The optional tuning header defines a macro named like the caller's index, here
    with Unicode letters. Every lowering gives what it gives without the header: the
    macro inventory names the macro whole (``π``, ``xπ``), so codegen renames the
    loop variable."""

    import shutil

    from scorch._core import utils
    from scorch._core.compiler import compile_options

    shape, operands, reference = _copy_operands()
    plain = _every_lowering(_copy_2d("src", name, "j"), shape, operands)
    assert torch.equal(plain["shipped"], reference)

    package = tmp_path / "csrc"
    shutil.copytree(utils._NATIVE_RESOURCES, package)
    (package / "scorch_policy_tuned.h").write_text(
        "#define ordinary 7\n#define \u03c0 7\n#define x\u03c0 7\n", encoding="utf-8"
    )
    monkeypatch.setattr(utils, "_NATIVE_RESOURCES", package)
    monkeypatch.setattr(utils, "_packaged_header_memo", {})
    monkeypatch.setattr(utils, "_preamble_text_memo", None)
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "extensions"))
    compile_options.clear_build_snapshot_cache()
    try:
        tuned = _every_lowering(_copy_2d("src", name, "j"), shape, operands)
        inventory = utils.kernel_macro_names(utils._resolve_compile_options(None).build)
    finally:
        compile_options.clear_build_snapshot_cache()
    assert tuned.keys() == plain.keys()
    for lowering, result in plain.items():
        if isinstance(result, torch.Tensor):
            assert isinstance(tuned[lowering], torch.Tensor), (lowering, tuned)
            assert torch.equal(tuned[lowering], result), lowering
        else:
            assert tuned[lowering] == result, lowering
    assert name in inventory


@pytest.mark.perf
def test_reading_raw_text_takes_time_linear_in_its_length() -> None:
    """Each word of text codegen copies unchanged was read with copies of the text
    before and after it, so a raw statement of 16,384 calls took twelve times as long
    as one of 4,096 (thread CPU time). Four times the text now takes about four times
    as long; the bound leaves room for noise and is far below the sixteen a quadratic
    scan gives."""

    import statistics
    import time

    def median_render(calls: int) -> float:
        int64 = llir.DataType.INT64
        function = llir.Function(
            name="evaluate",
            args=[],
            body=[
                llir.VarInit(llir.Var("x", int64), llir.Literal(0, int64)),
                llir.RawStmt("sink(x); " * calls, add_semicolon=False),
            ],
            return_type=llir.DataType.VOID,
        )
        LLIRLowerer().lower_llir(function)
        times = []
        for _ in range(5):
            start = time.thread_time()
            LLIRLowerer().lower_llir(function)
            times.append(time.thread_time() - start)
        return statistics.median(times)

    assert median_render(16384) / median_render(4096) < 8.0


def _with_preamble_definitions(
    options: CompileOptions, definitions: dict
) -> CompileOptions:
    """``options`` with each name of ``definitions`` defined as its value at the end of
    the kernels' preamble, as a tuning header the build includes would."""

    import dataclasses

    text = "".join(f"#define {name} {value}\n" for name, value in definitions.items())
    return dataclasses.replace(
        options,
        build=dataclasses.replace(
            options.build,
            preamble_source=options.build.preamble_source + "\n" + text,
        ),
    )


_LOOKUP = "#include <cstdio>\nint lookup() { return 9; }\n"


def _lookup_beside_an_inner_lambda(inner_body) -> llir.Function:
    """A local lambda ``lookup`` returning 5, a lambda ``inner`` whose body is
    ``inner_body``, and ``inner() + lookup()`` with the second call naming the global
    ``lookup`` (9)."""

    integer, auto = llir.DataType.INT, llir.DataType.AUTO
    lookup = llir.LambdaDef(
        llir.Var("lookup", auto), [], [llir.Return(llir.Literal(5, integer))]
    )
    inner = llir.LambdaDef(llir.Var("inner", auto), [], inner_body)
    result = llir.BinOp(
        "+",
        llir.FunctionCall("inner", [], local_callable=True),
        llir.FunctionCall("lookup", [], local_callable=False),
    )
    return llir.Function(
        name="evaluate",
        args=[],
        body=[lookup, inner, llir.Return(result)],
        return_type=integer,
    )


def _inner_body(form: str) -> list:
    integer, auto = llir.DataType.INT, llir.DataType.AUTO
    saved = llir.Var("saved", integer)
    call = llir.FunctionCall("lookup", [], local_callable=None)
    if form == "typed, the call ahead of the declaration":
        return [
            llir.VarInit(saved, call),
            llir.VarInit(llir.Var("lookup", integer), llir.Literal(3, integer)),
            llir.Return(saved),
        ]
    if form == "typed, the call after the declaration":
        return [
            llir.LambdaDef(
                llir.Var("lookup", auto), [], [llir.Return(llir.Literal(3, integer))]
            ),
            llir.VarInit(saved, call),
            llir.Return(saved),
        ]
    if form == "raw, the call ahead of the declaration":
        return [
            llir.RawStmt(
                "int saved = lookup(); int lookup = 3; return saved;",
                declares=("saved", "lookup"),
                add_semicolon=False,
            )
        ]
    if form == "raw, the call after the declaration":
        return [
            llir.RawStmt(
                "auto lookup = [] { return 3; }; int saved = lookup(); return saved;",
                declares=("lookup", "saved"),
                add_semicolon=False,
            )
        ]
    if form == "raw, the declaration alone":
        return [
            llir.RawStmt("int lookup = 3;", declares=("lookup",), add_semicolon=False),
            llir.Return(llir.Var("lookup", integer)),
        ]
    assert form == "raw, another name"
    return [
        llir.RawStmt(
            "int saved = 4; return saved;", declares=("saved",), add_semicolon=False
        )
    ]


@pytest.mark.parametrize(
    "form, result",
    (
        ("typed, the call ahead of the declaration", "14"),
        ("typed, the call after the declaration", "12"),
        ("raw, the call ahead of the declaration", None),
        ("raw, the call after the declaration", None),
        ("raw, the declaration alone", "12"),
        ("raw, another name", "13"),
    ),
)
def test_a_raw_statement_s_use_ahead_of_its_declaration_means_the_variable_outside(
    form: str, result, tmp_path: pathlib.Path
) -> None:
    """C++ looks a name up where it is used: in ``int saved = lookup(); int lookup =
    3;`` the call means the enclosing lambda ``lookup``, which the call of the global
    ``lookup`` beside it renames. A raw statement lists the names it declares but not
    where it declares them, so a name it spells more than once (its declaration and a
    use) may mean the variable outside: that variable keeps its name, and the function
    is refused where it cannot. The renaming had made the raw call reach the global
    (9 + 9 = 18 for 5 + 9 = 14). Typed statements say where each name is declared, and
    give C++'s answer."""

    function = _lookup_beside_an_inner_lambda(_inner_body(form))
    if result is None:
        with pytest.raises(CodegenError) as refused:
            LLIRLowerer().lower_llir(function)
        assert defect_code(refused.value) == "generated_name_collision"
        return
    cpp = LLIRLowerer().lower_llir(function)
    program = _LOOKUP + cpp + '\nint main() { std::printf("%d\\n", evaluate()); }\n'
    assert _run_program(program, tmp_path) == result


@pytest.mark.parametrize("compiler", ("available", "missing"))
def test_a_fresh_spelling_is_no_member_the_function_names(
    compiler: str, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """``size_1`` is a member of ``p`` and, after the class, a macro for ``primary``:
    ``p.size_1`` reads 3. Rendered without a compiler, a local ``size`` (also a member's
    name, so renamed) took the spelling ``size_1``, which was then undefined as a macro
    around the function: ``p.size_1`` read the member itself, 7, and the function
    returned 10 for 6. A fresh spelling is now no member, class or namespace the
    function names either."""

    from scorch._core.compiler import compile_options as compile_options_module

    integer, auto = llir.DataType.INT, llir.DataType.AUTO
    p = llir.Var("p", auto)
    size = llir.Var("size", integer)
    function = llir.Function(
        name="evaluate",
        args=[],
        body=[
            llir.RawStmt("Pair p{};", declares=("p",), add_semicolon=False),
            llir.VarInit(size, llir.Literal(1, integer)),
            llir.Return(
                llir.BinOp(
                    "+",
                    llir.BinOp("+", size, llir.MemberAccess(p, "size")),
                    llir.MemberAccess(p, "size_1"),
                )
            ),
        ],
        return_type=integer,
    )
    if compiler == "missing":
        monkeypatch.setenv("CXX", "/nonexistent/scorch-test-compiler")
    compile_options_module.clear_build_snapshot_cache()
    try:
        cpp = LLIRLowerer().lower_llir(function)
    finally:
        monkeypatch.undo()
        compile_options_module.clear_build_snapshot_cache()
    if compiler == "missing":
        assert 'push_macro("size_1")' not in cpp, cpp
    program = (
        "#include <cstdio>\n"
        "struct Pair { int size = 2; int primary = 3; int size_1 = 7; };\n"
        "#define size_1 primary\n"
        + cpp
        + '\nint main() { std::printf("%d\\n", evaluate()); }\n'
    )
    assert _run_program(program, tmp_path) == "6"


@pytest.mark.parametrize(
    "text, refused",
    (
        ("/* choose() */", False),
        ("// choose()\n", False),
        ('(void)"choose()";', False),
        ('(void)u8R"x(choose())x";', False),
        ("(void)choose();", True),
        ("(void)cho\\\nose();", True),
    ),
)
def test_a_comment_or_a_literal_names_nothing(
    text: str, refused: bool, tmp_path: pathlib.Path
) -> None:
    """A raw statement beside a local ``choose`` and a call of the global ``choose``
    (1): a comment or a string literal that spells ``choose()`` calls nothing, and the
    function returns 1; it was refused as text that reads the local. A real call, also
    one spelled across a line splice, still reads it, so the function is refused (the
    local must be renamed and the text cannot be)."""

    auto, integer = llir.DataType.AUTO, llir.DataType.INT
    function = llir.Function(
        name="evaluate",
        args=[],
        body=[
            llir.VarInit(
                llir.Var("choose", auto),
                llir.FunctionCall("make_choice", [], local_callable=False),
            ),
            llir.RawStmt(text, add_semicolon=False),
            llir.Return(llir.FunctionCall("choose", [], local_callable=False)),
        ],
        return_type=integer,
    )
    if refused:
        with pytest.raises(CodegenError) as refusal:
            LLIRLowerer().lower_llir(function)
        assert defect_code(refusal.value) == "generated_name_collision"
        return
    cpp = LLIRLowerer().lower_llir(function)
    program = _CHOICE + cpp + '\nint main() { std::printf("%d\\n", evaluate()); }\n'
    assert _run_program(program, tmp_path) == "1"


def test_the_lexemes_of_text_are_c_plus_plus_tokens() -> None:
    """An identifier goes on over a combining mark, ``$`` and universal character
    names, and is read as the identifier it spells; comments are left out, a literal
    is one lexeme, and a line splice joins its lines."""

    from scorch._core.compiler.codegen import _LITERAL_LEXEME, _text_lexemes, _words

    assert _text_lexemes("q́ + x\\u0301y - $a::b->c.d") == [
        "q́",
        "+",
        "x\\u0301y",
        "-",
        "$a",
        "::",
        "b",
        "->",
        "c",
        ".",
        "d",
    ]
    assert _text_lexemes("a /* b() */ c // d()\n e") == ["a", "c", "e"]
    assert _text_lexemes('f(u8"g()", L\'h\', R"z(i)" j)z", 1\'000)') == [
        "f",
        "(",
        _LITERAL_LEXEME,
        ",",
        _LITERAL_LEXEME,
        ",",
        _LITERAL_LEXEME,
        ",",
        "1'000",
        ")",
    ]
    assert _text_lexemes("lo\\\nok") == ["look"]
    assert _words("x\\u0301 \\u{3C0}z \\N{GREEK SMALL LETTER PI}w") == {
        "x́",
        "πz",
        "πw",
    }


@pytest.mark.parametrize(
    "name, spelled",
    (
        ("q́", "q́"),
        ("q́", "q\\u0301"),
        ("π", "π"),
        ("xπ", "x\\N{GREEK SMALL LETTER PI}"),
        ("℘key", "℘key"),
        ("℮key", "℮key"),
    ),
)
def test_text_reading_an_identifier_with_a_combining_mark_reads_its_variable(
    name: str, spelled: str, tmp_path: pathlib.Path
) -> None:
    """``q`` with a combining acute accent is one identifier for the compiler and for
    the macro inventory. With a macro of that name defined as 0, the typed declaration
    of a local of that name was renamed, but a raw statement's read of it was taken
    for ``q`` and an accent, and read the macro: the function returned 0 for 7. The
    read is now of the local, which cannot be renamed in the text, so the function is
    refused; a typed read is renamed with the local."""

    from scorch._core.compiler import compile_options as compile_options_module

    options = _with_preamble_definitions(CompileOptions.from_environment(), {name: 0})
    integer = llir.DataType.INT
    declaration = llir.VarInit(llir.Var(name, integer), llir.Literal(7, integer))
    compile_options_module.clear_build_snapshot_cache()
    try:
        with pytest.raises(CodegenError) as refused:
            LLIRLowerer(options).lower_llir(
                llir.Function(
                    name="evaluate",
                    args=[],
                    body=[declaration, llir.RawStmt(f"return {spelled};")],
                    return_type=integer,
                )
            )
        typed = LLIRLowerer(options).lower_llir(
            llir.Function(
                name="evaluate",
                args=[],
                body=[declaration, llir.Return(llir.Var(name, integer))],
                return_type=integer,
            )
        )
    finally:
        compile_options_module.clear_build_snapshot_cache()
    assert defect_code(refused.value) == "generated_name_collision"
    program = (
        f"#include <cstdio>\n#define {name} 0\n"
        + typed
        + '\nint main() { std::printf("%d\\n", evaluate()); }\n'
    )
    assert _run_program(program, tmp_path) == "7"


@pytest.mark.parametrize("workspace", ("q́", "π", "℘key", "℮key"))
def test_a_workspace_named_like_a_unicode_macro_computes_the_product(
    workspace: str,
) -> None:
    """A workspace named ``q`` with a combining accent, which a macro of the kernel's
    translation unit also names, did not build: text naming the workspace was read as
    ``q`` and an accent. It is now read whole, and the direct path lowers the
    statement again with the workspace renamed."""

    from scorch._core.compiler import compile_options as compile_options_module

    options = _with_preamble_definitions(
        CompileOptions.from_environment(), {workspace: 0}
    )
    _, reference = _scatter_operands()
    compile_options_module.clear_build_snapshot_cache()
    try:
        result, _ = _run_scatter("i", "j", options, workspace)
    finally:
        compile_options_module.clear_build_snapshot_cache()
    torch.testing.assert_close(result, reference, rtol=1e-12, atol=1e-12)


def _interface_identifiers(cpp: str) -> set:
    """The identifiers a kernel's interface table and entry point spell outside their
    literals, less C++'s keywords, the standard integer types and the headers' own
    macros."""

    from scorch._core.compiler.codegen import _is_word, _text_lexemes

    table = "\n".join(
        line
        for line in cpp[cpp.index(KERNEL_INTERFACE_HEADING) :].split("\n")
        if not line.startswith("#")
    )
    return {
        lexeme
        for lexeme in _text_lexemes(table)
        if _is_word(lexeme)
        and lexeme not in llir.CPP_KEYWORDS
        and lexeme not in ("int32_t", "int64_t")
        and lexeme not in ("SCORCH_KERNEL_ABI_VERSION", "SCORCH_KERNEL_EXPORT")
    }


def test_the_interface_s_fixed_names_are_every_name_its_headers_give_it() -> None:
    """Every identifier a kernel's interface spells is one codegen writes itself (an
    array, the entry point's parameter), the kernel's function, or a name the package's
    headers fix (``KERNEL_INTERFACE_NAMES``), which is undefined as a macro around it
    where it is one."""

    from scorch._core.compiler.codegen import KERNEL_INTERFACE_NAMES

    statement = CINLowerer().lower_IndexStmt(_scatter_product("i", "j"))
    words = _interface_identifiers(LLIRLowerer().lower_llir(statement))
    own = {word for word in words if word.startswith("scorch_interface_")} | {"call"}
    assert own - {"call"} and "call" in words
    # The scatter product's operands are float64.
    assert words - own == set(KERNEL_INTERFACE_NAMES) | {
        "evaluate",
        "SCORCH_KERNEL_FLOAT64",
    }


@pytest.mark.parametrize("regblock_enabled", (False, True))
@pytest.mark.parametrize("replacement", ("7", "another identifier"))
def test_the_kernel_interface_is_no_macro_of_the_kernel(
    replacement: str, regblock_enabled: bool
) -> None:
    """Each identifier of a kernel's interface table and entry point defined as a macro
    after the package's headers: a macro named like an array of the table broke the
    build, and one naming ``scorch_kernel_run`` as another identifier gave a library
    scorch_ops refused (``jit_kernel_interface_invalid``). The table's own names avoid
    the translation unit's macros, and the names the headers fix are undefined around
    the function and its interface; the kernel builds, loads and computes the
    product."""

    from scorch._core.compiler import compile_options as compile_options_module

    options = CompileOptions.from_environment().with_regblock_enabled(regblock_enabled)
    statement = CINLowerer().lower_IndexStmt(_scatter_product("i", "j"))
    names = sorted(_interface_identifiers(LLIRLowerer().lower_llir(statement)))
    assert "scorch_kernel_run" in names and "scorch_kernel_interface" in names
    options = _with_preamble_definitions(
        options,
        {
            name: "7" if replacement == "7" else f"{name}_replaced_by_a_macro"
            for name in names
        },
    )
    _, reference = _scatter_operands()
    compile_options_module.clear_build_snapshot_cache()
    try:
        result, source = _run_scatter("i", "j", options)
    finally:
        compile_options_module.clear_build_snapshot_cache()
    torch.testing.assert_close(result, reference, rtol=1e-12, atol=1e-12)
    assert '#pragma push_macro("scorch_kernel_run")' in source


def test_the_kernel_interface_survives_any_macro_without_a_compiler(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """Rendered where no compiler is installed, the kernel's later compiler may define
    any name as a macro: every identifier of the interface is undefined for its length,
    and the library built after a preamble that defines them all exports the two
    symbols scorch_ops looks up."""

    import subprocess

    from scorch._core import utils
    from scorch._core.compiler import compile_options as compile_options_module

    statement = CINLowerer().lower_IndexStmt(_scatter_product("i", "j"))
    build = utils._resolve_compile_options(None).build
    monkeypatch.setenv("CXX", "/nonexistent/scorch-test-compiler")
    compile_options_module.clear_build_snapshot_cache()
    try:
        cpp = LLIRLowerer().lower_llir(statement)
    finally:
        monkeypatch.undo()
        compile_options_module.clear_build_snapshot_cache()
    names = sorted(_interface_identifiers(cpp))
    defines = "".join(f"#define {name} {name}_replaced_by_a_macro\n" for name in names)
    (tmp_path / "kernel.cpp").write_text(utils.jit_preamble_text() + defines + cpp)
    built = subprocess.run(
        [
            build.cxx_compiler_path,
            "-std=c++17",
            "-fPIC",
            "-c",
            *build.extra_cflags,
            "-o",
            "kernel.o",
            "kernel.cpp",
        ],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert built.returncode == 0, built.stderr[-2000:]
    symbols = subprocess.run(
        ["nm", "-g", "kernel.o"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    for symbol in ("scorch_kernel_run", "scorch_kernel_interface"):
        assert re.search(rf"\b_?{symbol}\b", symbols), symbols


@pytest.mark.parametrize(
    "text, result",
    (
        ('static_cast<void>(R"d"(//)d""); return lookup();', None),
        ('static_cast<void>(R"X(one)X\\\n" // )X"); return lookup();', None),
        ("// a comment\rreturn lookup();", None),
        ("return 5; // a comment \\ \nreturn lookup();", "14"),
        ('static_cast<void>(R"d"(return lookup();)d""); return 5;', "14"),
    ),
    ids=(
        "quote in a raw string's delimiter",
        "line splice in a raw string's body",
        "carriage return ending a comment",
        "white space before a line splice",
        "a call inside a raw string",
    ),
)
def test_raw_text_is_read_where_the_compiler_reads_code(
    text: str, result, tmp_path: pathlib.Path
) -> None:
    """A raw statement in a lambda beside a local lambda ``lookup`` (5) and a call of the
    global ``lookup`` (9). Where the text calls ``lookup`` the local keeps its name, and
    the function is refused; the text was taken for a comment or a literal there, the
    local was renamed, and the raw call reached the global (18 for 14): a raw string's
    delimiter may hold a double quote, its body keeps its line splices, and a carriage
    return alone ends a line. Where the compiler sees no call (a comment that a splice
    after white space continues, a call inside a raw string), the function returns
    14."""

    function = _lookup_beside_an_inner_lambda([llir.RawStmt(text, add_semicolon=False)])
    if result is None:
        with pytest.raises(CodegenError) as refused:
            LLIRLowerer().lower_llir(function)
        assert defect_code(refused.value) == "generated_name_collision"
        return
    cpp = LLIRLowerer().lower_llir(function)
    program = _LOOKUP + cpp + '\nint main() { std::printf("%d\\n", evaluate()); }\n'
    assert _run_program(program, tmp_path) == result


def _entry_point_output(
    prefix: str,
    body: list,
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    compiler: str,
) -> str:
    """Render a kernel whose function runs ``body`` with ``prefix`` after the package's
    preamble (with the build's compiler, or where none is installed), build it with the
    preamble, ``prefix`` and a ``main`` that calls ``scorch_kernel_run``, and return
    what it prints: the entry point's status and the value ``record`` was given."""

    import dataclasses

    from scorch._core.compiler import compile_options as compile_options_module

    options = CompileOptions.from_environment()
    function = llir.Function(
        name="evaluate",
        args=[llir.Var(llir.KERNEL_CALL, llir.DataType.CONST_PTR_SCORCH_KERNEL_CALL)],
        body=body,
        return_type=llir.DataType.VOID,
        interface=llir.KernelInterface("evaluate", "SCORCH_KERNEL_FLOAT32", (), (), (), ()),
    )
    if compiler == "missing":
        monkeypatch.setenv("CXX", "/nonexistent/scorch-test-compiler")
        compile_options_module.clear_build_snapshot_cache()
        try:
            cpp = LLIRLowerer().lower_llir(function)
        finally:
            monkeypatch.undo()
            compile_options_module.clear_build_snapshot_cache()
    else:
        with_prefix = dataclasses.replace(
            options,
            build=dataclasses.replace(
                options.build, preamble_source=options.build.preamble_source + prefix
            ),
        )
        compile_options_module.clear_build_snapshot_cache()
        try:
            cpp = LLIRLowerer(with_prefix).lower_llir(function)
        finally:
            compile_options_module.clear_build_snapshot_cache()
    main = (
        "\nint main() {\n"
        "  ScorchKernelRuntime runtime{};\n"
        "  runtime.thread_ceiling = 1;\n"
        "  ScorchKernelCall input{};\n"
        "  input.runtime = &runtime;\n"
        "  int status = scorch_kernel_run(&input);\n"
        '  std::printf("%d %d\\n", status, seen);\n'
        "}\n"
    )
    program = options.build.preamble_source + prefix + cpp + main
    return _run_openmp_program(program, tmp_path)


_RECORDER = (
    "#include <cstdio>\nstatic int seen = 0;\nstatic void record(int n) { seen = n; }\n"
)


@pytest.mark.parametrize("compiler", ("available", "missing"))
def test_a_member_named_like_the_kernel_s_function_keeps_its_macro(
    compiler: str, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """``#define evaluate primary`` after a class with members ``evaluate`` (7) and
    ``primary`` (3): ``pair.evaluate`` reads 3. The function is named ``evaluate``, and
    undefining that macro for the whole definition to keep the name made the body read
    7. The name is undefined for the declarator alone."""

    prefix = (
        _RECORDER
        + "struct Fields { int evaluate = 7; int primary = 3; } pair;\n"
        + "#define evaluate primary\n"
    )
    body = [
        llir.FunctionCallStmt(
            "record",
            [llir.MemberAccess(llir.Var("pair", llir.DataType.AUTO), "evaluate")],
        )
    ]
    assert _entry_point_output(prefix, body, tmp_path, monkeypatch, compiler) == "0 3"


@pytest.mark.parametrize(
    "spelling", ("scorch_call", "scorch_\\\ncall", "scorch_\\ \ncall")
)
def test_a_raw_read_of_a_global_named_like_the_parameter_reads_the_global(
    spelling: str, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """A global null pointer ``scorch_call`` read by raw text: the parameter takes
    another name, and the read sees the global (5). Spelled across a line splice, the
    name was not among the words the parameter's spelling avoids, the parameter took
    it, and the read saw the parameter (9)."""

    prefix = _RECORDER + "static const ScorchKernelCall* scorch_call = nullptr;\n"
    body = [llir.RawStmt(f"record(({spelling} == nullptr) ? 5 : 9)")]
    assert (
        _entry_point_output(prefix, body, tmp_path, monkeypatch, "available") == "0 5"
    )


def _install_tuning_header(
    text: str, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Make ``text`` the package's optional tuning header, in a copy of the package's
    headers, with fresh build snapshots and an empty kernel cache."""

    import shutil

    from scorch._core import utils
    from scorch._core.compiler import compile_options

    package = tmp_path / "csrc"
    shutil.copytree(utils._NATIVE_RESOURCES, package)
    (package / "scorch_policy_tuned.h").write_text(text, encoding="utf-8")
    monkeypatch.setattr(utils, "_NATIVE_RESOURCES", package)
    monkeypatch.setattr(utils, "_packaged_header_memo", {})
    monkeypatch.setattr(utils, "_preamble_text_memo", None)
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "extensions"))
    compile_options.clear_build_snapshot_cache()


@pytest.mark.parametrize(
    "definition",
    (
        "UNRELATED 2",
        "run tuned_run",
        "scorch_kernel tuned_scorch_kernel",
        "SCORCH_KERNEL_FLOAT32 SCORCH_KERNEL_FLOAT64",
        "ScorchKernelCall TunedKernelCall",
    ),
)
def test_a_tuning_header_macro_leaves_the_kernel_s_interface_whole(
    definition: str, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The tuning header is expanded ahead of kernel_runtime.h's declarations, so a
    macro there named ``scorch_kernel::run`` ``tuned_run`` while the entry point,
    which undefines the macro, asked for ``run``; a macro of a dtype tag made the
    interface say float64 for float32 operands. kernel_runtime.h now undefines the
    names generated code spells for its own length, and the public dot product of two
    compressed float32 vectors gives PyTorch's 13.5."""

    from scorch._core.compiler import compile_options

    _install_tuning_header(f"#define {definition}\n", tmp_path, monkeypatch)
    a = torch.tensor([0, 1.5, 0, 2, 0.5], dtype=torch.float32)
    b = torch.arange(1, 6, dtype=torch.float32)
    try:
        with scorch.timing() as timing:
            value = scorch.einsum(
                "i,i->",
                STensor.from_torch(a).to_sparse("s"),
                STensor.from_torch(b).to_sparse("s"),
            )
    finally:
        compile_options.clear_build_snapshot_cache()
    assert _kernel_library(timing).is_file()
    assert value.to_torch(layout=torch.strided).item() == torch.dot(a, b).item() == 13.5


def test_the_runtime_header_undefines_every_name_generated_code_spells() -> None:
    """kernel_runtime.h undefines, from the tuning header to its own end, each name the
    kernel's interface and entry point spell (``KERNEL_INTERFACE_NAMES``, the element
    type tags), and restores each in the reverse order."""

    from scorch._core import utils
    from scorch._core.compiler.codegen import _KERNEL_DTYPE_NAMES, KERNEL_INTERFACE_NAMES

    text = utils.native_resource_text("kernel_runtime.h")
    pushed = re.findall(r'#pragma push_macro\("(\w+)"\)\n#undef (\w+)\n', text)
    assert all(name == undefined for name, undefined in pushed)
    names = [name for name, _ in pushed]
    popped = re.findall(r'#pragma pop_macro\("(\w+)"\)', text)
    assert popped == names[::-1]
    assert set(KERNEL_INTERFACE_NAMES) | _KERNEL_DTYPE_NAMES <= set(names)
    assert text.index('#pragma push_macro("run")') > text.index("scorch_policy.h")


def test_a_raw_statement_s_declarations_take_time_linear_in_their_number() -> None:
    """Each word of a raw statement was looked for in its list of declarations, so a
    statement declaring 8,192 variables took about forty times as long to read as one
    declaring 1,024. The declarations are a set; eight times as many now take less
    than sixteen times as long (thread CPU time, the median of five)."""

    import statistics
    import time

    from scorch._core.compiler.codegen import _analyze_names

    def median_read(count: int) -> float:
        names = tuple(f"slot_{position}" for position in range(count))
        function = llir.Function(
            name="evaluate",
            args=[],
            body=[
                llir.RawStmt(
                    " ".join(f"int {name};" for name in names),
                    declares=names,
                    add_semicolon=False,
                )
            ],
            return_type=llir.DataType.VOID,
        )
        _analyze_names(function)
        times = []
        for _ in range(5):
            start = time.thread_time()
            _analyze_names(function)
            times.append(time.thread_time() - start)
        return statistics.median(times)

    assert median_read(8192) / median_read(1024) < 16.0


def _copy_3x3(row: str, column: str):
    x = torch.arange(1, 10, dtype=torch.float32).reshape(3, 3)
    r, c = IndexVar(row), IndexVar(column)
    source = TensorVar("x", fmt="dd", dtype=torch.float32)
    result = TensorVar("out", fmt="dd", dtype=torch.float32)
    return x, ForAll(r, ForAll(c, TensorAssign(result[r, c], source[r, c])))


@pytest.mark.parametrize("macro", ("inner_col pout0", "inner_col(x) pout0"))
def test_a_macro_the_inventory_misses_leaves_the_kernel_its_names(
    macro: str, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A macro of the kernel's translation unit that the inventory does not list (a
    header defines it only beside the real build directory) names the inner index:
    the object-like macro replaced the index's name in its declaration and uses, and a
    3x3 copy gave a diagonal matrix. Each name the kernel's function declares is
    undefined as a macro for its length, so the copy and the transpose are the
    matrix's, with a function-like macro of that name too, which a check that the name
    is no macro had refused though it never expands there."""

    from scorch._core.compiler import codegen

    _install_tuning_header(f"#define {macro}\n", tmp_path, monkeypatch)
    listed = codegen._kernel_macro_names

    def without_the_macro(analysis, options):
        names = listed(analysis, options)
        return None if names is None else frozenset(names - {"inner_col"})

    monkeypatch.setattr(codegen, "_kernel_macro_names", without_the_macro)
    x = torch.arange(1, 10, dtype=torch.float32).reshape(3, 3)
    for transposed in (False, True):
        r, c = IndexVar("outer_row"), IndexVar("inner_col")
        source = TensorVar("x", fmt="dd", dtype=torch.float32)
        result = TensorVar("out", fmt="dd", dtype=torch.float32)
        read = source[c, r] if transposed else source[r, c]
        statement = ForAll(r, ForAll(c, TensorAssign(result[r, c], read)))
        computed = lower_and_exec_cin(statement, [3, 3], STensor.from_torch(x))
        assert torch.equal(computed.to_torch(layout=torch.strided), x.T if transposed else x)


@pytest.mark.parametrize("macro", ("inner_col pout0", "inner_col(x) pout0"))
def test_a_macro_defined_beside_the_real_build_directory_never_changes_the_result(
    macro: str, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The tuning header defines ``inner_col`` only where a file three directories
    above the kernel's main.cpp exists, as it does in the kernel cache and not where
    the build's macros are listed. The copy is the matrix; it was a diagonal matrix."""

    _install_tuning_header(
        '#if __has_include("../../../site_marker.h")\n' f"#define {macro}\n#endif\n",
        tmp_path,
        monkeypatch,
    )
    (tmp_path / "extensions").mkdir()
    (tmp_path / "extensions" / "site_marker.h").write_text("\n")
    x, statement = _copy_3x3("outer_row", "inner_col")
    result = lower_and_exec_cin(statement, [3, 3], STensor.from_torch(x))
    assert torch.equal(result.to_torch(layout=torch.strided), x)


@pytest.mark.parametrize(
    "name, bound",
    (("rows", None), ("compressed_row_offsets_input", 0.5)),
)
def test_an_array_parameter_s_name_is_read_in_time_linear_in_its_length(
    name: str, bound, tmp_path: pathlib.Path
) -> None:
    """A parameter spelled ``<name>[4]`` is checked against the pattern of one
    identifier, whose runs of characters it matched in many ways: the failed match at
    ``[`` took twice as long for each added character (0.62 s for a name of 26, about
    2.5 s for this one of 28). Each run is now one repetition. The function returns its
    array's first element, with a short name and a descriptive one."""

    import time

    integer = llir.DataType.INT
    function = llir.Function(
        name="evaluate",
        args=[llir.Var(f"{name}[4]", integer)],
        body=[llir.RawStmt(f"return {name}[0];", add_semicolon=False)],
        return_type=integer,
    )
    start = time.thread_time()
    cpp = LLIRLowerer().lower_llir(function)
    if bound is not None:
        assert time.thread_time() - start < bound
    program = (
        "#include <cstdio>\n"
        + cpp
        + '\nint main() { int rows[4] = {7, 0, 0, 0}; std::printf("%d\\n", '
        + "evaluate(rows)); }\n"
    )
    assert _run_program(program, tmp_path) == "7"


def test_the_identifier_pattern_accepts_what_one_character_at_a_time_accepts() -> None:
    """The pattern of one identifier reads each run of characters between universal
    character names as one repetition. On 20,000 random texts of up to ten characters
    (ASCII letters, digits and punctuation, universal character names, white space,
    U+180E and letters outside ASCII), it accepts a text whole exactly where a pattern
    that takes one character, digit or universal character name at a time does."""

    import random

    from scorch._core.compiler import codegen

    character = rf"(?:{codegen._IDENTIFIER_START}|{codegen._UNIVERSAL_CHARACTER_NAME})"
    one_at_a_time = re.compile(rf"{character}(?:[0-9]|{character})*")
    unrolled = re.compile(codegen._IDENTIFIER)
    pieces = [
        *"aZ_$09[]().:+-'\\" + '"',
        " ",
        "\t",
        "\u180e",
        "\u00a0",
        "\u2118",
        "\u03c0",
        "\\u03C0",
        "\\U0001F600",
        "\\u12",
        "\\u{3C0}",
        "\\N{GREEK SMALL LETTER PI}",
    ]
    generator = random.Random(20261205)
    accepted = 0
    for _ in range(20000):
        text = "".join(
            generator.choice(pieces) for _ in range(generator.randint(1, 10))
        )
        expected = one_at_a_time.fullmatch(text) is not None
        assert (unrolled.fullmatch(text) is not None) == expected, text
        accepted += expected
    assert accepted > 1000


@pytest.mark.parametrize(
    "macro, text, result",
    (
        ("#define LOOKUP() lookup()", "return LOOKUP();", None),
        ("#define LOOKUP lookup", "return LOOKUP();", None),
        ("#define FIVE() 5", "return FIVE();", None),
        ("#define FIVE() 5", "return 5;", "14"),
        ("", "return\u180elookup();", None),
    ),
)
def test_raw_text_spelling_a_macro_may_read_any_variable_in_scope(
    macro: str, text: str, result, tmp_path: pathlib.Path
) -> None:
    """A raw statement in a lambda beside a local lambda ``lookup`` (5) and a call of the
    global ``lookup`` (9). Its text spells a macro that expands to ``lookup()``: the
    local was renamed for the global call, and the raw call reached the global (18 for
    14). A variable in scope where raw text spells a macro is read by it, so the
    function is refused. The macro inventory lists names, not replacement lists, so a
    macro that expands to no variable's name (``FIVE()``) is refused too; text that
    spells no macro leaves the renaming, which gives 14. U+180E between ``return`` and
    the call is white space to Clang: the call is read, and the function is
    refused."""

    from scorch._core.compiler import compile_options as compile_options_module

    options = _with_preamble_definitions(CompileOptions.from_environment(), {})
    if macro:
        import dataclasses

        options = dataclasses.replace(
            options,
            build=dataclasses.replace(
                options.build,
                preamble_source=options.build.preamble_source + "\n" + macro + "\n",
            ),
        )
    function = _lookup_beside_an_inner_lambda([llir.RawStmt(text, add_semicolon=False)])
    compile_options_module.clear_build_snapshot_cache()
    try:
        if result is None:
            with pytest.raises(CodegenError) as refused:
                LLIRLowerer(options).lower_llir(function)
            assert defect_code(refused.value) == "generated_name_collision"
            return
        cpp = LLIRLowerer(options).lower_llir(function)
    finally:
        compile_options_module.clear_build_snapshot_cache()
    program = (
        _LOOKUP
        + macro
        + "\n"
        + cpp
        + '\nint main() { std::printf("%d\\n", evaluate()); }\n'
    )
    assert _run_program(program, tmp_path) == result


_SELF_CALL = (
    "#include <cstdio>\n"
    "static int count = 0, seen = 0;\n"
    "static bool again() { return count++ == 0; }\n"
    "static void leaf() { seen = 5; }\n"
    "static void primary(const ScorchKernelCall*) { seen = 9; }\n"
)


@pytest.mark.parametrize("compiler", ("available", "missing"))
@pytest.mark.parametrize("macro", ("", "#define evaluate primary\n"))
def test_a_typed_call_of_the_kernel_s_function_by_its_name_calls_it(
    macro: str, compiler: str, monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """The kernel's function ``evaluate`` calls itself once by a typed call and then
    ``leaf`` (5); ``primary`` would record 9. With ``#define evaluate primary``, the
    call reached ``primary`` once the name was undefined for the declarator alone. The
    function's name is codegen's own: where a macro or another word of the function
    spells it, the function and its calls of itself take a fresh spelling, which is
    undefined for the function's length."""

    call = llir.Var(llir.KERNEL_CALL, llir.DataType.CONST_PTR_SCORCH_KERNEL_CALL)
    body = [
        llir.IfThenElse(
            cond=llir.FunctionCall("again", [], local_callable=False),
            then_body=[llir.FunctionCallStmt("evaluate", [call])],
            else_body=[llir.FunctionCallStmt("leaf", [], local_callable=False)],
        )
    ]
    output = _entry_point_output(
        _SELF_CALL + macro, body, tmp_path, monkeypatch, compiler
    )
    assert output == "0 5"


@pytest.mark.parametrize(
    "definition",
    (
        "UNRELATED=2",
        "SCORCH_KERNEL_FLOAT32=TunedFloatTag",
        "SCORCH_KERNEL_FAILED_CHECK=TunedFailure",
        "ScorchKernelRuntime=TunedRuntime",
    ),
)
def test_a_compiler_command_macro_leaves_the_kernel_s_interface_whole(
    definition: str, tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A macro of an ABI name defined on the compiler's command line replaced the name
    in kernel_abi.h's declaration, which kernel_runtime.h's and the interface's
    undefined uses then did not find. kernel_abi.h undefines its names for its own
    length too, and the public dot product of two compressed float32 vectors gives
    13.5 through a generated kernel."""

    from scorch._core import utils
    from scorch._core.compiler import compile_options

    compiler = tmp_path / "compiler"
    real = utils._resolve_compile_options(None).build.cxx_compiler_path
    compiler.write_text(f'#!/bin/sh\nexec "{real}" -D{definition} "$@"\n')
    compiler.chmod(0o700)
    monkeypatch.setenv("CXX", str(compiler))
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(tmp_path / "extensions"))
    compile_options.clear_build_snapshot_cache()
    a = torch.tensor([0, 1.5, 0, 2, 0.5], dtype=torch.float32)
    b = torch.arange(1, 6, dtype=torch.float32)
    try:
        with scorch.timing() as timing:
            value = scorch.einsum(
                "i,i->",
                STensor.from_torch(a).to_sparse("s"),
                STensor.from_torch(b).to_sparse("s"),
            )
    finally:
        monkeypatch.undo()
        compile_options.clear_build_snapshot_cache()
    assert _kernel_library(timing).is_file()
    assert value.to_torch(layout=torch.strided).item() == 13.5


def test_the_abi_header_undefines_every_name_it_declares() -> None:
    """kernel_abi.h undefines, for its own length, each type and tag it declares that
    kernel_runtime.h or generated code spells, and restores each in the reverse
    order."""

    from scorch._core import utils

    text = utils.native_resource_text("kernel_abi.h")
    pushed = re.findall(r'#pragma push_macro\("(\w+)"\)\n#undef (\w+)\n', text)
    assert all(name == undefined for name, undefined in pushed)
    names = [name for name, _ in pushed]
    assert re.findall(r'#pragma pop_macro\("(\w+)"\)', text) == names[::-1]
    declared = set(re.findall(r"\b(ScorchKernel\w+|SCORCH_KERNEL_[A-Z0-9_]+)\b", text))
    macros = set(re.findall(r"#define (\w+)", text))
    assert declared - macros == set(names)
