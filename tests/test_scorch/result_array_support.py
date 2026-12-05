"""Structural checks of a generated kernel's reads through its call and of its result
arrays, as csrc/kernel_runtime.h spells them and scorch._core.compiler.torch_cpp_abi builds
them in LLIR.

A result array is two statements::

    ::scorch_array <X>_array = ::scorch_array_empty<T>(scorch_call, <count>);
    T* <X>_data = <X>_array.data<T>();

The first asks scorch_ops for ``count`` elements of ``T`` (a torch tensor there); the
second takes its first element. Each check below requires every node and field of its
statement but the parts the caller names, and returns those for the caller to check.
"""

from __future__ import annotations

from typing import Tuple, cast

from scorch._core.compiler import llir  # type: ignore[import-untyped]

KERNEL_CALL = llir.KERNEL_CALL


def _assert_plain_var(
    expression: object, name: str, data_type: llir.DataType
) -> llir.Var:
    assert type(expression) is llir.Var, expression
    variable = cast(llir.Var, expression)
    assert variable.name == name
    assert variable.type is data_type
    assert variable.is_ptr is False
    assert variable.is_restrict is False
    assert variable.tensor_access is None
    return variable


def assert_kernel_call(expression: object) -> llir.Var:
    """``scorch_call``: the kernel function's one parameter, as a fresh plain variable."""

    return _assert_plain_var(
        expression, KERNEL_CALL, llir.DataType.CONST_PTR_SCORCH_KERNEL_CALL
    )


def assert_helper_call(
    expression: object,
    name: str,
    template_args: Tuple[llir.DataType, ...],
    argument_count: int,
) -> Tuple[llir.FunctionCall, Tuple[llir.Expr, ...]]:
    """``name<template_args>(scorch_call, ...)``, a csrc/kernel_runtime.h helper; returns
    the call and its arguments after ``scorch_call``."""

    assert type(expression) is llir.FunctionCall, expression
    call = cast(llir.FunctionCall, expression)
    assert call.name == name
    assert type(call.template_args) is tuple
    assert call.template_args == template_args
    assert all(type(argument) is llir.DataType for argument in call.template_args)
    assert type(call.args) is tuple
    assert len(call.args) == 1 + argument_count
    assert_kernel_call(call.args[0])
    return call, call.args[1:]


def assert_result_array_owner(
    statement: object, name: str, element: llir.DataType
) -> Tuple[llir.VarInit, llir.FunctionCall, llir.Expr]:
    """``::scorch_array <name> = ::scorch_array_empty<element>(scorch_call, count);``;
    returns the statement, the call and ``count``."""

    assert type(statement) is llir.VarInit, statement
    owner = cast(llir.VarInit, statement)
    _assert_plain_var(owner.var, name, llir.DataType.SCORCH_ARRAY)
    call, (count,) = assert_helper_call(
        owner.value, "::scorch_array_empty", (element,), 1
    )
    return owner, call, count


def assert_result_array_pointer(
    statement: object,
    name: str,
    pointer_type: llir.DataType,
    owner: str,
    element: llir.DataType,
) -> Tuple[llir.VarInit, llir.MemberCall]:
    """``<pointer_type> <name> = <owner>.data<element>();``; returns the statement and
    the member call."""

    assert type(statement) is llir.VarInit, statement
    pointer = cast(llir.VarInit, statement)
    assert type(pointer.var) is llir.Var
    assert pointer.var.name == name
    assert pointer.var.type is pointer_type
    assert type(pointer.value) is llir.MemberCall, pointer.value
    data = cast(llir.MemberCall, pointer.value)
    assert data.member == "data"
    assert data.template_args == (element,)
    assert data.args == ()
    _assert_plain_var(data.base, owner, llir.DataType.SCORCH_ARRAY)
    return pointer, data
