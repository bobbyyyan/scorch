"""python_calls_support.qualified_name gives the name ``__qualname__`` gives.

Before Python 3.11 it reads the name from the bytecode that makes each function, so these
tests check it, on every version, against the functions themselves: every function and
method autograd.py defines, and a module written here with the nested forms and a
constant index large enough to need an EXTENDED_ARG prefix.
"""

import dis
import importlib.util
import inspect
import types

import scorch._core.autograd as autograd
from tests.test_scorch.python_calls_support import qualified_name


def _defined_functions(module):
    """The functions ``module``'s source defines at its top level or in a class body
    there, with staticmethods, classmethods and properties as their functions."""
    found = []

    def add(value):
        if isinstance(value, (staticmethod, classmethod)):
            value = value.__func__
        if isinstance(value, property):
            for accessor in (value.fget, value.fset, value.fdel):
                add(accessor)
            return
        value = inspect.unwrap(value) if callable(value) else value
        if (
            isinstance(value, types.FunctionType)
            and value.__code__.co_filename == module.__file__
        ):
            found.append(value)

    for value in vars(module).values():
        if isinstance(value, type) and value.__module__ == module.__name__:
            for member in vars(value).values():
                add(member)
        else:
            add(value)
    return found


def test_every_function_autograd_py_defines_is_named_as_its_qualname():
    functions = _defined_functions(autograd)
    names = {f.__qualname__ for f in functions}
    # the functions the call counts name, so that the check is not empty
    assert {"linear_fm", "_Structure.mm", "_SparseMM.backward"} <= names, names
    wrong = {
        f.__qualname__: qualified_name(f.__code__)
        for f in functions
        if qualified_name(f.__code__) != f.__qualname__
    }
    assert wrong == {}


# 300 constants before the first function, so that the module loads the function's code
# and qualified name with an EXTENDED_ARG prefix.
_SOURCE = "".join(f"c{i} = {i}.25\n" for i in range(300)) + """
def outer():
    def inner():
        return lambda: 1
    return inner


class Holder:
    def method(self):
        return (x for x in range(2))

    @staticmethod
    def make_local():
        class Local:
            def method(self):
                return 2

        return Local


def halves():
    return (n * 0.5 for n in range(3))
"""


def test_nested_functions_lambdas_classes_and_generators_are_named_as_their_qualname(
    tmp_path,
):
    path = tmp_path / "nested_forms.py"
    path.write_text(_SOURCE)
    module_code = compile(_SOURCE, str(path), "exec", dont_inherit=True)
    assert len(module_code.co_consts) > 256
    assert any(i.opname == "EXTENDED_ARG" for i in dis.get_instructions(module_code))

    spec = importlib.util.spec_from_file_location("nested_forms", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    inner = module.outer()
    made = [
        module.outer,
        inner,
        inner(),
        module.Holder.method,
        module.Holder().method(),
        module.Holder.make_local().method,
        module.halves(),
    ]
    # each object's own __qualname__, so that the forms are the ones intended
    assert [m.__qualname__ for m in made] == [
        "outer",
        "outer.<locals>.inner",
        "outer.<locals>.inner.<locals>.<lambda>",
        "Holder.method",
        "Holder.method.<locals>.<genexpr>",
        "Holder.make_local.<locals>.Local.method",
        "halves.<locals>.<genexpr>",
    ]
    codes = [m.gi_code if inspect.isgenerator(m) else m.__code__ for m in made]
    assert [qualified_name(c) for c in codes] == [m.__qualname__ for m in made]
