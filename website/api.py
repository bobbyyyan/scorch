"""Signatures and docstrings for the autodoc directives in docs/source/api/*.md.

The API pages use Sphinx autodoc directives (``autofunction``, ``autoclass`` with
``:members:``, ``:special-members:`` and ``:undoc-members:``) inside ``{eval-rst}``
blocks. ``extract`` reads those directives, imports ``scorch`` from the repository's
``src/`` and returns, for each documented object, its signature, docstring and
members, the way autodoc would. Importing ``scorch`` needs the native ``scorch_ops``
extension (``format.py`` builds its value types with it), so build scorch first:
``pip install -e . --no-build-isolation``, or ``build_ext --inplace``.
"""
from __future__ import annotations

import ast
import enum
import importlib
import inspect
import re
import sys
import textwrap
from pathlib import Path

DIRECTIVE = re.compile(r"^\.\.\s+(autofunction|autoclass|automethod|autodata)::\s+(\S+)")


def _import_scorch(src: Path):
    sys.path.insert(0, str(src))
    try:
        importlib.import_module("scorch_ops")
    except ImportError as e:
        raise SystemExit(
            "website/api.py: cannot import the native scorch_ops extension "
            f"({e}). Build scorch first: pip install -e . --no-build-isolation"
        ) from e
    return importlib.import_module("scorch")


def _resolve(path: str):
    parts = path.split(".")
    obj = importlib.import_module(parts[0])
    for k, p in enumerate(parts[1:], 1):
        try:
            obj = getattr(obj, p)
        except AttributeError:
            obj = importlib.import_module(".".join(parts[: k + 1]))
    return obj


def _sig(obj) -> str:
    try:
        s = str(inspect.signature(obj))
    except (TypeError, ValueError):
        return ""
    s = re.sub(r"<class '([\w.]+)'>", r"\1", s)
    s = re.sub(r"\bscorch\._core(?:\.\w+)+\.(\w+)", r"\1", s)  # scorch._core.stensor.STensor -> STensor
    return s.replace("torch.Tensor", "Tensor").replace("typing.", "")


def _doc(obj) -> str:
    return inspect.getdoc(obj) or ""


def _attributes(cls) -> dict[str, tuple[str, str]]:
    """``{name: (annotation, doc)}`` for the attributes assigned in the body of class
    ``cls`` or to ``self`` in its ``__init__``. Their docs are ``#:`` comments on the
    lines just above them, the form autodoc reads (a NamedTuple's fields, say, have no
    docstrings); the annotation is as written in the source."""
    try:
        src = textwrap.dedent(inspect.getsource(cls))
    except (OSError, TypeError):
        return {}
    lines = src.splitlines()
    body = ast.parse(src).body[0]
    # the class body's assignments, then __init__'s assignments to self.<name>
    nodes = list(getattr(body, "body", []))
    init = next((n for n in nodes if isinstance(n, ast.FunctionDef) and n.name == "__init__"), None)
    selfs = [n for n in (ast.walk(init) if init else ()) if isinstance(n, (ast.AnnAssign, ast.Assign))]
    out = {}
    for node in nodes + selfs:
        if not isinstance(node, (ast.AnnAssign, ast.Assign)):
            continue
        target = node.target if isinstance(node, ast.AnnAssign) else (node.targets[0] if len(node.targets) == 1 else None)
        in_init = node in selfs
        if in_init and isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name) and target.value.id == "self":
            name = target.attr
        elif not in_init and isinstance(target, ast.Name):
            name = target.id
        else:
            continue
        ann = ast.unparse(node.annotation) if isinstance(node, ast.AnnAssign) else ""
        if in_init and name in out:
            continue
        doc, k = [], node.lineno - 2
        while k >= 0 and lines[k].strip().startswith("#:"):
            doc.insert(0, lines[k].strip()[2:].strip())
            k -= 1
        out[name] = (ann, "\n".join(doc))
    return out


def _member(cls, name: str):
    raw = inspect.getattr_static(cls, name, None)
    if raw is None:
        return None
    if isinstance(raw, property):
        return {"name": name, "kind": "property", "signature": "", "doc": _doc(raw)}
    if isinstance(raw, (staticmethod, classmethod)):
        kind = "staticmethod" if isinstance(raw, staticmethod) else "classmethod"
        return {"name": name, "kind": kind, "signature": _sig(raw.__func__), "doc": _doc(raw.__func__)}
    if inspect.isfunction(raw):
        return {"name": name, "kind": "method", "signature": re.sub(r"^\(self,?\s*", "(", _sig(raw)), "doc": _doc(raw)}
    if isinstance(cls, type) and issubclass(cls, enum.Enum) and name in cls.__members__:
        return {"name": name, "kind": "attribute", "signature": "", "doc": f"= {cls[name].value!r}"}
    ann, doc = _attributes(cls).get(name, ("", ""))
    return {"name": name, "kind": "attribute", "signature": f": {ann}" if ann else "",
            "doc": doc or (_doc(raw) if callable(raw) else "")}


def _directives(text: str):
    """Yield (directive, target, options) for each autodoc directive in the page."""
    for block in re.findall(r"```\{eval-rst\}\n(.*?)```", text, re.S):
        lines = block.splitlines()
        k = 0
        while k < len(lines):
            m = DIRECTIVE.match(lines[k].strip())
            k += 1
            if not m:
                continue
            opts: dict[str, str] = {}
            last = None
            while k < len(lines) and (lines[k].startswith("   ") or not lines[k].strip()):
                ln = lines[k].strip()
                om = re.match(r":([\w-]+):\s*(.*)", ln)
                if om:
                    last = om.group(1)
                    opts[last] = om.group(2)
                elif ln and last is not None:
                    opts[last] += " " + ln
                k += 1
            yield m.group(1), m.group(2), opts


def extract(src: Path, docs: Path) -> dict:
    """Return {target: {kind, name, signature, doc, page, [bases, members]}}.

    An object that cannot be imported gets an ``error`` entry instead; the build
    reports it and stops.
    """
    _import_scorch(src)
    result: dict[str, dict] = {}
    for md in sorted(docs.rglob("*.md")):
        for kind, target, opts in _directives(md.read_text()):
            try:
                obj = _resolve(target)
            except Exception as e:  # reported by the caller
                result[target] = {"kind": kind, "name": target, "error": f"{type(e).__name__}: {e}"}
                continue
            is_enum = isinstance(obj, type) and issubclass(obj, enum.Enum)
            entry = {
                "kind": "class" if kind == "autoclass" else "function",
                "name": target,
                "signature": "" if (kind == "autoclass" and is_enum) else _sig(obj),
                "doc": _doc(obj),
                "page": str(md.relative_to(docs)),
            }
            if kind == "autoclass":
                if "show-inheritance" in opts:  # autodoc prints "Bases:" only when asked
                    entry["bases"] = [b.__name__ for b in getattr(obj, "__bases__", ()) if b is not object]
                names: list[str] = []
                if "members" in opts:
                    listed = [x.strip() for x in opts["members"].split(",") if x.strip()]
                    if listed:
                        names = listed
                    elif is_enum:
                        names = list(obj.__members__)
                    else:
                        names = [
                            n for n, v in vars(obj).items()
                            if not n.startswith("_")
                            and (inspect.isfunction(v) or isinstance(v, (property, staticmethod, classmethod)))
                            and (_doc(v) or "undoc-members" in opts)
                        ]
                if "special-members" in opts:
                    names += [x.strip() for x in opts["special-members"].split(",") if x.strip()]
                entry["members"] = [e for e in (_member(obj, n) for n in names) if e]
            result[target] = entry
    return result


if __name__ == "__main__":
    import json

    here = Path(__file__).resolve().parent
    out = extract(here.parent / "src", here.parent / "docs" / "source")
    print(json.dumps(out, indent=1))
