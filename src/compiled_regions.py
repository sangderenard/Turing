"""The one marker for "compile this region into a product before the run".

A compiled region is a function (or, for a whole-module compartment, a
module) that the bootstrap compiles on its own, verifies, keeps as a
durable product, and installs into the running program before it runs; it
is rebuilt only when its source changes.  Until a verified product exists,
and whenever one is refused, the authored Python runs as it always did.

The marker is HARMLESS: ``@compiled_region(...)`` returns the function it
marks unchanged, adding only the declaration on ``__turing_compiled_region__``.
This module imports nothing from the project (it sits directly under ``src``
because ``src.common``'s package import loads the dt system and the tensor
substrate: 2.2 s, and an import cycle for the low-level modules it marks).
The source compiler reads the marker as a declaration: it posts the region
on SOURCE_COMPILED_REGION and does not lower the decorator as code
(``ast_control_normalization._read_compiled_region_markers``).  The
bootstrap collects every marker in the source tree as its boundary list
(``whole_program_compiler_bootstrap.BOUNDARIES``), so a region is declared
in exactly one place: on the code it names.

Arguments are literals (they are read from source without importing it):

``name``
    the region's boundary name, unique in the tree;
``semantic``
    the backend-neutral operation it implements (a
    ``native_compiler_accelerators`` semantic where one exists);
``kind`` / ``disposition``
    the boundary's role in the bootstrap schedule;
``consumes`` / ``produces``
    what crosses its boundary, in words, for the receipt.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable

#: The names the marker is spelled with (decorator and module-level call).
MARKER = "compiled_region"
MODULE_MARKER = "compiled_module"
WHOLE_MODULE = "<whole-module>"
#: This module's import path, which binds the marker names.
MODULE = "src.compiled_regions"

_FIELDS = ("name", "semantic", "kind", "consumes", "produces", "disposition")


@dataclass(frozen=True)
class CompiledRegion:
    """One declared region: the boundary it is and the code it names."""

    name: str
    semantic: str
    kind: str = "compiled-region"
    consumes: str = ""
    produces: str = ""
    disposition: str = "available"
    #: Filled where the marker is read: the region's module, its qualified
    #: name (``WHOLE_MODULE`` for a module compartment) and, from the source
    #: collector, its repository-relative source path.
    module: str = ""
    qualname: str = ""
    source: str = ""


_DECLARED: dict[tuple[str, str], CompiledRegion] = {}


def _declare(region: CompiledRegion) -> CompiledRegion:
    key = (region.module, region.qualname)
    existing = _DECLARED.get(key)
    if existing is not None and existing != region:
        raise ValueError(
            f"compiled region {key!r} declared twice differently: "
            f"{existing!r} != {region!r}"
        )
    _DECLARED[key] = region
    return region


def compiled_region(name: str, semantic: str, *, kind: str = "compiled-region",
                    consumes: str = "", produces: str = "",
                    disposition: str = "available") -> Callable[[Any], Any]:
    """Mark a function as a compiled region; the function is returned as it is."""

    def mark(function: Any) -> Any:
        region = _declare(CompiledRegion(
            str(name), str(semantic), str(kind), str(consumes), str(produces),
            str(disposition), str(getattr(function, "__module__", "")),
            str(getattr(function, "__qualname__", getattr(function, "__name__", ""))),
        ))
        function.__turing_compiled_region__ = region
        return function

    return mark


def compiled_module(module: str, name: str, semantic: str, *,
                    kind: str = "compiled-region", consumes: str = "",
                    produces: str = "", disposition: str = "available") -> CompiledRegion:
    """Mark a whole module as one compartment (call it at the module's top)."""

    return _declare(CompiledRegion(
        str(name), str(semantic), str(kind), str(consumes), str(produces),
        str(disposition), str(module), WHOLE_MODULE,
    ))


def declared_regions() -> tuple[CompiledRegion, ...]:
    """The regions the imported modules have declared so far."""
    return tuple(_DECLARED.values())


# ------------------------------------------------------------ source reader
def _marker_call(node: ast.AST, spelling: str) -> ast.Call | None:
    if not isinstance(node, ast.Call):
        return None
    func = node.func
    named = (func.id if isinstance(func, ast.Name)
             else func.attr if isinstance(func, ast.Attribute) else None)
    return node if named == spelling else None


def is_region_marker(decorator: ast.AST) -> bool:
    """Whether a decorator is spelled as the compiled-region marker."""
    return _marker_call(decorator, MARKER) is not None


def is_module_marker(statement: ast.AST) -> bool:
    """Whether a module-level statement is a ``compiled_module(...)`` call."""
    return (isinstance(statement, ast.Expr)
            and _marker_call(statement.value, MODULE_MARKER) is not None)


def _literal_arguments(call: ast.Call, positional: tuple[str, ...]) -> dict[str, str]:
    values: dict[str, str] = {}
    for field, argument in zip(positional, call.args):
        values[field] = ast.literal_eval(argument)
    for keyword in call.keywords:
        if keyword.arg is None:
            raise ValueError("a compiled-region marker takes no **keywords")
        values[keyword.arg] = ast.literal_eval(keyword.value)
    unknown = set(values) - set(_FIELDS)
    if unknown:
        raise ValueError(f"unknown compiled-region fields {sorted(unknown)}")
    for field, value in values.items():
        if type(value) is not str:
            raise ValueError(f"compiled-region field {field!r} must be a str literal")
    return values


def regions_in_source(text: str, module: str, source: str = "") -> tuple[CompiledRegion, ...]:
    """Every region one module's source declares, read without importing it."""

    tree = ast.parse(text)
    found: list[CompiledRegion] = []

    def visit(body: Iterable[ast.stmt], prefix: tuple[str, ...]) -> None:
        for statement in body:
            if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qualname = ".".join((*prefix, statement.name))
                for decorator in statement.decorator_list:
                    call = _marker_call(decorator, MARKER)
                    if call is not None:
                        values = _literal_arguments(call, ("name", "semantic"))
                        found.append(CompiledRegion(
                            **values, module=module, qualname=qualname, source=source))
                visit(statement.body, (*prefix, statement.name, "<locals>"))
            elif isinstance(statement, ast.ClassDef):
                visit(statement.body, (*prefix, statement.name))
            elif not prefix and is_module_marker(statement):
                call = statement.value
                if not call.args:
                    raise ValueError(f"{source or module}: compiled_module needs its module")
                first = call.args[0]
                named_self = isinstance(first, ast.Name) and first.id == "__name__"
                if not named_self and ast.literal_eval(first) != module:
                    raise ValueError(
                        f"{source or module}: compiled_module names another module")
                values = _literal_arguments(
                    ast.Call(func=call.func, args=call.args[1:], keywords=call.keywords),
                    ("name", "semantic"))
                found.append(CompiledRegion(
                    **values, module=module, qualname=WHOLE_MODULE, source=source))

    visit(tree.body, ())
    return tuple(found)


def collect_compiled_regions(repository: str | Path,
                             roots: Iterable[str] = ("src",)) -> tuple[CompiledRegion, ...]:
    """Every compiled region the source tree declares, in path order.

    Only files that import this module are parsed; each marker is then read
    from the AST (its arguments are literals), never matched as text."""

    repository = Path(repository).resolve()
    regions: list[CompiledRegion] = []
    names: dict[str, CompiledRegion] = {}
    for root in roots:
        for path in sorted((repository / root).rglob("*.py")):
            relative = path.relative_to(repository)
            if relative.as_posix() == "src/compiled_regions.py":
                continue
            text = path.read_text(encoding="utf-8")
            if MODULE not in text:
                continue
            module = ".".join(relative.with_suffix("").parts)
            if module.endswith(".__init__"):
                module = module[: -len(".__init__")]
            for region in regions_in_source(text, module, relative.as_posix()):
                previous = names.get(region.name)
                if previous is not None:
                    raise ValueError(
                        f"compiled region name {region.name!r} declared by "
                        f"{previous.module}.{previous.qualname} and "
                        f"{region.module}.{region.qualname}")
                names[region.name] = region
                regions.append(region)
    return tuple(regions)


__all__ = [
    "CompiledRegion", "MARKER", "MODULE", "MODULE_MARKER", "WHOLE_MODULE",
    "collect_compiled_regions", "compiled_module", "compiled_region",
    "declared_regions", "is_module_marker", "is_region_marker",
    "regions_in_source",
]
