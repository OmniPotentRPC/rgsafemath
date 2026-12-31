# MIT License -- Copyright (c) 2026 Rohit Goswami <rgoswami@ieee.org>

"""The documentation of the functions, the type stub and the tutorial agree with the module."""

import ast
import doctest
import inspect
import re
from pathlib import Path

import numpy as np
import pytest

import rgsafemath as sm

FUNCTIONS = [name for name in sm.__all__ if inspect.isbuiltin(getattr(sm, name))]
METHODS = [name for name in vars(sm.OrderedF64) if not name.startswith("_")]
STUB = ast.parse(Path(sm.__file__).with_name("__init__.pyi").read_text())
TUTORIAL = (
    Path(__file__).parents[2] / "docs" / "orgmode" / "tutorials" / "getting_started_python.org"
)


def test_all_names_are_public():
    assert len(FUNCTIONS) + len(["OrderedF64", "__version__"]) == len(sm.__all__)
    assert {getattr(sm, name).__module__ for name in [*FUNCTIONS, "OrderedF64"]} == {"rgsafemath"}


@pytest.mark.parametrize("name", [*FUNCTIONS, "OrderedF64"])
def test_the_examples_print_what_they_say(name):
    names = {"rgsafemath": sm, "np": np}
    examples = doctest.DocTestParser().get_doctest(
        getattr(sm, name).__doc__, names, name, None, None
    )
    assert examples.examples, "no example"
    report = []
    doctest.DocTestRunner(verbose=False).run(examples, out=report.append)
    assert not report, "".join(report)


def declared(body):
    return {node.name: node for node in body if isinstance(node, ast.FunctionDef)}


def signature(function):
    """The names, the kinds and the defaults of the parameters in the stub."""
    arguments = function.args
    positional = arguments.posonlyargs + arguments.args
    defaults = [None] * (len(positional) - len(arguments.defaults)) + arguments.defaults
    places = [(a.arg, "positional", d) for a, d in zip(positional, defaults, strict=True)]
    names = [
        (a.arg, "keyword", d)
        for a, d in zip(arguments.kwonlyargs, arguments.kw_defaults, strict=True)
    ]
    return [
        (name, kind, inspect.Parameter.empty if default is None else ast.literal_eval(default))
        for name, kind, default in places + names
        if name not in ("self", "cls")
    ]


def summary(text):
    return " ".join(text.split("\n\n")[0].split())


def check(function, node):
    parameters = [
        (p.name, "keyword" if p.kind is p.KEYWORD_ONLY else "positional", p.default)
        for p in inspect.signature(function).parameters.values()
        if p.name != "self"
    ]
    assert parameters == signature(node)
    assert summary(function.__doc__) == summary(ast.get_docstring(node))


def test_the_stub_names_the_same_things():
    lists = [node.value for node in STUB.body if isinstance(node, ast.Assign)]
    assert [ast.literal_eval(names) for names in lists] == [sorted(sm.__all__)]
    assert sorted(declared(STUB.body)) == sorted(FUNCTIONS)


@pytest.mark.parametrize("name", FUNCTIONS)
def test_the_stub_has_the_signature_and_the_summary_of(name):
    check(getattr(sm, name), declared(STUB.body)[name])


def test_the_stub_describes_the_class():
    stub = next(node for node in STUB.body if getattr(node, "name", "") == "OrderedF64")
    methods = declared(stub.body)
    assert sorted(methods) == sorted([*METHODS, "__new__"])
    assert summary(sm.OrderedF64.__doc__) == summary(ast.get_docstring(stub))
    assert signature(methods["__new__"]) == [
        (p.name, "positional", p.default)
        for p in inspect.signature(sm.OrderedF64).parameters.values()
    ]
    for name in METHODS:
        check(getattr(sm.OrderedF64, name), methods[name])


def test_the_dictionaries_have_the_entries_of_the_stub():
    report = next(node for node in STUB.body if getattr(node, "name", "") == "GevRefineReport")
    refined = sm.sym_gev_subset_refine([[2.0]], [[1.0]], [[1.0]], [2.0])
    assert [entry.target.id for entry in report.body] == list(refined)


BLOCKS = re.findall(r"#\+BEGIN_SRC python\n(.*?)#\+END_SRC", TUTORIAL.read_text(), re.DOTALL)


@pytest.mark.parametrize("block", BLOCKS, ids=range(len(BLOCKS)))
def test_the_tutorial_runs(block):
    exec(compile(block, TUTORIAL.name, "exec"), {"__name__": "tutorial"})
