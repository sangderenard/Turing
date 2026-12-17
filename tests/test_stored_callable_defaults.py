"""A never-rebound dataclass callable field calls its default function."""

import ast

import pytest

from src.compiler.ast_control_normalization import (
    _normalize_stored_callable_defaults,
)

POLICY = """
def policy(a: float, b: float) -> float:
    return a - b
"""


def _rewritten(source: str) -> tuple[str, tuple]:
    tree = ast.parse(source)
    receipts = _normalize_stored_callable_defaults(tree)
    return ast.unparse(tree), receipts


@pytest.mark.parametrize("decorator", ["@dataclass", "@dataclasses.dataclass",
                                       "@dataclass(frozen=False)"])
def test_dataclass_field_call_becomes_direct_call(decorator):
    text, receipts = _rewritten(POLICY + f"""
{decorator}
class Spark:
    rpm: float
    timing: Callable[[float, float], float] = policy

    def advance(self, load: float) -> float:
        return self.timing(self.rpm, load)
""")
    assert "policy(self.rpm, load)" in text
    assert [r["receiver"] for r in receipts] == ["Spark.timing"]


@pytest.mark.parametrize("body", [
    # A plain class attribute is a bound method: self is passed.
    "class Spark:\n    timing: Callable[[float, float], float] = policy\n"
    "    def advance(self, load):\n        return self.timing(load)\n",
    # Rebound on the instance.
    "@dataclass\nclass Spark:\n    timing: Callable[[float, float], float] = policy\n"
    "    def swap(self, f):\n        self.timing = f\n"
    "    def advance(self, load):\n        return self.timing(1.0, load)\n",
    # setattr on self can rebind any field.
    "@dataclass\nclass Spark:\n    timing: Callable[[float, float], float] = policy\n"
    "    def swap(self, name, f):\n        setattr(self, name, f)\n"
    "    def advance(self, load):\n        return self.timing(1.0, load)\n",
    # The method binds the function's name itself.
    "@dataclass\nclass Spark:\n    timing: Callable[[float, float], float] = policy\n"
    "    def advance(self, load, policy):\n        return self.timing(1.0, load)\n",
])
def test_field_call_kept_when_its_value_is_not_the_default(body):
    text, receipts = _rewritten(POLICY + body)
    assert receipts == ()
    assert "self.timing(" in text
