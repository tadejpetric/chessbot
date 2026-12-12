"""Discover marked functions and group rules with the same prerequisite."""

from collections import defaultdict
from functools import wraps
from importlib import import_module
from pkgutil import walk_packages

from .core import When


def rule(*, when=None, moves=None):
    """Mark a position rule, optionally gated by a predicate or a move query.

    A move query returns a tuple of legal moves, passed as the second argument
    to the rule. Empty tuples skip the entire group. Direct calls and isolated
    tests use the same prerequisites as the full registry.
    """
    if when is not None and moves is not None:
        raise ValueError("Use one shared prerequisite per rule")

    def decorate(function):
        condition = when if moves is None else moves

        if condition is None:
            function.rule_condition = None
            return function

        @wraps(function)
        def run(context):
            if result := context.query(condition):
                if moves is None:
                    yield from function(context)
                else:
                    yield from function(context, result)

        run.rule_condition = condition
        return run

    return decorate


def discover(path, package):
    """Read declarations from their defining modules only, in stable order."""
    modules = sorted(info.name for info in walk_packages(path, package + "."))
    for name in modules:
        module = import_module(name)
        for key, function in vars(module).items():
            if (hasattr(function, "rule_condition") and function.__module__ == name
                    and function.__name__ == key):
                yield function


def group_rules(functions):
    """Test a shared prerequisite once before entering any of its rules."""
    groups = defaultdict(list)
    for function in functions:
        groups[function.rule_condition].append(function)
    for condition, members in groups.items():
        if condition is None:
            yield from members
        else:
            yield When(condition, tuple(members))
