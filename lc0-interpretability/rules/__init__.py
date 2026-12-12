"""Symbolic chess evidence. Each motif module declares its own rules."""

from .core import When, evaluate
from .registry import discover, group_rules


RULES = tuple(group_rules(discover(__path__, __name__)))


def analyze(board, rules=RULES):
    return evaluate(board, rules)
