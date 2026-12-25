"""Shared contracts for chess evidence, evaluation and score-free selection."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import IntEnum
from functools import cached_property
import math
from typing import TypeVar

import chess


class Strength(IntEnum):
    MATE = 1
    FORCED_MATE_NEXT_TURN = 2
    ONLY_SAFE_EVASION = 3
    CLEAN_QUEEN_WIN = 4
    NO_IMMEDIATE_RECAPTURE = 5


@dataclass(frozen=True)
class Explanation:
    """One feature occurrence. Only a verified move claim has a strength."""

    move: chess.Move | None
    rule: str
    facts: tuple[str, ...]
    lines: tuple[tuple[chess.Move, ...], ...] = ()
    strength: Strength | None = None
    bindings: tuple[tuple[str, chess.Square], ...] = ()

    activation: float = 1.0
    policy_only: bool = False

    def __post_init__(self):
        if not math.isfinite(self.activation):
            raise ValueError("A feature activation must be finite")
        if self.strength is not None and self.move is None:
            raise ValueError("A proof must identify its move")


T = TypeVar("T")


class Context:
    """One evaluation. Treat shared boards and cached query results as read-only."""

    def __init__(self, board: chess.Board):
        self.board = board
        self._cache = {}

    @cached_property
    def legal_moves(self):
        return tuple(self.board.legal_moves)

    @cached_property
    def moves_by_piece(self):
        groups = {}
        for move in self.legal_moves:
            piece = self.board.piece_type_at(move.from_square)
            groups.setdefault(piece, []).append(move)
        return {piece: tuple(moves) for piece, moves in groups.items()}

    @cached_property
    def checking_moves(self):
        return frozenset(move for move in self.legal_moves if self.board.gives_check(move))

    def query(self, function: Callable[..., T], *args) -> T:
        key = (function, *args)
        if key not in self._cache:
            self._cache[key] = function(self, *args)
        return self._cache[key]

    def captures_on_landing(self, move):
        """Legal replies capturing on the destination, excluding en passant elsewhere."""
        return self.query(_captures_on_landing, move)

    def child(self, move):
        return self.query(_child_board, move)


def _captures_on_landing(context, move):
    return tuple(context.child(move).generate_legal_captures(to_mask=chess.BB_SQUARES[move.to_square]))


def _child_board(context, move):
    board = context.board.copy()
    board.push(move)
    return board


@dataclass(frozen=True)
class Analysis:
    moves: tuple[chess.Move, ...]
    matches: tuple[Explanation, ...]

    @cached_property
    def candidates(self):
        proofs = [match for match in self.matches if match.strength is not None]
        if not proofs:
            return {}
        strongest = min(proof.strength for proof in proofs)
        candidates = {}
        for proof in proofs:
            if proof.strength == strongest:
                candidates.setdefault(proof.move, proof)
        return candidates

    @property
    def status(self):
        if not self.candidates:
            return "no_proof"
        return "unique" if len(self.candidates) == 1 else "ambiguous"

    @property
    def proof(self):
        return next(iter(self.candidates.values())) if self.status == "unique" else None


Rule = Callable[[Context], Iterable[Explanation]]


@dataclass(frozen=True)
class When:
    """Dispatch an entire family only when its shared prerequisite holds."""

    condition: Callable[[Context], object]
    rules: tuple[Rule, ...]

    def __call__(self, context):
        if context.query(self.condition):
            for rule in self.rules:
                yield from rule(context)


def evaluate(board: chess.Board, rules: Iterable[Rule]) -> Analysis:
    context = Context(board)
    matches = tuple(match for rule in rules for match in rule(context))
    legal = frozenset(context.legal_moves)
    for match in matches:
        if match.move is not None and match.move not in legal:
            raise ValueError(f"{match.rule} matched an illegal candidate {match.move}")
    return Analysis(context.legal_moves, matches)
