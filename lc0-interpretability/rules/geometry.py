"""Legal move and continuation helpers used by tactical recognizers."""

from dataclasses import dataclass

import chess


@dataclass(frozen=True)
class Branch:
    reply: chess.Move
    mate: chess.Move


@dataclass(frozen=True)
class Proof:
    move: chess.Move
    bishop: chess.Square
    queen: chess.Square
    branches: tuple[Branch, ...]


def play(board, move):
    child = board.copy(stack=False)
    child.push(move)
    return child


def line_san(board, moves):
    position = board.copy(stack=False)
    notation = []
    for move in moves:
        notation.append(position.san(move))
        position.push(move)
    return " ".join(notation)


def mating_checks(board, origins=None):
    """Yield immediate mates, optionally limited to moves by given pieces."""
    if origins is None:
        origins = chess.BB_ALL
    for move in board.generate_legal_moves(from_mask=origins):
        if board.gives_check(move) and board.san(move).endswith("#"):
            yield move


def replies_with_mates(child):
    """Return one verified finishing move per defense, or None if any survives."""
    branches = []
    for reply in child.legal_moves:
        mate = next(mating_checks(play(child, reply)), None)
        if mate is None:
            return None
        branches.append(Branch(reply, mate))
    return tuple(branches) or None
