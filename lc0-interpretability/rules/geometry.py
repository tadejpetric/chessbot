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


PIECE_VALUES = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9}


def material_gain(board, move):
    captured = chess.PAWN if board.is_en_passant(move) else board.piece_type_at(move.to_square)
    promotion_gain = PIECE_VALUES[move.promotion] - PIECE_VALUES[chess.PAWN] if move.promotion else 0
    return PIECE_VALUES.get(captured, 0) + promotion_gain


def exchange_on(board, target):
    """Best material gain from continuing captures on one occupied square.

    A side may decline the next exchange for zero. Recompute legal captures
    after each step so pins and newly opened files affect the continuation.
    Return a legal line, including an even exchange when one is available.
    This is a local material comparison, not a proof of the best move.
    """
    captures = board.generate_legal_captures(to_mask=chess.BB_SQUARES[target])
    best, line = 0, ()
    for take in captures:
        gain = material_gain(board, take)
        if gain < best:
            continue
        reply, rest = exchange_on(play(board, take), target)
        score = gain - reply
        if score > best or score == best and not line:
            best, line = score, (take, *rest)
        # Captures have the same victim. Only promotion could raise the ceiling.
        if not reply and not chess.BB_SQUARES[target] & chess.BB_BACKRANKS:
            break
    return best, line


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
