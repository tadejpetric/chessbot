"""Component facts and forced continuations for checking rook captures."""

import chess

from .core import Explanation, Strength
from .geometry import Branch, Proof, mating_checks, play
from .queries import has_heavy_piece
from .registry import rule


def checking_captures(context):
    board = context.board
    rooks = board.pieces(chess.ROOK, board.turn)
    return tuple(move for move in board.generate_legal_captures(from_mask=int(rooks))
                 if move in context.checking_moves)


def geometry(context, move):
    after = context.child(move)
    side = context.board.turn
    checkers = after.checkers()
    bishops = checkers & after.pieces(chess.BISHOP, side)
    queens = after.attackers(side, move.to_square) & after.pieces(chess.QUEEN, side)
    return move.to_square in checkers, tuple(bishops), tuple(queens)


def proofs(context):
    for move in context.query(checking_captures):
        rook_checks, bishops, queens = context.query(geometry, move)
        if not (rook_checks and bishops and queens):
            continue
        after = context.child(move)
        side = context.board.turn
        branches = []
        for reply in after.legal_moves:
            position = play(after, reply)
            finishers = ((int(position.pieces(chess.ROOK, side)) & chess.BB_SQUARES[move.to_square])
                         | int(position.pieces(chess.QUEEN, side)))
            mate = next(mating_checks(position, finishers), None)
            if mate is None:
                break
            branches.append(Branch(reply, mate))
        else:
            if branches:
                yield Proof(move, bishops[0], queens[0], tuple(branches))


@rule(when=has_heavy_piece)
def matches(context):
    for move in context.query(checking_captures):
        rook_checks, bishops, queens = context.query(geometry, move)
        for bishop in bishops:
            yield Explanation(move, "rook_capture_opens_bishop_check",
                              ("Moving the rook uncovers a bishop check.",),
                              bindings=(("bishop", bishop),))
        if rook_checks:
            yield Explanation(move, "capturing_rook_checks", ("The rook itself checks.",))
        for queen in queens:
            yield Explanation(move, "queen_guards_checking_capture",
                              ("A queen guards the rook landing square.",),
                              bindings=(("queen", queen),))
    for proof in proofs(context):
        bishop = chess.square_name(proof.bishop)
        queen = chess.square_name(proof.queen)
        yield Explanation(
            proof.move, "rook_bishop_double_check",
            (f"Double check by the rook and bishop on {bishop}. The queen on {queen} guards the rook.",),
            tuple((proof.move, branch.reply, branch.mate) for branch in proof.branches),
            Strength.FORCED_MATE_NEXT_TURN, (("bishop", proof.bishop), ("queen", proof.queen)),
        )
