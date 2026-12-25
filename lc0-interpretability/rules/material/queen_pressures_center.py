"""Attacking a center pawn from the flank and offering a queen exchange."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import CENTER, moves_by
from ..registry import rule


def joint_targets(board, queen, us):
    """The queen hits a knight and joins a bishop against a central pawn."""
    targets = board.attacks_mask(queen) & board.occupied_co[not us]
    for knight in chess.scan_forward(targets & board.knights):
        for pawn in chess.scan_forward(targets & CENTER & board.pawns):
            if board.attackers_mask(us, pawn) & board.bishops:
                yield knight, pawn


@rule(moves=moves_by(chess.QUEEN, capture=False))
def double_pressure(context, moves):
    board = context.board
    us = board.turn
    if not board.pieces_mask(chess.KNIGHT, not us) or not board.pieces_mask(chess.BISHOP, us):
        return
    for move in moves:
        child = context.child(move)
        for knight, pawn in joint_targets(child, move.to_square, us):
            guards = child.attackers_mask(not us, pawn) & child.attackers_mask(not us, knight)
            if guards & board.queens and not exchange_on(child, move.to_square)[0]:
                yield Explanation(move, "queen_attacks_knight_and_joins_bishop_against_center_pawn",
                                  ("The queen attacks a knight and adds to the bishop's pressure on a central"
                                   " pawn. The opposing queen is defending both targets.",),
                                  bindings=(("knight", knight), ("pawn", pawn)), lines=((move,),))


@rule(moves=moves_by(chess.QUEEN, capture=False))
def seek_queen_exchange(context, moves):
    board = context.board
    us = board.turn
    for queen in board.pieces(chess.QUEEN, not us):
        for knight, pawn in joint_targets(board, queen, not us):
            guards = board.attackers_mask(us, pawn) & board.bishops
            if not guards:
                continue
            for move in moves:
                if (not board.attacks_mask(move.from_square) & chess.BB_SQUARES[pawn]
                        or not board.attackers_mask(us, move.to_square) & board.pawns):
                    continue
                child = context.child(move)
                if (not child.attacks_mask(move.to_square) & chess.BB_SQUARES[queen]
                        or exchange_on(child, move.to_square)[0]):
                    continue
                take = chess.Move(queen, move.to_square)
                if not child.is_legal(take):
                    continue
                taken = play(child, take)
                for back in taken.generate_legal_captures(from_mask=taken.pawns, to_mask=chess.BB_SQUARES[move.to_square]):
                    traded = play(taken, back)
                    if exchange_on(traded, pawn)[0]:
                        continue
                    for bishop in traded.generate_legal_captures(from_mask=traded.bishops, to_mask=chess.BB_SQUARES[pawn]):
                        after = play(traded, bishop)
                        for retake in after.generate_legal_captures(from_mask=guards, to_mask=chess.BB_SQUARES[pawn]):
                            yield Explanation(move, "queen_offers_trade_leaving_bishop_to_defend_center_pawn",
                                              ("The queen challenges the opposing queen attacking knight and pawn."
                                               " After a pawn recapture, the bishop still answers a bishop capture"
                                               " in the center.",),
                                              bindings=(("knight", knight), ("pawn", pawn)),
                                              lines=((move, take, back, bishop, retake),))
