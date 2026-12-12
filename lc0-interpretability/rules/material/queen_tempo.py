"""Queen captures and intermediate checks around loose minor pieces."""

import chess

from ..core import Explanation
from ..queries import moves_by
from ..registry import rule


@rule(moves=moves_by(chess.QUEEN, target=chess.KNIGHT))
def queen_takes_knight_with_tempo(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        child = context.child(move)
        targets = child.attacks_mask(move.to_square) & board.pieces_mask(chess.BISHOP, not us)
        if targets and not context.captures_on_landing(move):
            yield Explanation(move, "queen_takes_knight_attacking_bishop",
                              ("The queen takes a knight safely and attacks a bishop.",),
                              bindings=(("bishop", chess.lsb(targets)),))


@rule(moves=moves_by(chess.BISHOP, target=chess.KNIGHT))
def threatened_bishop_trades(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        if (board.attackers_mask(not us, move.from_square) & board.queens
                and board.attackers_mask(not us, move.to_square) & board.pawns):
            yield Explanation(move, "bishop_under_queen_attack_trades_for_knight",
                              ("The bishop evades a queen attack by taking a knight protected by a pawn.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.QUEEN, check=True, capture=False))
def queen_checks_before_recovering_bishop(context, moves):
    board = context.board
    us = board.turn
    bishops = board.pieces_mask(chess.BISHOP, not us)
    for move in moves:
        child = context.child(move)
        if context.captures_on_landing(move):
            continue
        for bishop in chess.scan_forward(child.attacks_mask(move.to_square) & bishops):
            if board.attackers_mask(us, bishop) & board.pawns and not child.is_attacked_by(not us, bishop):
                yield Explanation(move, "queen_checks_and_attacks_loose_bishop",
                                  ("A check brings the queen to bear on an undefended bishop also attacked by a pawn.",),
                                  bindings=(("bishop", bishop),), lines=((move,),))


@rule(moves=moves_by(chess.QUEEN, target=chess.BISHOP))
def queen_keeps_shelter(context, moves):
    board = context.board
    us = board.turn
    king = board.king(us)
    for move in moves:
        defenders = board.attackers_mask(us, move.to_square) & board.pawns & chess.BB_KING_ATTACKS[king]
        if defenders and not context.captures_on_landing(move):
            yield Explanation(move, "queen_takes_bishop_preserving_shelter",
                              ("The queen takes the bishop without moving a pawn next to the king.",),
                              bindings=(("shelter", chess.lsb(defenders)),))
