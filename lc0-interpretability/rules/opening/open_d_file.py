"""Center play when a c-pawn attacks the d-pawn and queens face along the file."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import CENTER, moves_by
from ..registry import rule


@rule(moves=moves_by(chess.PAWN, from_mask=CENTER & chess.BB_FILE_D, to_mask=CENTER, capture=False))
def evade_c_pawn_under_queen_cover(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        challengers = board.attackers_mask(not us, move.from_square) & board.pawns & chess.BB_FILE_C
        child = context.child(move)
        if not (challengers and child.attackers_mask(us, move.to_square) & board.queens & chess.BB_FILE_D):
            continue
        lines = []
        for reply in context.captures_on_landing(move):
            after = play(child, reply)
            back = next(after.generate_legal_captures(to_mask=chess.BB_SQUARES[move.to_square]), None)
            if not back:
                break
            lines.append((move, reply, back))
        else:
            yield Explanation(move, "queen_backed_d_pawn_evades_c_pawn",
                              ("The d-pawn gains space past the attacking c-pawn under queen cover.",
                               "An immediate capture can be answered on the same square."),
                              bindings=(("challenger", chess.lsb(challengers)),), lines=tuple(lines) or ((move,),))


@rule(moves=moves_by(chess.PAWN, from_mask=chess.BB_FILE_C, to_mask=CENTER, target=chess.PAWN))
def flank_exchange_against_unprotected_center(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        defenders = board.attackers_mask(not us, move.to_square)
        if (defenders & board.knights and defenders & board.queens and not defenders & board.pawns
                and board.has_castling_rights(us)):
            yield Explanation(move, "c_pawn_exchanges_for_d_pawn_lacking_pawn_support",
                              ("The c-pawn trades for a d-pawn protected by pieces alone.",), lines=((move,),))


@rule(moves=moves_by(chess.BISHOP, from_mask=chess.BB_BACKRANKS & chess.BB_FILE_F, to_mask=chess.BB_FILE_G,
                     capture=False))
def fianchetto_after_d_pawn_exchange(context, moves):
    board = context.board
    us = board.turn
    if board.pieces_mask(chess.PAWN, us) & chess.BB_FILE_D or not board.has_kingside_castling_rights(us):
        return
    for move in moves:
        end = move.to_square
        child = context.child(move)
        if (child.attacks_mask(end) & board.pieces_mask(chess.KNIGHT, us) & chess.BB_FILE_F
                and chess.BB_KING_ATTACKS[end] & board.pieces_mask(chess.PAWN, us) & chess.BB_FILE_G
                and not context.captures_on_landing(move)):
            yield Explanation(move, "king_bishop_backs_knight_after_d_pawn_exchange",
                              ("With the d-pawn gone, the bishop develops behind the knight and clears castling.",),
                              lines=((move,),))


def exchanged_c_for_d(context):
    board = context.board
    us = board.turn
    return (board.has_castling_rights(us) and not board.pieces_mask(chess.PAWN, us) & chess.BB_FILE_C
            and not board.pieces_mask(chess.PAWN, not us) & chess.BB_FILE_D)


@rule(when=exchanged_c_for_d)
def fill_center_after_c_pawn_exchange(context):
    board = context.board
    us = board.turn
    home = chess.BB_RANK_1 if us else chess.BB_RANK_8
    for move in context.query(moves_by(chess.PAWN, to_mask=CENTER & chess.BB_FILE_D, capture=False)):
        if abs(move.to_square - move.from_square) != 16:
            continue
        child = context.child(move)
        cover = child.attackers_mask(us, move.to_square)
        if cover & board.knights and cover & board.queens:
            yield Explanation(move, "d_pawn_claims_center_after_c_for_d_trade",
                              ("After the c-for-d exchange the d-pawn takes the center under knight and queen cover.",),
                              lines=((move,),))
    d_pawns = board.pieces_mask(chess.PAWN, us) & CENTER & chess.BB_FILE_D
    if d_pawns:
        for move in context.query(moves_by(chess.KNIGHT, from_mask=home, to_mask=chess.BB_FILE_C, capture=False)):
            controlled = chess.BB_KNIGHT_ATTACKS[move.to_square] & CENTER
            if (chess.popcount(controlled) == 2 and not controlled & board.occupied
                    and not context.captures_on_landing(move)):
                yield Explanation(move, "queen_knight_controls_both_center_advances_after_c_for_d_trade",
                                  ("The knight backs a further d-pawn advance and an e-pawn push beside it.",),
                                  lines=((move,),))


@rule(moves=moves_by(chess.QUEEN, target=chess.PAWN, to_mask=CENTER & chess.BB_FILE_D))
def queen_offers_trade_saving_knight(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        attacked = board.attacks_mask(move.to_square) & board.pieces_mask(chess.KNIGHT, us)
        if not attacked:
            continue
        for reply in context.captures_on_landing(move):
            if board.piece_type_at(reply.from_square) != chess.QUEEN:
                continue
            after = play(context.child(move), reply)
            for back in after.generate_legal_captures(from_mask=after.knights, to_mask=chess.BB_SQUARES[reply.to_square]):
                if not chess.BB_SQUARES[back.from_square] & attacked:
                    yield Explanation(move, "queen_takes_pawn_attacking_knight_with_knight_backed_trade",
                                      ("The queen removes the pawn chasing a knight. The other knight backs a queen trade.",),
                                      lines=((move, reply, back),))


@rule(moves=moves_by(chess.BISHOP, from_mask=chess.BB_BACKRANKS, capture=False, check=True))
def bishop_check_before_knight_retreat(context, moves):
    board = context.board
    us = board.turn
    knights = board.pieces_mask(chess.KNIGHT, us) & CENTER
    for move in moves:
        for knight in chess.scan_forward(knights):
            if (board.attackers_mask(not us, knight) & board.pawns and not context.captures_on_landing(move)
                    and chess.BB_KNIGHT_ATTACKS[knight] & chess.BB_SQUARES[move.to_square]):
                yield Explanation(move, "chased_central_knight_supports_bishop_check",
                                  ("The attacked knight supports a developing bishop check before having to move.",),
                                  bindings=(("knight", knight),), lines=((move,),))


@rule(moves=moves_by(chess.PAWN, from_mask=chess.BB_FILE_A, capture=False))
def chase_knight_with_queens_facing(context, moves):
    board = context.board
    us = board.turn
    if not any(board.generate_legal_captures(from_mask=board.queens, to_mask=board.queens)):
        return
    for move in moves:
        end = move.to_square
        if (chess.BB_PAWN_ATTACKS[us][end] & board.pieces_mask(chess.KNIGHT, not us)
                and board.attackers_mask(us, end) & board.knights):
            yield Explanation(move, "edge_pawn_chases_knight_with_queen_trade_available",
                              ("With the queens facing, a knight-backed pawn attacks the invading knight.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.KING, target=chess.QUEEN))
def king_completes_queen_trade(context, moves):
    board = context.board
    if board.pieces_mask(chess.QUEEN, board.turn) or not board.is_check():
        return
    for move in moves:
        for other in board.generate_legal_captures(from_mask=board.knights, to_mask=chess.BB_SQUARES[move.to_square]):
            protected = board.attacks_mask(other.from_square) & board.pieces_mask(chess.PAWN, board.turn) & CENTER
            if protected:
                yield Explanation(move, "king_takes_checking_queen_preserving_knight_guard_of_center",
                                  ("The king can take the queen and leave a developed knight guarding the center.",),
                                  lines=((move,), (other,)))
