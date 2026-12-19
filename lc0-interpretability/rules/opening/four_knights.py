"""Development, pins and exchanges around opposing c- or e-pawns."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import CENTER, moves_by
from ..registry import rule
from .english import facing_c_pawns


def facing_e_pawns(context):
    return context.board.pawns & CENTER & chess.BB_FILE_E == chess.BB_E4 | chess.BB_E5


@rule(when=facing_e_pawns)
def knight_defends_own_e_pawn(context):
    board = context.board
    us = board.turn
    own = board.pieces_mask(chess.PAWN, us) & CENTER & chess.BB_FILE_E
    enemy = board.pieces_mask(chess.PAWN, not us) & CENTER & chess.BB_FILE_E
    if not own or not enemy:
        return
    pawn, opposite = chess.lsb(own), chess.lsb(enemy)
    if (board.is_attacked_by(us, pawn) or not board.attackers_mask(not us, pawn) & board.knights
            or not board.attackers_mask(us, opposite) & board.knights
            or not board.attackers_mask(not us, opposite) & board.knights):
        return
    for move in context.query(moves_by(chess.KNIGHT, from_mask=chess.BB_BACKRANKS, capture=False)):
        if chess.BB_KNIGHT_ATTACKS[move.to_square] & own:
            yield Explanation(move, "knight_completes_mutual_defense_of_contested_e_pawns",
                              ("Both e-pawns face knight attacks. The last knight develops to defend the loose one.",),
                              lines=((move,),))


def c_or_e_pawns_face_off(context):
    return facing_e_pawns(context) or facing_c_pawns(context)


@rule(when=c_or_e_pawns_face_off)
def break_with_four_developed_knights(context):
    board = context.board
    if chess.popcount(board.knights & ~chess.BB_BACKRANKS) != 4:
        return
    for move in context.query(moves_by(chess.PAWN, to_mask=chess.BB_FILE_D & CENTER, capture=False)):
        if abs(move.to_square - move.from_square) != 16:
            continue
        target = chess.BB_SQUARES[move.to_square]
        for take in context.captures_on_landing(move):
            if board.piece_type_at(take.from_square) != chess.PAWN:
                continue
            after = play(context.child(move), take)
            for back in after.generate_legal_captures(from_mask=after.knights, to_mask=target):
                recovered = play(after, back)
                for exchange in recovered.generate_legal_captures(from_mask=recovered.knights, to_mask=target):
                    finish = play(recovered, exchange)
                    for queen in finish.generate_legal_captures(from_mask=finish.queens, to_mask=target):
                        yield Explanation(move, "four_knights_d_pawn_break_with_queen_backing_exchange",
                                          ("The d-pawn challenges the center. A knight can recover the pawn,"
                                           " with the queen covering a further knight exchange."),
                                          lines=((move, take, back, exchange, queen),))


@rule(moves=moves_by(chess.KNIGHT, to_mask=CENTER, capture=False))
def knight_challenges_bishop_and_knight(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        start, end = move.from_square, move.to_square
        targets = chess.BB_KNIGHT_ATTACKS[end]
        attacked = targets & board.attackers_mask(not us, start) & board.bishops
        if not attacked:
            continue
        # The bishop need not retreat or wait for the knight trade when
        # the jump uncovers a bishop exchange attacking our queen.
        child = context.child(move)
        if any(chess.between(swap.from_square, swap.to_square) & chess.BB_SQUARES[start]
               and play(child, swap).attacks_mask(swap.to_square) & board.pieces_mask(chess.QUEEN, us)
               for swap in child.generate_legal_captures(from_mask=attacked, to_mask=board.bishops)):
            continue
        for take in context.captures_on_landing(move):
            if board.piece_type_at(take.from_square) != chess.KNIGHT:
                continue
            after = play(context.child(move), take)
            for back in after.generate_legal_captures(from_mask=after.pawns, to_mask=chess.BB_SQUARES[end]):
                if chess.BB_PAWN_ATTACKS[us][end] & after.pieces_mask(chess.KNIGHT, not us):
                    yield Explanation(move, "knight_hits_attacking_bishop_with_pawn_tempo_after_exchange",
                                      ("The knight attacks the bishop that threatens it. If a knight takes,"
                                       " the pawn recapture attacks the remaining knight."),
                                      lines=((move, take, back),))


@rule(moves=moves_by(chess.KNIGHT, target=chess.PAWN, to_mask=CENTER))
def knight_takes_pawn_against_pin(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        for knight in chess.scan_forward(chess.BB_KNIGHT_ATTACKS[move.to_square] & board.pieces_mask(chess.KNIGHT, not us)):
            if (board.is_pinned(not us, knight) and board.attackers_mask(us, knight) & board.bishops
                    and board.attackers_mask(us, move.to_square) & board.queens):
                yield Explanation(move, "queen_backed_knight_takes_pawn_opposite_pinned_knight",
                                  ("A queen-backed knight takes in the center. The opposing knight is pinned to its king.",),
                                  bindings=(("pinned", knight),), lines=((move,),))


@rule()
def castle_against_knight_pressure(context):
    board = context.board
    us = board.turn
    for move in board.generate_castling_moves():
        for knight in board.pieces(chess.KNIGHT, us):
            if (board.is_pinned(us, knight) and board.attackers_mask(not us, knight) & board.knights
                    and not context.child(move).is_pinned(us, knight)):
                yield Explanation(move, "castling_releases_knight_attacked_by_another_knight",
                                  ("The king castles out of the pin, freeing a knight under attack from another knight.",),
                                  bindings=(("knight", knight),), lines=((move,),))


@rule(moves=moves_by(chess.BISHOP, target=chess.KNIGHT))
def bishop_takes_knight_with_knight_reinforcement(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        if (board.attackers_mask(us, end) & board.knights & CENTER
                and board.attackers_mask(not us, end) & board.bishops
                and board.attackers_mask(not us, end) & board.pawns):
            yield Explanation(move, "bishop_takes_knight_under_central_knight_cover",
                              ("A central knight backs the bishop exchange against a knight defended by bishop and pawn.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.PAWN, target=chess.KNIGHT))
def pawn_takes_knight_chasing_bishop(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        bishops = chess.BB_PAWN_ATTACKS[us][move.to_square] & board.pieces_mask(chess.BISHOP, not us)
        for bishop in chess.scan_forward(bishops):
            for other in board.generate_legal_captures(from_mask=board.bishops, to_mask=chess.BB_SQUARES[move.to_square]):
                take = chess.Move(bishop, move.to_square)
                if play(board, other).is_legal(take):
                    yield Explanation(move, "pawn_takes_knight_with_tempo_avoiding_bishop_exchange",
                                      ("The pawn takes the knight and drives at a bishop."
                                       " Taking with a bishop would permit a bishop trade."),
                                      lines=((move,), (other, take)))


@rule(moves=moves_by(chess.BISHOP, to_mask=chess.BB_FILE_E, capture=False))
def chased_bishop_returns_to_king(context, moves):
    board = context.board
    us = board.turn
    home = chess.BB_RANK_2 if us else chess.BB_RANK_7
    if not board.has_kingside_castling_rights(us):
        return
    for move in moves:
        if (chess.BB_SQUARES[move.to_square] & home and board.attackers_mask(not us, move.from_square) & board.pawns
                and board.attackers_mask(us, move.to_square) & board.kings and not context.captures_on_landing(move)):
            yield Explanation(move, "bishop_evades_pawn_to_shelter_king_before_castling",
                              ("The bishop evades a pawn by returning in front of its king before castling.",),
                              lines=((move,),))
