"""Center play around a kingside fianchetto and an advanced f-pawn."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import CENTER, moves_by
from ..registry import rule


def kingside_fianchetto(context):
    board = context.board
    us = board.turn
    third = chess.BB_RANK_3 if us else chess.BB_RANK_6
    return board.pieces_mask(chess.PAWN, us) & third & chess.BB_FILE_G


@rule(when=kingside_fianchetto)
def restrain_center_pair(context):
    board = context.board
    us = board.turn
    enemy = board.pieces_mask(chess.PAWN, not us) & CENTER
    if not enemy & chess.BB_FILE_D or not enemy & chess.BB_FILE_E:
        return
    for move in context.moves_by_piece.get(chess.PAWN, ()):
        if abs(move.to_square - move.from_square) != 8:
            continue
        if not chess.BB_SQUARES[move.to_square] & chess.BB_FILE_D:
            continue
        restrained = chess.BB_PAWN_ATTACKS[us][move.to_square] & CENTER & chess.BB_FILE_E
        if restrained and not restrained & board.occupied:
            yield Explanation(move, "fianchetto_restrains_center_pair",
                              ("With the g-pawn advanced, a short d-pawn push controls the e-pawn's advance.",),
                              bindings=(("controlled", chess.lsb(restrained)),))


@rule(when=kingside_fianchetto)
def knight_develops_behind_fianchetto(context):
    board = context.board
    us = board.turn
    for move in context.query(moves_by(chess.KNIGHT, from_mask=chess.BB_BACKRANKS, capture=False)):
        target = (chess.BB_KNIGHT_ATTACKS[move.to_square] & CENTER & chess.BB_FILE_E
                  & board.pieces_mask(chess.PAWN, not us))
        if not target or not chess.BB_SQUARES[move.to_square] & chess.BB_FILE_F:
            continue
        advance = chess.lsb(target) + (-8 if us else 8)
        if (board.attackers_mask(us, advance) & board.pawns
                or not board.pieces_mask(chess.PAWN, us) & chess.BB_FILE_D):
            yield Explanation(move, "fianchetto_knight_attacks_center",
                              ("The king knight develops against the e-pawn with the g-pawn already advanced.",
                               "The d-pawn has either restrained the e-pawn advance or left the file.",),
                              bindings=(("pawn", chess.lsb(target)),))


@rule(moves=moves_by(chess.BISHOP, capture=False, from_mask=chess.BB_BACKRANKS))
def developing_bishop_protects_center(context, moves):
    board = context.board
    us = board.turn
    pawns = board.pieces_mask(chess.PAWN, us) & CENTER
    for move in moves:
        if context.captures_on_landing(move) and not board.attackers_mask(us, move.to_square) & board.pawns:
            continue
        for pawn in chess.scan_forward(context.child(move).attacks_mask(move.to_square) & pawns):
            attackers = board.attackers_mask(not us, pawn)
            other = pawns & ~chess.BB_SQUARES[pawn]
            if (attackers & board.bishops and chess.popcount(other) == 1
                    and board.attackers_mask(us, chess.lsb(other)) & board.knights):
                yield Explanation(move, "bishop_develops_to_reinforce_center_pair",
                                  ("The bishop reinforces one center pawn while a knight guards the other.",),
                                  bindings=(("pawn", pawn),))
            if attackers & board.queens and not board.is_attacked_by(us, pawn):
                yield Explanation(move, "developing_bishop_guards_pawn_from_queen",
                                  ("The developing bishop defends a loose center pawn attacked by the queen.",),
                                  bindings=(("pawn", pawn),))


@rule(moves=moves_by(chess.KNIGHT, from_mask=chess.BB_BACKRANKS, capture=False))
def knight_follows_f_pawn(context, moves):
    board = context.board
    us = board.turn
    fourth = chess.BB_RANK_4 if us else chess.BB_RANK_5
    pushed = board.pieces_mask(chess.PAWN, us) & chess.BB_FILE_F & fourth
    for move in moves:
        if (pushed and move.to_square == chess.lsb(pushed) - (8 if us else -8)
                and board.pieces_mask(chess.PAWN, us) & CENTER
                and not context.captures_on_landing(move)):
            yield Explanation(move, "knight_develops_behind_advanced_f_pawn",
                              ("The knight develops immediately behind the advanced f-pawn.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.QUEEN, from_mask=chess.BB_BACKRANKS, capture=False))
def queen_steps_up_to_guard_f_pawn(context, moves):
    board = context.board
    us = board.turn
    fourth = chess.BB_RANK_4 if us else chess.BB_RANK_5
    targets = board.pieces_mask(chess.PAWN, us) & chess.BB_FILE_F & fourth
    for move in moves:
        if not targets or abs(move.to_square - move.from_square) != 8:
            continue
        pawn = chess.lsb(targets)
        if (board.attackers_mask(not us, pawn) & board.queens
                and not board.is_attacked_by(us, pawn)
                and context.child(move).attacks_mask(move.to_square) & targets):
            yield Explanation(move, "queen_steps_up_to_guard_f_pawn",
                              ("The queen steps forward to defend a loose advanced f-pawn against the opposing queen.",),
                              bindings=(("pawn", pawn),))


@rule(moves=moves_by(chess.KNIGHT, from_mask=chess.BB_BACKRANKS, capture=False))
def knight_develops_around_f_pawn(context, moves):
    board = context.board
    us = board.turn
    third = chess.BB_RANK_3 if us else chess.BB_RANK_6
    if (not board.pieces_mask(chess.PAWN, us) & third & chess.BB_FILE_F
            or not board.has_kingside_castling_rights(us)):
        return
    for move in moves:
        if not chess.BB_SQUARES[move.from_square] & chess.BB_FILE_G or context.captures_on_landing(move):
            continue
        if chess.BB_SQUARES[move.to_square] & chess.BB_FILE_E:
            ready = play(context.child(move), chess.Move.null())
            if any(ready.is_kingside_castling(castle) for castle in ready.generate_castling_moves()):
                yield Explanation(move, "knight_develops_inward_around_f_pawn_clearing_castling",
                                  ("With the f-pawn occupying the normal development square, the knight"
                                   " develops inward to the e-file and clears short castling.",),
                                  lines=((move,),))
        elif chess.BB_SQUARES[move.to_square] & chess.BB_FILE_H:
            if any(other.from_square == move.from_square and chess.BB_SQUARES[other.to_square] & chess.BB_FILE_E
                   and not context.captures_on_landing(other) for other in moves):
                continue
            yield Explanation(move, "knight_develops_around_f_pawn",
                              ("The f-pawn occupies the knight's usual post and there is no uncontested"
                               " development on the e-file. The rim move clears a square for castling.",),
                              lines=((move,),))
