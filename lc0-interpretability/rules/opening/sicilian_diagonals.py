"""Attacks on the d-file knight and on the long diagonal after ...a6 and ...e6."""

import chess

from .open_d_file import exchanged_c_for_d
from ..core import Explanation
from ..geometry import play
from ..queries import CENTER, moves_by
from ..registry import rule


def advanced_a_and_e_pawns(board, color):
    third = chess.BB_RANK_3 if color else chess.BB_RANK_6
    pawns = board.pieces_mask(chess.PAWN, color) & third
    return bool(pawns & chess.BB_FILE_A and pawns & chess.BB_FILE_E)


@rule(moves=moves_by(chess.BISHOP, capture=False, from_mask=chess.BB_BACKRANKS & chess.BB_FILE_F))
def bishop_develops_behind_knight(context, moves):
    board = context.board
    us = board.turn
    if not board.has_kingside_castling_rights(us) or not advanced_a_and_e_pawns(board, not us):
        return
    knights = board.pieces_mask(chess.KNIGHT, us) & CENTER & chess.BB_FILE_D
    for move in moves:
        end = move.to_square
        if not chess.BB_SQUARES[end + (8 if us else -8)] & knights or context.captures_on_landing(move):
            continue
        pawns = context.child(move).attacks_mask(end) & CENTER & board.pieces_mask(chess.PAWN, us)
        if pawns:
            yield Explanation(move, "bishop_develops_behind_knight_against_a_and_e_pawn_setup",
                              ("With the opposing a- and e-pawns one step out, the bishop supports the center and clears castling.",),
                              bindings=(("pawn", chess.lsb(pawns)),))


@rule(when=exchanged_c_for_d)
def queen_and_bishop_after_a_pawn_advance(context):
    board = context.board
    us = board.turn
    if not advanced_a_and_e_pawns(board, us):
        return
    knights = board.pieces_mask(chess.KNIGHT, not us)
    if not knights & CENTER:
        return
    home = chess.BB_RANK_2 if us else chess.BB_RANK_7
    for move in context.query(moves_by(chess.QUEEN, capture=False, from_mask=chess.BB_BACKRANKS,
                                       to_mask=home & chess.BB_FILE_C)):
        child = context.child(move)
        for attack in child.generate_legal_moves(from_mask=knights, to_mask=chess.BB_FILE_B):
            if child.is_capture(attack) or not chess.BB_KNIGHT_ATTACKS[attack.to_square] & chess.BB_SQUARES[move.to_square]:
                continue
            after = play(child, attack)
            for take in after.generate_legal_captures(from_mask=board.pawns & chess.BB_FILE_A,
                                                      to_mask=chess.BB_SQUARES[attack.to_square]):
                if child.attacks_mask(move.to_square) & CENTER and not context.captures_on_landing(move):
                    yield Explanation(move, "queen_uses_half_open_c_file_with_a_pawn_stopping_knight_tempo",
                                      ("The queen controls the center from the c-file. The a-pawn can take a knight jumping at it.",),
                                      lines=((move, attack, take),))
    # Once the other bishop attacks the d-knight it can continue along
    # that diagonal after Nxc6, giving an alternative to recapturing.
    if any(board.attackers_mask(us, n) & board.bishops for n in chess.scan_forward(knights & CENTER)):
        return
    for move in context.query(moves_by(chess.BISHOP, capture=False, from_mask=chess.BB_BACKRANKS,
                                       to_mask=home & chess.BB_FILE_B)):
        child = context.child(move)
        targets = child.attacks_mask(move.to_square) & CENTER & board.pieces_mask(chess.PAWN, not us)
        if not targets:
            continue
        # The bishop can replace the queen knight if it develops and is exchanged.
        ready = play(child, chess.Move.null())
        for step in ready.generate_legal_moves(from_mask=ready.knights & chess.BB_BACKRANKS, to_mask=chess.BB_FILE_C):
            after = play(ready, step)
            for take in after.generate_legal_captures(from_mask=knights & CENTER, to_mask=chess.BB_SQUARES[step.to_square]):
                if play(after, take).is_legal(chess.Move(move.to_square, step.to_square)):
                    yield Explanation(move, "bishop_targets_center_and_prepares_queen_knight_recapture",
                                      ("The bishop attacks the center and can recapture if the queen knight develops and is exchanged.",),
                                      bindings=(("pawn", chess.lsb(targets)), ("recapture", step.to_square)))


@rule(moves=moves_by(chess.KNIGHT, capture=False, from_mask=CENTER))
def knight_evades_queen_behind_bishop_screen(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        start, end = move.from_square, move.to_square
        if not board.attackers_mask(not us, start) & board.queens or context.captures_on_landing(move):
            continue
        if not (board.attackers_mask(us, end) & board.pawns and chess.BB_KNIGHT_ATTACKS[end] & CENTER & ~board.occupied):
            continue
        for queen in chess.scan_forward(board.pieces_mask(chess.QUEEN, us) & chess.BB_FILES[chess.square_file(start)]):
            screen = chess.between(queen, start) & board.occupied
            if chess.popcount(screen) == 1 and screen & board.bishops & board.occupied_co[us]:
                yield Explanation(move, "knight_escapes_queen_when_bishop_screens_own_queen",
                                  ("A bishop screens the queen's defense. The attacked knight retreats under pawn cover, retaining central control.",),
                                  bindings=(("bishop", chess.lsb(screen)), ("queen", queen)))


@rule(moves=moves_by(chess.BISHOP, capture=False))
def bishop_and_queen_against_central_knight(context, moves):
    board = context.board
    us = board.turn
    for knight in chess.scan_forward(board.knights & CENTER):
        if board.color_at(knight) == us:
            continue
        defenders = board.attackers_mask(not us, knight) & board.bishops
        queens = board.attackers_mask(us, knight) & board.queens
        if not defenders or not queens:
            continue
        for move in moves:
            if not chess.BB_SQUARES[move.from_square] & chess.BB_BACKRANKS:
                continue
            child = context.child(move)
            if knight in child.attacks(move.to_square) and child.attackers_mask(us, move.to_square) & queens:
                yield Explanation(move, "queen_backed_bishop_develops_against_bishop_guarded_knight",
                                  ("The bishop develops between the queen and the central knight, retaining pressure with queen support.",),
                                  bindings=(("knight", knight), ("queen", chess.lsb(queens))))


@rule(moves=moves_by(chess.BISHOP, capture=False, from_mask=chess.BB_FILE_D))
def bishop_uncovers_queen_defense(context, moves):
    board = context.board
    us = board.turn
    for knight in chess.scan_forward(board.pieces_mask(chess.KNIGHT, us) & CENTER & chess.BB_FILE_D):
        guards = board.attackers_mask(us, knight) & board.bishops
        enemies = board.attackers_mask(not us, knight) & board.bishops
        if not guards or not enemies:
            continue
        for move in moves:
            child = context.child(move)
            queens = child.attackers_mask(us, knight) & board.queens & chess.BB_FILE_D
            if (not queens or board.attackers_mask(us, knight) & queens or context.captures_on_landing(move)
                    or not child.attackers_mask(us, move.to_square) & queens):
                continue
            for take in child.generate_legal_captures(from_mask=enemies, to_mask=chess.BB_SQUARES[knight]):
                after = play(child, take)
                for reply in after.generate_legal_captures(from_mask=queens, to_mask=chess.BB_SQUARES[knight]):
                    traded = play(after, reply)
                    for swap in traded.generate_legal_captures(from_mask=traded.queens, to_mask=chess.BB_SQUARES[knight]):
                        final = play(traded, swap)
                        for back in final.generate_legal_captures(from_mask=guards, to_mask=chess.BB_SQUARES[knight]):
                            yield Explanation(move, "bishop_steps_aside_to_restore_queen_defense_of_knight",
                                              ("The bishop uncovers a queen recapture. The other bishop can complete the queen trade.",),
                                              lines=((move, take, reply, swap, back),))
