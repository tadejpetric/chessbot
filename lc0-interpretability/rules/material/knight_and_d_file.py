"""Preparing a rook attack on the d-pawn by rerouting a knight."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import CENTER, moves_by
from ..registry import rule


def knight_screen(board, color):
    knight = chess.D2 if color else chess.D7
    pawn = chess.D5 if color else chess.D4
    if (board.piece_at(knight) == chess.Piece(chess.KNIGHT, color)
            and board.piece_at(pawn) == chess.Piece(chess.PAWN, not color)):
        return knight, pawn


@rule(moves=moves_by(chess.ROOK, from_mask=chess.BB_FILE_F, to_mask=chess.BB_FILE_D, capture=False))
def rook_behind_knight(context, moves):
    board = context.board
    us = board.turn
    if not (pair := knight_screen(board, us)):
        return
    knight, pawn = pair
    for move in moves:
        start, end = move.from_square, move.to_square
        if not chess.BB_SQUARES[end] & chess.BB_BACKRANKS or context.captures_on_landing(move):
            continue
        if not (chess.BB_KNIGHT_ATTACKS[knight] & chess.BB_SQUARES[start]
                and board.pieces_mask(chess.QUEEN, not us) & chess.BB_FILE_D
                and board.pieces_mask(chess.ROOK, us) & chess.BB_FILE_A):
            continue
        yield Explanation(move, "king_rook_aligns_with_d_pawn_freeing_knight_retreat",
                          ("The king rook moves behind the knight on the opposing queen's file."
                           " It vacates a retreat square for that knight.",),
                          bindings=(("knight", knight), ("pawn", pawn)), lines=((move,),))


@rule(moves=moves_by(chess.KNIGHT, from_mask=chess.BB_FILE_D, to_mask=chess.BB_BACKRANKS, capture=False))
def knight_clears_rook_file(context, moves):
    board = context.board
    us = board.turn
    if not (pair := knight_screen(board, us)):
        return
    knight, pawn = pair
    for move in moves:
        end = move.to_square
        if move.from_square != knight or not chess.BB_SQUARES[end] & chess.BB_FILE_F:
            continue
        child = context.child(move)
        if (child.attackers_mask(us, end) & board.rooks & chess.BB_BACKRANKS
                and child.attackers_mask(us, pawn) & board.rooks & chess.BB_FILE_D
                and not context.captures_on_landing(move)):
            yield Explanation(move, "knight_retreat_to_f_file_opens_rook_attack_on_d_pawn",
                              ("The knight retreats under rook cover and clears the d-file"
                               " for that rook to attack a pawn.",), bindings=(("pawn", pawn),), lines=((move,),))


@rule(moves=moves_by(chess.ROOK, target=chess.PAWN, to_mask=CENTER))
def rook_takes_pawn_with_bishop_tempo(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        targets = context.child(move).attacks_mask(end)
        if (targets & board.pieces_mask(chess.BISHOP, not us) and targets & board.pieces_mask(chess.PAWN, not us)
                and not context.captures_on_landing(move)):
            yield Explanation(move, "rook_takes_center_pawn_attacking_another_pawn_and_bishop",
                              ("The rook takes a central pawn safely and attacks both a bishop and a second pawn.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.BISHOP, capture=False))
def move_off_rook_file_to_guard_pawn(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        start, end = move.from_square, move.to_square
        file = chess.BB_FILES[chess.square_file(start)]
        rooks = board.attackers_mask(us, start) & board.rooks & file
        if not (rooks and board.attackers_mask(us, end) & board.pawns and not context.captures_on_landing(move)):
            continue
        child = context.child(move)
        for pawn in chess.scan_forward(child.attacks_mask(end) & board.pieces_mask(chess.PAWN, us) & CENTER):
            if (not board.is_attacked_by(us, pawn) and board.attackers_mask(not us, pawn) & board.rooks
                    and any(child.attacks_mask(r) & file & board.pieces_mask(chess.PAWN, not us)
                            for r in chess.scan_forward(rooks))):
                yield Explanation(move, "bishop_saves_center_pawn_opening_own_rook_attack_on_pawn",
                                  ("The bishop protects a loose pawn threatened by a rook."
                                   " It uncovers its own rook's attack on a pawn.",),
                                  bindings=(("pawn", pawn),), lines=((move,),))


@rule(moves=moves_by(chess.BISHOP, target=chess.KNIGHT, to_mask=CENTER))
def bishop_removes_knight_preserving_rook_attack(context, moves):
    board = context.board
    us = board.turn
    seventh = chess.BB_RANK_7 if us else chess.BB_RANK_2
    for move in moves:
        end = move.to_square
        if not chess.BB_KNIGHT_ATTACKS[end] & board.pieces_mask(chess.QUEEN, us):
            continue
        rooks = board.attackers_mask(us, end) & board.rooks
        if not rooks:
            continue
        for take in context.captures_on_landing(move):
            if board.piece_type_at(take.from_square) != chess.ROOK:
                continue
            after = play(context.child(move), take)
            for attack in after.generate_legal_captures(from_mask=rooks, to_mask=seventh & after.pawns):
                if not any(play(after, attack).generate_legal_captures(to_mask=chess.BB_SQUARES[attack.to_square])):
                    yield Explanation(move, "bishop_takes_knight_attacking_queen_preserving_rook_invasion",
                                      ("The bishop removes the knight attacking the queen."
                                       " After a rook recapture, the friendly rook that could also take the knight"
                                       " can win a pawn on the seventh rank instead.",),
                                      lines=((move, take, attack),))


@rule(moves=moves_by(chess.ROOK, target=chess.BISHOP, to_mask=CENTER))
def queen_backed_rook_takes_bishop(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        child = context.child(move)
        queens = child.attackers_mask(us, end) & board.queens & chess.BB_FILES[chess.square_file(end)]
        if not queens:
            continue
        for take in context.captures_on_landing(move):
            if child.piece_type_at(take.from_square) != chess.ROOK:
                continue
            after = play(child, take)
            for back in after.generate_legal_captures(from_mask=queens, to_mask=chess.BB_SQUARES[end]):
                if not any(play(after, back).generate_legal_captures(to_mask=chess.BB_SQUARES[end])):
                    yield Explanation(move, "rook_takes_central_bishop_with_safe_queen_recapture_down_file",
                                      ("A rook takes the bishop and attacks an opposing rook."
                                       " A rook exchange leaves the queen able to recapture safely down the file.",),
                                      lines=((move, take, back),))
