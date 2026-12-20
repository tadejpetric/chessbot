"""Attacks on a central pawn chain and the pieces shielding a queen."""

import chess

from ..core import Explanation
from ..queries import CENTER, EDGE_FILES, moves_by
from ..registry import rule


@rule(moves=moves_by(chess.KNIGHT, from_mask=chess.BB_FILE_F, to_mask=EDGE_FILES, capture=False))
def knight_clears_rook_pawn_for_outpost(context, moves):
    board = context.board
    us = board.turn
    own = board.pieces_mask(chess.PAWN, us)
    if not (own & chess.BB_FILE_F and board.pieces_mask(chess.ROOK, us) & chess.BB_FILE_F):
        return
    for move in moves:
        end = move.to_square
        if context.captures_on_landing(move):
            continue
        for post in chess.scan_forward(chess.BB_KNIGHT_ATTACKS[end] & chess.BB_FILE_F):
            if board.occupied & chess.BB_SQUARES[post] or not board.attackers_mask(us, post) & own & CENTER:
                continue
            targets = chess.BB_KNIGHT_ATTACKS[post] & board.occupied_co[not us]
            if targets & board.knights and targets & board.pawns:
                yield Explanation(move, "knight_clears_f_pawn_en_route_to_supported_fork",
                                  ("A knight clears the rook-backed f-pawn and heads for a pawn-supported fork.",),
                                  bindings=(("outpost", post), ("knight", chess.lsb(targets & board.knights))))


@rule(moves=moves_by(chess.KNIGHT, capture=False))
def knight_opens_queen_rank(context, moves):
    board = context.board
    us = board.turn
    king_file = chess.BB_FILES[chess.square_file(board.king(us))]
    if board.pieces_mask(chess.PAWN, us) & king_file:
        return
    second = chess.BB_RANK_2 if us else chess.BB_RANK_7
    for queen in chess.scan_forward(board.pieces_mask(chess.QUEEN, us) & second):
        for move in moves:
            start, end = move.from_square, move.to_square
            if (not chess.BB_SQUARES[end] & king_file or context.captures_on_landing(move)
                    or not board.attacks_mask(queen) & second & chess.BB_SQUARES[start]):
                continue
            if context.child(move).attacks_mask(queen) & second & king_file:
                yield Explanation(move, "knight_clears_queen_ray_to_exposed_king_file",
                                  ("The knight steps onto the open king file, letting the queen guard the square behind it.",),
                                  lines=((move,),))


@rule(moves=moves_by(chess.BISHOP, capture=False))
def queen_backed_bishop_challenge(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        start, end = move.from_square, move.to_square
        child = context.child(move)
        if not child.attackers_mask(us, end) & board.queens:
            continue
        attacks = child.attacks_mask(end) & board.occupied_co[not us]
        file = chess.BB_FILES[chess.square_file(end)]
        if (attacks & board.bishops and board.pieces_mask(chess.KING, not us) & file
                and not file & board.pieces_mask(chess.PAWN, not us)):
            yield Explanation(move, "queen_backed_bishop_challenges_bishop_on_exposed_king_file",
                              ("The queen-backed bishop offers an exchange from a file left open in front of the king.",),
                              lines=((move,),))
        if (attacks & board.knights and board.attackers_mask(not us, start) & board.pawns
                and not context.captures_on_landing(move)):
            yield Explanation(move, "bishop_escapes_pawn_attacking_knight_under_queen_cover",
                              ("The bishop escapes the pawn with a threat against a knight and queen support.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.KNIGHT, target=chess.PAWN))
def knight_recaptures_with_bishop_and_rook(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        support = board.attackers_mask(us, move.to_square)
        if support & board.bishops and support & board.rooks and not context.captures_on_landing(move):
            yield Explanation(move, "knight_takes_pawn_under_rook_and_bishop_cover",
                              ("The knight takes a pawn on a square protected by both rook and bishop.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.QUEEN, capture=False))
def queen_escapes_bishop_attacking_near_corner(context, moves):
    board = context.board
    us = board.turn
    home = chess.BB_RANK_7 if us else chess.BB_RANK_2
    for move in moves:
        start, end = move.from_square, move.to_square
        if (not board.attackers_mask(not us, start) & board.bishops
                or not board.attackers_mask(us, end) & board.pawns or context.captures_on_landing(move)):
            continue
        targets = context.child(move).attacks_mask(end) & board.pieces_mask(chess.PAWN, not us) & home
        for pawn in chess.scan_forward(targets & chess.BB_FILES[chess.square_file(end)]):
            if not board.is_attacked_by(not us, pawn):
                yield Explanation(move, "queen_evades_bishop_with_file_attack_on_loose_home_pawn",
                                  ("The queen escapes a bishop to a pawn-supported square and attacks a loose pawn down the file.",),
                                  bindings=(("pawn", pawn),))


@rule(moves=moves_by(chess.PAWN, capture=False))
def pawn_tactics_on_bishop_ray(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        attacked = chess.BB_PAWN_ATTACKS[us][end]
        for pawn in chess.scan_forward(attacked & board.pieces_mask(chess.PAWN, not us) & CENTER):
            for bishop in chess.scan_forward(board.attackers_mask(us, pawn) & board.bishops):
                for queen in board.pieces(chess.QUEEN, not us):
                    if chess.between(bishop, queen) & board.occupied == chess.BB_SQUARES[pawn]:
                        yield Explanation(move, "pawn_challenges_center_pawn_pinned_to_queen_by_bishop",
                                          ("The pawn challenges a central pawn screening the queen from a bishop.",),
                                          bindings=(("pawn", pawn), ("bishop", bishop), ("queen", queen)))
        if not chess.BB_SQUARES[end] & CENTER:
            continue
        for bishop in chess.scan_forward(attacked & board.pieces_mask(chess.BISHOP, not us)):
            for queen in board.pieces(chess.QUEEN, us):
                between = chess.between(bishop, queen) & board.occupied
                if (chess.popcount(between) == 1 and between & board.pawns & board.occupied_co[us]
                        and between & board.attackers_mask(us, end)):
                    yield Explanation(move, "center_pawn_chases_bishop_pinning_pawn_to_queen",
                                      ("The central push attacks a bishop pinning the pawn that backs the advance.",),
                                      bindings=(("bishop", bishop), ("queen", queen)))


@rule(moves=moves_by(chess.ROOK, capture=False, from_mask=chess.BB_BACKRANKS,
                    to_mask=chess.BB_FILE_D | chess.BB_FILE_E))
def centralize_spare_rook(context, moves):
    board = context.board
    us = board.turn
    knights = board.pieces_mask(chess.KNIGHT, us)
    if not knights:
        return
    for move in moves:
        end = move.to_square
        file = chess.BB_FILES[chess.square_file(end)]
        # Opposed pawns shut this file even if the piece in front of the rook moves.
        white = board.pieces_mask(chess.PAWN, chess.WHITE) & file
        if (white << 8) & board.pieces_mask(chess.PAWN, chess.BLACK):
            continue
        backed = context.child(move).attacks_mask(end) & file & (board.bishops | board.queens) & board.occupied_co[us]
        if not backed or board.attacks_mask(move.from_square) & knights:
            continue
        for other in moves:
            if other.to_square != end or other == move:
                continue
            guarded = board.attacks_mask(other.from_square) & knights & chess.BB_FILES[chess.square_file(other.from_square)]
            if guarded and not context.child(other).attacks_mask(end) & guarded:
                yield Explanation(move, "rook_backs_central_piece_preserving_other_rooks_knight_guard",
                                  ("A rook backs a central piece, leaving its partner on the file where it guards a knight.",),
                                  bindings=(("knight", chess.lsb(guarded)), ("backed", chess.lsb(backed))),
                                  lines=((move,), (other,)))
