"""Coordinated attacks on the pawn shield and defensive queen maneuvers."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import CENTER, moves_by
from ..registry import rule


@rule(moves=moves_by(chess.PAWN, capture=False, from_mask=chess.BB_FILE_B | chess.BB_FILE_G))
def pawn_opens_bishop_route_to_queen(context, moves):
    board = context.board
    us = board.turn
    home = chess.BB_RANK_1 if us else chess.BB_RANK_8
    for move in moves:
        start, end = move.from_square, move.to_square
        if abs(end - start) != 8 or context.captures_on_landing(move):
            continue
        if not board.attackers_mask(us, start) & board.bishops & home:
            continue
        for queen in chess.scan_forward(board.attackers_mask(us, start) & board.queens):
            if (chess.square_rank(end) == chess.square_rank(queen)
                    and board.attacks_mask(queen) & CENTER & board.pieces_mask(chess.PAWN, us)):
                yield Explanation(move, "pawn_clears_bishop_diagonal_behind_center_supporting_queen",
                                  ("A pawn beside the queen frees a bishop route behind the queen and its central pawn.",),
                                  bindings=(("queen", queen), ("bishop_entry", start)))


@rule(moves=moves_by(chess.BISHOP, capture=False))
def bishop_skewers_queen_and_rook(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        child = context.child(move)
        end = move.to_square
        if not child.attackers_mask(us, end) & board.queens:
            continue
        queens = child.attacks_mask(end) & board.pieces_mask(chess.QUEEN, not us)
        for rook in board.pieces(chess.ROOK, not us):
            screen = chess.between(end, rook) & child.occupied
            if (screen & queens and chess.popcount(screen) == 1
                    and chess.square_rank(rook) != chess.square_rank(end)
                    and chess.square_file(rook) != chess.square_file(end)):
                yield Explanation(move, "queen_backed_bishop_skewers_queen_and_rook",
                                  ("The queen backs a bishop skewer of the opposing queen and rook.",),
                                  bindings=(("queen", chess.lsb(screen)), ("rook", rook)))


@rule(moves=moves_by(chess.ROOK, target=chess.BISHOP))
def rook_captures_toward_shelter(context, moves):
    board = context.board
    us = board.turn
    near = chess.BB_RANK_7 if us else chess.BB_RANK_2
    for move in moves:
        end = move.to_square
        child = context.child(move)
        if not (child.attackers_mask(us, end) & board.queens and not context.captures_on_landing(move)):
            continue
        target = child.attacks_mask(end) & chess.BB_FILES[chess.square_file(end)] & near
        if target & board.pieces_mask(chess.PAWN, not us):
            yield Explanation(move, "rook_takes_bishop_attacking_home_pawn_under_queen_cover",
                              ("The queen protects the rook as it captures a bishop and attacks a home pawn down the file.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.QUEEN, capture=False))
def queen_attacks_two_pawns(context, moves):
    board = context.board
    us = board.turn
    pawns = board.pieces_mask(chess.PAWN, not us)
    if not pawns & CENTER:
        return
    for move in moves:
        end = move.to_square
        if not board.attackers_mask(us, end) & board.pawns or context.captures_on_landing(move):
            continue
        targets = context.child(move).attacks_mask(end) & pawns
        file = chess.BB_FILES[chess.square_file(end)]
        if targets & CENTER & file and targets & (chess.BB_FILE_A | chess.BB_FILE_H):
            yield Explanation(move, "pawn_backed_queen_attacks_central_and_edge_pawns",
                              ("A pawn-supported queen attacks both the center and an edge pawn.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.ROOK, capture=False))
def rook_attacks_king_shelter(context, moves):
    board = context.board
    us = board.turn
    king = board.king(not us)
    shelter = board.pieces_mask(chess.PAWN, not us) & chess.BB_KING_ATTACKS[king]
    if not shelter or not board.pieces_mask(chess.QUEEN, us):
        return
    for move in moves:
        end = move.to_square
        file = chess.BB_FILES[chess.square_file(end)]
        child = context.child(move)
        if (child.attackers_mask(us, end) & board.queens & file
                and child.attacks_mask(end) & shelter & file
                and not board.attacks_mask(move.from_square) & shelter):
            yield Explanation(move, "queen_backed_rook_attacks_shelter_down_file",
                              ("The rook steps in front of the queen to press a shelter pawn on their common file.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.KNIGHT, to_mask=CENTER, capture=False))
def knight_blockades_center(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        defenders = board.attackers_mask(us, end)
        if (defenders & board.queens and defenders & board.pawns and defenders & board.rooks
                and chess.BB_SQUARES[end + (8 if us else -8)] & board.pieces_mask(chess.PAWN, not us)):
            yield Explanation(move, "knight_blockades_center_with_rook_queen_and_pawn_cover",
                              ("The knight blockades a central pawn with support from a rook, queen and pawn.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.QUEEN, capture=False, check=False))
def queen_exploits_pinned_shelter(context, moves):
    board = context.board
    us = board.turn
    shelter = board.pieces_mask(chess.PAWN, not us) & chess.BB_KING_ATTACKS[board.king(not us)]
    for pawn in chess.scan_forward(shelter):
        if not board.is_pinned(not us, pawn):
            continue
        for move in moves:
            if not chess.BB_SQUARES[move.to_square] & chess.BB_PAWN_ATTACKS[not us][pawn]:
                continue
            child = context.child(move)
            passed = play(child, chess.Move.null())
            take = chess.Move(move.to_square, pawn)
            if not context.captures_on_landing(move) and passed.is_legal(take) and play(passed, take).is_checkmate():
                yield Explanation(move, "queen_enters_pinned_pawn_attack_threatening_mate",
                                  ("The pinned pawn cannot take the queen. After a pass the queen captures it with mate.",),
                                  bindings=(("pinned_pawn", pawn), ("entry", move.to_square)))


@rule(moves=moves_by(chess.QUEEN, capture=False, to_mask=chess.BB_BACKRANKS))
def queen_stops_mate_on_shelter(context, moves):
    board = context.board
    us = board.turn
    king = board.king(us)
    if board.is_check():
        return
    shelter = board.pieces_mask(chess.PAWN, us) & chess.BB_KING_ATTACKS[king]
    for pawn in chess.scan_forward(shelter):
        for queen in chess.scan_forward(board.attackers_mask(not us, pawn) & board.queens):
            capture = chess.Move(queen, pawn)
            passed = play(board, chess.Move.null())
            if not passed.is_legal(capture) or not play(passed, capture).is_checkmate():
                continue
            for move in moves:
                child = context.child(move)
                back = chess.Move(move.to_square, pawn)
                if (chess.square_distance(move.to_square, king) == 1
                        and child.is_legal(capture) and play(child, capture).is_legal(back)):
                    yield Explanation(move, "queen_returns_beside_king_to_stop_mate_on_shelter",
                                      ("The queen returns beside the king and can recapture on the threatened mating square.",),
                                      lines=((move, capture, back),))


@rule(moves=moves_by(chess.ROOK, capture=False))
def rook_lift_to_reinforce_attack(context, moves):
    board = context.board
    us = board.turn
    king = board.king(not us)
    near = chess.BB_KING_ATTACKS[king] & board.pieces_mask(chess.PAWN, not us)
    third = chess.BB_RANK_3 if us else chess.BB_RANK_6
    for pawn in chess.scan_forward(near):
        pressure = board.attackers_mask(us, pawn)
        if not (pressure & board.queens and pressure & board.rooks):
            continue
        for move in moves:
            end = move.to_square
            if (not chess.BB_SQUARES[end] & third or pressure & chess.BB_SQUARES[move.from_square]
                    or not board.attackers_mask(us, end) & board.bishops or context.captures_on_landing(move)):
                continue
            file = chess.BB_FILES[chess.square_file(pawn)]
            if context.child(move).attacks_mask(end) & file & third:
                yield Explanation(move, "spare_rook_lifts_to_join_queen_rook_shelter_attack",
                                  ("The spare rook lifts to a bishop-supported square with a lateral route to the attacked pawn's file.",),
                                  bindings=(("pawn", pawn), ("lift", end)))
