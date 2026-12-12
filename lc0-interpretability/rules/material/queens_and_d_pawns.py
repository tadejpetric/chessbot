"""Center play when queens and bishops share the long diagonals."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import CENTER, moves_by
from ..registry import rule


@rule(moves=moves_by(chess.QUEEN, to_mask=chess.BB_FILE_D | chess.BB_FILE_E, capture=False))
def queen_escapes_bishop_covering_two_pawns(context, moves):
    board = context.board
    us = board.turn
    third = chess.BB_RANK_3 if us else chess.BB_RANK_6
    pawns = board.pieces_mask(chess.PAWN, us) & third & (chess.BB_FILE_D | chess.BB_FILE_E)
    if pawns.bit_count() != 2:
        return
    for move in moves:
        start, end = move.from_square, move.to_square
        if not board.attackers_mask(not us, start) & board.bishops or context.captures_on_landing(move):
            continue
        if context.child(move).attacks_mask(end) & pawns == pawns:
            yield Explanation(move, "queen_escapes_bishop_covering_both_center_pawns_on_third",
                              ("The queen escapes a bishop attack and covers both central pawns.",), lines=((move,),))


@rule(moves=moves_by(chess.PAWN, from_mask=chess.BB_FILE_D, to_mask=CENTER, capture=False))
def central_pushes_on_bishop_diagonal(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        start, end = move.from_square, move.to_square
        if abs(end - start) != 8:
            continue
        child = context.child(move)
        queens = child.attackers_mask(us, end) & board.queens & chess.BB_FILE_D
        rooks = child.attackers_mask(us, end) & board.rooks & chess.BB_RANKS[chess.square_rank(end)]
        for take in context.captures_on_landing(move):
            after = play(child, take)
            if chess.BB_SQUARES[take.from_square] & board.bishops:
                if queens and child.attacks_mask(end) & chess.BB_SQUARES[take.from_square]:
                    for back in after.generate_legal_captures(from_mask=queens, to_mask=chess.BB_SQUARES[end]):
                        if not exchange_on(play(after, back), end)[0]:
                            yield Explanation(move, "short_d_pawn_push_attacks_bishop_with_queen_recapture",
                                              ("The d-pawn advances against the bishop. The queen behind"
                                               " the pawn can recapture the bishop safely.",), lines=((move, take, back),))
                for back in after.generate_legal_captures(from_mask=after.pawns & chess.BB_FILE_E,
                                                          to_mask=chess.BB_SQUARES[end]):
                    for queen in chess.scan_forward(board.attackers_mask(us, start) & board.queens):
                        targets = (child.attacks_mask(queen) & ~board.attacks_mask(queen)
                                   & board.pieces_mask(chess.PAWN, not us) & chess.BB_FILE_B)
                        if targets:
                            yield Explanation(move, "d_pawn_clears_queen_diagonal_to_b_pawn_with_e_pawn_recapture",
                                              ("The d-pawn opens the queen's diagonal to the b-pawn."
                                               " The e-pawn can answer a bishop capture in the center.",),
                                              bindings=(("target", chess.lsb(targets)),), lines=((move, take, back),))
            if queens and rooks and chess.BB_SQUARES[take.from_square] & board.queens:
                for back in after.generate_legal_captures(from_mask=rooks, to_mask=chess.BB_SQUARES[end]):
                    again = play(after, back)
                    for bishop in again.generate_legal_captures(from_mask=again.bishops, to_mask=chess.BB_SQUARES[end]):
                        last = play(again, bishop)
                        for finish in last.generate_legal_captures(from_mask=queens, to_mask=chess.BB_SQUARES[end]):
                            yield Explanation(move, "lateral_rook_and_queen_back_d_pawn_push_into_battery",
                                              ("The pawn advances onto the queen and bishop diagonal."
                                               " A rook defends it from the side with the queen behind the pawn"
                                               " for the final recapture.",), lines=((move, take, back, bishop, finish),))


@rule(moves=moves_by(chess.QUEEN, capture=False, to_mask=CENTER))
def bishop_backs_queen_in_center(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        if not board.attackers_mask(us, end) & board.bishops or context.captures_on_landing(move):
            continue
        targets = context.child(move).attacks_mask(end)
        pawns = targets & board.pieces_mask(chess.PAWN, not us)
        rooks = targets & board.pieces_mask(chess.ROOK, us) & chess.BB_BACKRANKS
        if rooks and pawns.bit_count() >= 2:
            yield Explanation(move, "bishop_backed_queen_attacks_two_pawns_and_guards_back_rank_rook",
                              ("The queen centralizes with bishop support, attacking two pawns"
                               " and covering a back-rank rook.",),
                              bindings=(("rook", chess.lsb(rooks)), ("first", chess.lsb(pawns)),
                                        ("second", chess.msb(pawns))), lines=((move,),))


@rule(moves=moves_by(chess.ROOK, from_mask=chess.BB_BACKRANKS, to_mask=chess.BB_CORNERS, capture=False))
def prepare_invasion_under_queen_cover(context, moves):
    board = context.board
    us = board.turn
    home, back = (chess.BB_RANK_1, chess.BB_RANK_8) if us else (chess.BB_RANK_8, chess.BB_RANK_1)
    for move in moves:
        end = move.to_square
        if not chess.BB_SQUARES[end] & home or context.captures_on_landing(move):
            continue
        child = context.child(move)
        entry = child.attacks_mask(end) & back & ~child.occupied
        if not entry:
            continue
        square = chess.lsb(entry)
        guards = child.attackers_mask(us, square) & child.queens & chess.BB_DIAG_ATTACKS[square][0]
        if not (guards and child.attackers_mask(not us, square) & child.rooks & back):
            continue
        if child.attackers_mask(us, end) & child.rooks:
            yield Explanation(move, "rook_takes_open_edge_file_with_queen_backing_back_rank_entry",
                              ("The rook steps onto the open edge file. Its queen covers the far corner"
                               " on a diagonal against the opposing rook.",),
                              bindings=(("entry", square), ("queen", chess.lsb(guards))), lines=((move,),))
