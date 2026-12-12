"""Access to an exposed queen through a half-open rook file."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import moves_by
from ..registry import rule


@rule(moves=moves_by(chess.ROOK, capture=False, to_mask=chess.BB_BACKRANKS))
def rook_seeks_queen_on_half_open_file(context, moves):
    board = context.board
    us = board.turn
    queens = board.pieces_mask(chess.QUEEN, not us)
    if not queens:
        return
    for move in moves:
        start, end = move.from_square, move.to_square
        file = chess.BB_FILES[chess.square_file(end)]
        if (chess.square_distance(start, end) != 1 or board.pieces_mask(chess.PAWN, us) & file
                or not board.pieces_mask(chess.PAWN, not us) & file
                or context.captures_on_landing(move)):
            continue
        child = context.child(move)
        for queen in chess.scan_forward(queens):
            rank = chess.BB_RANKS[chess.square_rank(queen)]
            lift = child.attacks_mask(end) & file & rank & ~child.occupied
            if not lift:
                continue
            entry = chess.lsb(lift)
            if (chess.between(queen, entry) & child.occupied
                    or child.attackers_mask(not us, entry) & child.pawns):
                continue
            if board.attacks_mask(queen) & chess.BB_SQUARES[start]:
                yield Explanation(move, "rook_escapes_queen_with_lift",
                                  ("The rook steps out of the queen's attack while preparing to attack her.",),
                                  bindings=(("queen", queen), ("entry", entry)))
            yield Explanation(move, "rook_prepares_lift_against_queen",
                              ("The rook steps onto a half-open file with a clear route to attack the queen from the side.",),
                              bindings=(("entry", entry), ("queen", queen)), lines=((move,),))


@rule(moves=moves_by(chess.ROOK, capture=False))
def rook_leaves_bishop_attack_for_center(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        if not board.attackers_mask(not us, move.from_square) & board.bishops:
            continue
        file = chess.BB_FILES[chess.square_file(move.to_square)]
        if (file & board.pieces_mask(chess.PAWN, us) and file & (chess.BB_FILE_D | chess.BB_FILE_E)
                and not context.captures_on_landing(move)):
            yield Explanation(move, "rook_evades_bishop_to_back_center_pawn",
                              ("The rook escapes a bishop attack and backs its central pawn.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.ROOK, capture=False, to_mask=chess.BB_FILE_A | chess.BB_FILE_H))
def rook_attacks_queen_in_front_of_own_pawn(context, moves):
    board = context.board
    us = board.turn
    third = chess.BB_RANK_3 if us else chess.BB_RANK_6
    for move in moves:
        end = move.to_square
        if not chess.BB_SQUARES[end] & third or not context.child(move).attackers_mask(us, end) & board.queens:
            continue
        file = chess.BB_FILES[chess.square_file(end)]
        child = context.child(move)
        targets = child.attacks_mask(end) & file
        if not (targets & board.pieces_mask(chess.QUEEN, not us) and targets & board.pieces_mask(chess.PAWN, us)):
            continue
        for take in context.captures_on_landing(move):
            if board.piece_type_at(take.from_square) == chess.QUEEN:
                after = play(child, take)
                for back in after.generate_legal_captures(from_mask=after.queens, to_mask=chess.BB_SQUARES[end]):
                    yield Explanation(move, "rook_swings_in_front_of_edge_pawn_attacking_queen_under_queen_cover",
                                      ("The rook swings to the wing, attacking the queen and defending the edge pawn."
                                       " The friendly queen can recapture.",), lines=((move, take, back),))
