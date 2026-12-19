"""Rook placement around an advanced pawn and queen blockade."""

import chess

from ..core import Explanation
from ..queries import moves_by
from ..registry import rule


@rule(moves=moves_by(chess.ROOK, capture=False, to_mask=chess.BB_BACKRANKS))
def rook_beside_advanced_pawn(context, moves):
    board = context.board
    us = board.turn
    rank = chess.BB_RANK_5 if us else chess.BB_RANK_4
    advanced = board.pieces_mask(chess.PAWN, us) & rank
    for move in moves:
        start, end = move.from_square, move.to_square
        file = chess.BB_FILES[chess.square_file(end)]
        if (file & board.pawns or chess.square_distance(start, board.king(us)) != 1
                or context.captures_on_landing(move)):
            continue
        for pawn in chess.scan_forward(advanced):
            entry = chess.BB_PAWN_ATTACKS[us][pawn] & file
            if (entry and not entry & board.occupied
                    and chess.square_distance(start, end) == 1
                    and abs(chess.square_file(start) - chess.square_file(pawn)) == 2
                    and not chess.between(end, chess.lsb(entry)) & board.occupied_co[us]):
                yield Explanation(move, "king_rook_aligns_with_pawn_supported_entry",
                                  ("The rook beside the king moves one file toward an advanced pawn.",
                                   "The open file leads to a pawn-supported entry on the sixth rank.",),
                                  bindings=(("pawn", pawn), ("entry", chess.lsb(entry))))


@rule(moves=moves_by(chess.ROOK, capture=False))
def rook_attacks_blockading_queen(context, moves):
    board = context.board
    us = board.turn
    queens = board.pieces_mask(chess.QUEEN, not us)
    for move in moves:
        end = move.to_square
        pawns = board.attackers_mask(us, end) & board.pawns
        if not pawns:
            continue
        child = context.child(move)
        for queen in chess.scan_forward(child.attacks_mask(end) & queens):
            pawn = queen - (8 if us else -8)
            if 0 <= pawn < 64 and pawns & chess.BB_SQUARES[pawn]:
                yield Explanation(move, "rook_attacks_queen_blockading_supporting_pawn",
                                  ("The rook attacks the blockading queen from a square guarded by the blocked pawn.",),
                                  bindings=(("pawn", pawn), ("queen", queen)), lines=((move,),))


@rule(moves=moves_by(chess.ROOK, capture=False, to_mask=chess.BB_BACKRANKS))
def flank_rook_contests_file(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        if chess.square_distance(move.from_square, board.king(us)) <= 2:
            continue
        file = chess.BB_FILES[chess.square_file(move.to_square)]
        child = context.child(move)
        ahead = child.attacks_mask(move.to_square) & file
        queens = ahead & board.pieces_mask(chess.QUEEN, us)
        for queen in chess.scan_forward(queens):
            pawns = board.attacks_mask(queen) & file & board.pieces_mask(chess.PAWN, not us)
            if pawns:
                yield Explanation(move, "flank_rook_backs_queen_against_pawn",
                                  ("The distant rook backs the queen on the file of an enemy pawn.",),
                                  bindings=(("queen", queen), ("pawn", chess.lsb(pawns))))
            for pawn in chess.scan_forward(file & board.pieces_mask(chess.PAWN, not us)):
                blockers = chess.between(queen, pawn) & board.occupied
                if (chess.popcount(blockers) == 1 and blockers & board.pieces_mask(chess.KNIGHT, us)
                        and chess.BB_PAWN_ATTACKS[not us][pawn] & board.pieces_mask(chess.PAWN, not us)
                        and not board.is_attacked_by(not us, pawn)):
                    yield Explanation(move, "flank_rook_backs_queen_behind_knight_on_half_open_file",
                                      ("Only a friendly knight separates the rook and queen from the loose base of a pawn chain.",),
                                      bindings=(("queen", queen), ("knight", chess.lsb(blockers)), ("pawn", pawn)))
        enemy = board.pieces_mask(chess.ROOK, not us) & file
        if chess.popcount(enemy) >= 2 and ahead & enemy:
            yield Explanation(move, "flank_rook_opposes_doubled_rooks",
                              ("The distant rook challenges doubled rooks on their file.",),
                              lines=((move,),))
