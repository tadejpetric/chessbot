"""Pawn-only endings with doubled pawns and opposing pawn chains."""

import chess

from .core import Explanation
from .geometry import play
from .queries import CENTER, EDGE_FILES, moves_by
from .registry import rule


def pawn_ending(context):
    board = context.board
    return board.pawns and not board.occupied & ~(board.kings | board.pawns)


@rule(when=pawn_ending)
def doubled_pawn_breaks(context):
    board = context.board
    us = board.turn
    own = board.pieces_mask(chess.PAWN, us)
    for move in context.query(moves_by(chess.PAWN, capture=False)):
        start, end = move.from_square, move.to_square
        file = chess.BB_FILES[chess.square_file(start)]
        targets = chess.BB_PAWN_ATTACKS[us][end] & board.pieces_mask(chess.PAWN, not us)
        if (targets and chess.popcount(file & own) > 1
                and not board.attackers_mask(not us, end) & board.kings):
            yield Explanation(move, "doubled_pawn_breaks_against_neighbor",
                              ("One of the doubled pawns offers an exchange against a neighboring pawn.",),
                              bindings=(("target", chess.lsb(targets)),))
        if (board.attackers_mask(not us, start) & board.pawns
                and board.attackers_mask(us, end) & board.kings):
            yield Explanation(move, "attacked_pawn_advances_under_king_cover",
                              ("The pawn avoids an exchange by advancing under king protection.",),
                              lines=((move,),))
        if abs(end - start) != 16:
            continue
        child = context.child(move)
        for ep in child.generate_legal_ep():
            after = play(child, ep)
            for back in after.generate_legal_captures(from_mask=after.pawns & EDGE_FILES,
                                                     to_mask=chess.BB_SQUARES[ep.to_square]):
                yield Explanation(move, "double_push_offers_ep_with_edge_recapture",
                                  ("A double advance offers an en passant exchange bringing an edge pawn inward.",),
                                  lines=((move, ep, back),))


@rule(when=pawn_ending)
def fix_and_reinforce(context):
    board = context.board
    us = board.turn
    forward = 8 if us else -8
    for move in context.query(moves_by(chess.PAWN, capture=False)):
        start, end = move.from_square, move.to_square
        supported = chess.BB_PAWN_ATTACKS[us][end] & board.pieces_mask(chess.PAWN, us)
        for pawn in chess.scan_forward(supported):
            if (chess.BB_SQUARES[end] & CENTER
                    and board.pieces_mask(chess.PAWN, not us) & chess.BB_SQUARES[end + forward]):
                yield Explanation(move, "center_pawn_locks_and_reinforces_neighbor",
                                  ("Locking the center adds pawn support to an advanced neighbor.",),
                                  bindings=(("pawn", pawn),))
            if chess.BB_SQUARES[start] & EDGE_FILES and board.attackers_mask(not us, pawn) & board.pawns:
                yield Explanation(move, "edge_pawn_reinforces_contested_neighbor",
                                  ("An edge pawn reinforces a neighboring pawn facing a capture.",),
                                  bindings=(("pawn", pawn),))


@rule(when=pawn_ending)
def kings_and_doubled_pawns(context):
    board = context.board
    us = board.turn
    own = board.pieces_mask(chess.PAWN, us)
    enemy = board.pieces_mask(chess.PAWN, not us)
    forward = 8 if us else -8
    for move in context.query(moves_by(chess.KING, capture=False)):
        start, end = move.from_square, move.to_square
        file = chess.BB_FILES[chess.square_file(end)]
        adjacent = chess.BB_KING_ATTACKS[end]
        if (chess.BB_SQUARES[start] & chess.BB_BACKRANKS and not chess.BB_SQUARES[end] & chess.BB_BACKRANKS
                and adjacent & own & EDGE_FILES
                and any(chess.popcount(own & chess.BB_FILES[chess.square_file(pawn)]) > 1
                        for pawn in chess.scan_forward(adjacent & own))):
            yield Explanation(move, "king_connects_edge_and_doubled_pawns",
                              ("The king steps up to guard both an edge pawn and a doubled pawn.",),
                              lines=((move,),))
        if end - start == forward and chess.square_rank(end) == (2 if us else 5):
            for pawn in chess.scan_forward(adjacent & own):
                pawn_file = chess.BB_FILES[chess.square_file(pawn)]
                if chess.popcount(own & pawn_file) > 1 and chess.square_rank(pawn) == chess.square_rank(end):
                    yield Explanation(move, "king_advances_beside_doubled_pawns",
                                      ("The king advances beside the leading doubled pawn.",),
                                      bindings=(("pawn", pawn),))
        if end - start != forward:
            continue
        if chess.popcount(enemy & file) > 1:
            yield Explanation(move, "king_approaches_doubled_pawns_head_on",
                              ("The king advances directly down the file of the enemy doubled pawns.",),
                              lines=((move,),))
        for pawn in chess.scan_forward(own & file):
            if (pawn - end) * forward > 0 and chess.square_distance(end, pawn) <= 2:
                yield Explanation(move, "king_advances_behind_own_pawn",
                                  ("The king advances directly behind its own pawn.",),
                                  bindings=(("pawn", pawn),))
