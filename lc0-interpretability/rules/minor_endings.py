"""Pawn targets and minor-piece mobility once the heavy pieces have gone."""

import chess

from .core import Explanation
from .geometry import play
from .queries import EDGE_FILES, moves_by, passed_pawns
from .registry import rule


def minor_ending(context):
    board = context.board
    return (board.knights or board.bishops) and not (board.rooks or board.queens)


@rule(when=minor_ending)
def create_or_remove_passers(context):
    board = context.board
    us = board.turn
    for move in context.query(moves_by(chess.PAWN, target=chess.PAWN, from_mask=EDGE_FILES)):
        if move.from_square not in passed_pawns(board, us) and move.to_square in passed_pawns(context.child(move), us):
            yield Explanation(move, "edge_pawn_capture_creates_passer_in_minor_ending",
                              ("The edge pawn captures inward and becomes a passed pawn.",),
                              lines=((move,),))
    for move in context.query(moves_by(chess.BISHOP, target=chess.PAWN)):
        if move.to_square in passed_pawns(board, not us) and not context.captures_on_landing(move):
            yield Explanation(move, "bishop_eliminates_passer_without_recapture",
                              ("The bishop removes a passed pawn without an immediate recapture.",),
                              lines=((move,),))


@rule(when=minor_ending)
def bishop_exchange_exposes_front_pawn(context):
    board = context.board
    us = board.turn
    if not board.pieces_mask(chess.KNIGHT, us):
        return
    for move in context.query(moves_by(chess.BISHOP, target=chess.KNIGHT)):
        replies = context.captures_on_landing(move)
        if len(replies) != 1 or board.piece_type_at(replies[0].from_square) != chess.PAWN:
            continue
        after = play(context.child(move), replies[0])
        front = move.to_square + (-8 if us else 8)
        if not 0 <= front < 64 or after.piece_at(front) != chess.Piece(chess.PAWN, not us):
            continue
        for take in after.generate_legal_captures(from_mask=after.knights, to_mask=chess.BB_SQUARES[front]):
            if not any(play(after, take).generate_legal_captures(to_mask=chess.BB_SQUARES[front])):
                yield Explanation(move, "bishop_trade_doubles_pawns_with_knight_capture",
                                  ("The only recapture doubles the pawns. A knight can then take the front pawn.",),
                                  lines=((move, replies[0], take),))


@rule(when=minor_ending)
def knight_hunts_pawns(context):
    board = context.board
    us = board.turn
    for move in context.query(moves_by(chess.KNIGHT, target=chess.PAWN)):
        if not context.captures_on_landing(move):
            yield Explanation(move, "knight_takes_loose_pawn_in_minor_ending",
                              ("The knight can win a pawn without an immediate recapture.",),
                              lines=((move,),))
    for move in context.query(moves_by(chess.KNIGHT, capture=False)):
        end = move.to_square
        if not board.attackers_mask(us, end) & board.pawns or context.captures_on_landing(move):
            continue
        for pawn in chess.scan_forward(chess.BB_KNIGHT_ATTACKS[end] & board.pieces_mask(chess.PAWN, not us)):
            if not board.is_attacked_by(not us, pawn):
                yield Explanation(move, "pawn_backed_knight_attacks_unguarded_endgame_pawn",
                                  ("The knight attacks an undefended pawn from a pawn-supported square.",),
                                  bindings=(("pawn", pawn),), lines=((move,),))


@rule(when=minor_ending)
def restrict_knight(context):
    board = context.board
    us = board.turn
    for move in context.query(moves_by(chess.BISHOP, capture=False)):
        knights = board.attackers_mask(not us, move.from_square) & board.knights
        if not knights or context.captures_on_landing(move):
            continue
        # Multiple attackers may share flights. Count each square once.
        flights = chess.BB_EMPTY
        for knight in chess.scan_forward(knights):
            flights |= chess.BB_KNIGHT_ATTACKS[knight]
        covered = context.child(move).attacks_mask(move.to_square) & flights
        if covered:
            yield Explanation(move, "bishop_escapes_knight_covering_its_flights",
                              ("The bishop escapes and covers squares in reach of the attacking knights.",),
                              bindings=tuple(("knight", knight) for knight in chess.scan_forward(knights)),
                              activation=float(chess.popcount(covered)))
    for move in context.query(moves_by(chess.PAWN, capture=False)):
        knights = board.attackers_mask(not us, move.from_square) & board.knights
        targets = knights & chess.BB_PAWN_ATTACKS[us][move.to_square]
        if targets and not context.captures_on_landing(move):
            yield Explanation(move, "endgame_pawn_escapes_and_chases_knight",
                              ("The pawn advances, reversing the attack on a knight.",),
                              bindings=(("knight", chess.lsb(targets)),), lines=((move,),))


@rule(when=minor_ending)
def supported_pawn_check(context):
    board = context.board
    for move in context.query(moves_by(chess.PAWN, check=True, capture=False)):
        if abs(move.from_square - move.to_square) == 16 and board.attackers_mask(board.turn, move.to_square) & board.pawns:
            yield Explanation(move, "supported_double_pawn_check_in_minor_ending",
                              ("The pawn gives check with a two-square advance protected by another pawn.",),
                              lines=((move,),))


@rule(when=minor_ending)
def remove_pawn_blocker(context):
    board = context.board
    us = board.turn
    before = set(passed_pawns(board, us))
    for move in context.query(moves_by(chess.BISHOP, target=chess.PAWN)):
        if context.captures_on_landing(move):
            continue
        child = context.child(move)
        for pawn in set(passed_pawns(child, us)) - before:
            if chess.square_file(pawn) == chess.square_file(move.to_square):
                yield Explanation(move, "bishop_removes_blocker_to_create_passed_pawn",
                                  ("A bishop wins the opposing pawn in front of our pawn and makes it passed.",),
                                  bindings=(("passer", pawn),), lines=((move,),))


@rule(when=minor_ending)
def knight_pawn_targets(context):
    board = context.board
    us = board.turn
    pawns = board.pieces_mask(chess.PAWN, not us)
    for move in context.query(moves_by(chess.KNIGHT)):
        if context.captures_on_landing(move):
            continue
        child = context.child(move)
        end = move.to_square
        if pawns & chess.BB_SQUARES[end]:
            for pawn in chess.scan_forward(chess.BB_PAWN_ATTACKS[not us][end] & pawns):
                if not child.is_attacked_by(not us, pawn):
                    yield Explanation(move, "knight_takes_base_of_pawn_chain",
                                      ("The knight takes a pawn safely, leaving the pawn it supported unguarded.",),
                                      bindings=(("unsupported", pawn),), lines=((move,),))
        if board.is_capture(move):
            continue
        loose = tuple(pawn for pawn in chess.scan_forward(chess.BB_KNIGHT_ATTACKS[end] & pawns)
                      if not child.is_attacked_by(not us, pawn))
        if len(loose) > 1:
            yield Explanation(move, "safe_knight_forks_unguarded_pawns",
                              ("The knight attacks multiple loose pawns without allowing a direct capture.",),
                              bindings=tuple(("pawn", pawn) for pawn in loose), lines=((move,),))
        if loose and board.attackers_mask(not us, move.from_square) & board.kings:
            yield Explanation(move, "knight_escapes_king_with_loose_pawn_target",
                              ("The knight evades the king and attacks a loose pawn.",),
                              bindings=tuple(("pawn", pawn) for pawn in loose), lines=((move,),))
