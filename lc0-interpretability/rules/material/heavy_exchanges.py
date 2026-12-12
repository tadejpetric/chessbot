"""Rook exchanges, double protection and queen support."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import FLANK_FILES, moves_by
from ..registry import rule


@rule(moves=moves_by(chess.ROOK, target=chess.ROOK))
def rook_exchanges_with_queens(context, moves):
    board = context.board
    us = board.turn
    if not board.queens:
        return
    for move in moves:
        start, end = move.from_square, move.to_square
        child = context.child(move)
        recaptures = context.captures_on_landing(move)
        if (chess.BB_SQUARES[end] & chess.BB_BACKRANKS
                and {child.piece_type_at(reply.from_square) for reply in recaptures} == {chess.ROOK, chess.QUEEN}):
            yield Explanation(move, "rook_exchanges_against_connected_heavy_pieces",
                              ("The rook exchanges on the back rank where only queen and rook can recapture.",),
                              lines=tuple((move, reply) for reply in recaptures))
        for reply in recaptures:
            if (child.piece_type_at(reply.from_square) == chess.ROOK
                    and chess.square_file(start) == chess.square_file(end) == chess.square_file(reply.from_square)):
                if board.attackers_mask(not us, end) & board.pawns:
                    yield Explanation(move, "rook_trades_on_opposing_doubled_rook_file",
                                      ("The rook captures the front of a doubled pair on a pawn-protected square.",),
                                      lines=((move, reply),))
        if (not recaptures
                and any(board.generate_legal_captures(from_mask=board.pawns, to_mask=chess.BB_SQUARES[end]))):
            yield Explanation(move, "rook_takes_rook_instead_of_pawn_recapture",
                              ("The rook takes an opposing rook while retaining pawn support.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.ROOK, capture=False))
def rook_offers_trade_under_double_cover(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        if (chess.square_rank(move.from_square) != chess.square_rank(end)
                or not board.attackers_mask(us, end) & board.bishops):
            continue
        child = context.child(move)
        for reply in context.captures_on_landing(move):
            if child.piece_type_at(reply.from_square) != chess.ROOK:
                continue
            after = play(child, reply)
            replies = tuple(after.generate_legal_captures(to_mask=chess.BB_SQUARES[end]))
            pieces = {after.piece_type_at(back.from_square) for back in replies}
            if chess.BISHOP in pieces and chess.QUEEN in pieces:
                yield Explanation(move, "rook_offers_trade_with_bishop_and_queen_recaptures",
                                  ("A rook exchange offers a choice of bishop and queen recaptures.",),
                                  lines=tuple((move, reply, back) for back in replies))


@rule(moves=moves_by(chess.ROOK, from_mask=chess.BB_BACKRANKS, capture=False))
def rook_lift_under_queen_cover(context, moves):
    board = context.board
    us = board.turn
    if not chess.BB_SQUARES[board.king(us)] & FLANK_FILES:
        return
    third = chess.BB_RANK_3 if us else chess.BB_RANK_6
    for move in moves:
        end = move.to_square
        if (chess.BB_SQUARES[end] & third and board.attackers_mask(us, end) & board.queens
                and not context.captures_on_landing(move)):
            if (context.child(move).attacks_mask(end) & third & board.pieces_mask(chess.PAWN, us)
                    & chess.BB_FILES[chess.square_file(board.king(us))]):
                yield Explanation(move, "queen_backed_rook_lift_defends_pawn",
                                  ("The rook reaches a queen-supported third-rank square to defend a pawn on the king's file.",),
                                  lines=((move,),))


@rule(moves=moves_by(chess.QUEEN, capture=False))
def queen_follows_bishop(context, moves):
    board = context.board
    us = board.turn
    seventh = chess.BB_RANK_7 if us else chess.BB_RANK_2
    for move in moves:
        start, end = move.from_square, move.to_square
        if chess.square_distance(start, end) != 1 or context.captures_on_landing(move):
            continue
        targets = board.attacks_mask(start) & board.pieces_mask(chess.BISHOP, us) & seventh
        for bishop in chess.scan_forward(targets):
            if chess.between(start, bishop) & chess.BB_SQUARES[end]:
                yield Explanation(move, "queen_steps_up_behind_advanced_bishop",
                                  ("The queen steps closer along the supporting diagonal to a bishop on the seventh.",),
                                  bindings=(("bishop", bishop),))


@rule(moves=moves_by(chess.KING, from_mask=chess.BB_BACKRANKS, capture=False))
def king_between_split_pawns(context, moves):
    board = context.board
    us = board.turn
    if not board.queens or board.is_check():
        return
    for move in moves:
        end = move.to_square
        if (chess.BB_SQUARES[end] & chess.BB_BACKRANKS
                or board.pieces_mask(chess.PAWN, us) & chess.BB_FILES[chess.square_file(end)]):
            continue
        shelter = chess.BB_KING_ATTACKS[end] & board.pieces_mask(chess.PAWN, us)
        if chess.popcount(shelter) == 2 and shelter & (chess.BB_FILE_A | chess.BB_FILE_H):
            child = context.child(move)
            if any(child.gives_check(reply) and not child.attackers_mask(us, reply.to_square) & ~child.kings
                   for reply in child.generate_legal_captures(to_mask=shelter)):
                continue
            yield Explanation(move, "king_steps_between_split_shelter_pawns",
                              ("The king steps up into the gap between its remaining shelter pawns.",),
                              lines=((move,),))
