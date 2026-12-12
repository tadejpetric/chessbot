"""Development while opposing pawns contest a central square."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import CENTER, moves_by
from ..registry import rule


@rule(moves=moves_by(chess.PAWN, target=chess.PAWN, to_mask=CENTER))
def flank_pawn_trades_opposed_center(context, moves):
    board = context.board
    us = board.turn
    home = chess.BB_RANK_1 if us else chess.BB_RANK_8
    for move in moves:
        if not chess.BB_SQUARES[move.from_square] & chess.BB_FILE_C:
            continue
        opposed = move.to_square - (8 if us else -8)
        if (board.pieces_mask(chess.PAWN, us) & chess.BB_SQUARES[opposed]
                and chess.popcount(board.pieces_mask(chess.KNIGHT, us) & home) == 2
                and board.attackers_mask(not us, move.to_square) & board.pawns & chess.BB_FILE_C):
            yield Explanation(move, "flank_pawn_exchanges_before_knight_development",
                              ("Before either knight develops, the c-pawn can exchange a blocker defended by the opposing c-pawn.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.PAWN, capture=False, to_mask=chess.BB_FILE_E))
def pawn_opens_bishop_recapture(context, moves):
    board = context.board
    us = board.turn
    home = chess.BB_RANK_1 if us else chess.BB_RANK_8
    for move in moves:
        if abs(move.to_square - move.from_square) != 8:
            continue
        defenders = board.attackers_mask(us, move.from_square) & board.bishops & home
        if not defenders:
            continue
        child = context.child(move)
        for reply in child.generate_legal_captures(from_mask=child.pawns & CENTER,
                                                  to_mask=child.pawns & chess.BB_FILE_C):
            if not board.attackers_mask(not us, reply.from_square) & board.pawns & chess.BB_FILE_C:
                continue
            after = play(child, reply)
            for back in after.generate_legal_captures(from_mask=defenders, to_mask=chess.BB_SQUARES[reply.to_square]):
                yield Explanation(move, "short_push_opens_bishop_recapture_on_flank",
                                  ("A short e-pawn advance lets the home bishop recover the c-pawn if taken.",),
                                  lines=((move, reply, back),))


@rule(moves=moves_by(chess.BISHOP, from_mask=chess.BB_BACKRANKS, capture=False))
def bishop_develops_behind_contested_center(context, moves):
    board = context.board
    us = board.turn
    own = board.pieces_mask(chess.PAWN, us) & CENTER
    third = chess.BB_RANK_3 if us else chess.BB_RANK_6
    enemy_home = chess.BB_RANK_8 if us else chess.BB_RANK_1
    for move in moves:
        end = move.to_square
        if not chess.BB_SQUARES[end] & third or context.captures_on_landing(move):
            continue
        pawn = end + (8 if us else -8)
        if (chess.BB_SQUARES[pawn] & own and board.attackers_mask(not us, pawn) & board.pawns
                and board.attackers_mask(us, pawn) & board.pawns
                and board.pieces_mask(chess.QUEEN, not us) & enemy_home):
            yield Explanation(move, "bishop_develops_behind_contested_center",
                              ("The bishop develops directly behind a defended center pawn under pawn attack.",),
                              bindings=(("pawn", pawn),))


@rule(moves=moves_by(chess.QUEEN, from_mask=chess.BB_BACKRANKS, capture=False))
def queen_supports_center_from_vacated_file(context, moves):
    board = context.board
    us = board.turn
    second = chess.BB_RANK_2 if us else chess.BB_RANK_7
    enemy_second = chess.BB_RANK_7 if us else chess.BB_RANK_2
    for move in moves:
        end = move.to_square
        if not chess.BB_SQUARES[end] & second & chess.BB_FILE_C:
            continue
        contested = board.pieces_mask(chess.PAWN, us) & chess.BB_FILE_C
        if not any(board.attackers_mask(not us, pawn) & board.pawns for pawn in chess.scan_forward(contested)):
            continue
        support = context.child(move).attacks_mask(end) & CENTER
        if support and board.pieces_mask(chess.KNIGHT, not us) & enemy_second & chess.BB_FILE_D:
            yield Explanation(move, "queen_backs_c_pawn_under_center_pressure",
                              ("The queen backs the attacked c-pawn and covers the center opposite a knight on the d-file.",),
                              bindings=(("center", chess.lsb(support)),))


@rule(moves=moves_by(chess.BISHOP, target=chess.PAWN))
def bishop_recovers_flank_pawn(context, moves):
    board = context.board
    us = board.turn
    fourth = chess.BB_RANK_4 if us else chess.BB_RANK_5
    for move in moves:
        if (chess.BB_SQUARES[move.to_square] & fourth & chess.BB_FILE_C
                and not context.captures_on_landing(move)
                and len(board.pieces(chess.PAWN, us)) < len(board.pieces(chess.PAWN, not us))):
            yield Explanation(move, "bishop_recovers_advanced_c_file_pawn",
                              ("A bishop restores material by taking an exposed pawn on the c-file.",),
                              lines=((move,),))
