"""Attacking and reinforcing a knight in front of the f-pawn."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import CENTER, moves_by
from ..registry import rule


def attacking_rooks(board, color):
    if board.pieces_mask(chess.PAWN, color) & chess.BB_FILE_F:
        return 0
    return board.pieces_mask(chess.ROOK, color) & chess.BB_FILE_F


def knight_under_pressure(board, color):
    rooks = attacking_rooks(board, not color)
    knights = board.pieces_mask(chess.KNIGHT, color) & chess.BB_FILE_F
    for knight in chess.scan_forward(knights):
        if board.attackers_mask(not color, knight) & rooks:
            return knight


@rule(moves=moves_by(chess.ROOK, to_mask=chess.BB_FILE_F, capture=False))
def double_rooks_against_knight(context, moves):
    board = context.board
    us = board.turn
    knight = knight_under_pressure(board, not us)
    if knight is None or len(board.pieces(chess.ROOK, us)) < 2:
        return
    home = chess.BB_RANK_1 if us else chess.BB_RANK_8
    for move in moves:
        start, end = move.from_square, move.to_square
        if not chess.BB_SQUARES[start] & home or context.captures_on_landing(move):
            continue
        child = context.child(move)
        targets = child.attacks_mask(end)
        if chess.BB_SQUARES[start] & chess.BB_FILE_F:
            rank = chess.BB_RANKS[chess.square_rank(end)]
            guards = targets & board.occupied_co[us] & rank
            if (guards & board.queens and guards & board.bishops
                    and targets & chess.BB_SQUARES[knight] and child.attackers_mask(us, start) & board.rooks):
                yield Explanation(move, "rook_lift_guards_queen_and_bishop_while_pressing_knight",
                                  ("The rook rises between the queen and bishop and still attacks the knight."
                                   " The other rook can now come in behind it.",),
                                  bindings=(("knight", knight),), lines=((move,),))
        elif chess.BB_SQUARES[end] & home and targets & attacking_rooks(board, us):
            yield Explanation(move, "rook_doubles_on_half_open_f_file_against_knight",
                              ("The second rook joins the f-file behind the rook attacking the knight.",),
                              bindings=(("knight", knight),), lines=((move,),))


@rule(moves=moves_by(chess.QUEEN, to_mask=chess.BB_FILE_H, capture=False))
def queen_joins_rooks(context, moves):
    board = context.board
    us = board.turn
    if attacking_rooks(board, us).bit_count() < 2:
        return
    knight = knight_under_pressure(board, not us)
    if knight is None:
        return
    shelter = chess.BB_KING_ATTACKS[board.king(not us)] & board.pieces_mask(chess.PAWN, not us)
    for move in moves:
        targets = context.child(move).attacks_mask(move.to_square)
        if targets & chess.BB_SQUARES[knight] and targets & shelter & chess.BB_FILE_H and not context.captures_on_landing(move):
            yield Explanation(move, "queen_attacks_h_pawn_and_knight_under_doubled_rook_pressure",
                              ("From the h-file the queen attacks a shelter pawn and the knight facing the rooks.",),
                              bindings=(("knight", knight),), lines=((move,),))


@rule(moves=moves_by(chess.KNIGHT, capture=False))
def knight_returns_to_kingside(context, moves):
    board = context.board
    us = board.turn
    if attacking_rooks(board, us).bit_count() < 2:
        return
    for move in moves:
        start, end = move.from_square, move.to_square
        targets = chess.BB_KNIGHT_ATTACKS[end]
        if context.captures_on_landing(move):
            continue
        if chess.BB_SQUARES[start] & chess.BB_FILE_B:
            for pawn in chess.scan_forward(targets & CENTER & board.pieces_mask(chess.PAWN, us)):
                pressure = board.attackers_mask(not us, pawn)
                if pressure & board.queens and pressure & board.knights:
                    yield Explanation(move, "flank_knight_returns_to_help_center_pawn_against_queen_and_knight",
                                      ("The knight returns from the wing to guard a pawn attacked by queen and knight.",),
                                      bindings=(("pawn", pawn),), lines=((move,),))
        if (chess.BB_SQUARES[end] & chess.BB_FILE_F and targets & board.pieces_mask(chess.QUEEN, us) & chess.BB_FILE_H
                and targets & board.pieces_mask(chess.PAWN, not us) & CENTER
                and context.child(move).attackers_mask(us, end) & board.rooks & chess.BB_FILE_F):
            yield Explanation(move, "knight_guards_h_file_queen_from_in_front_of_doubled_rooks",
                              ("The knight comes under rook cover, guarding the queen and attacking the center.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.ROOK, to_mask=chess.BB_FILE_E, capture=False))
def remaining_rook_joins_defense(context, moves):
    board = context.board
    us = board.turn
    knight = knight_under_pressure(board, us)
    if knight is None or attacking_rooks(board, not us).bit_count() < 2:
        return
    for move in moves:
        start, end = move.from_square, move.to_square
        child = context.child(move)
        targets = child.attacks_mask(end)
        if not targets & board.pieces_mask(chess.PAWN, us) & CENTER or context.captures_on_landing(move):
            continue
        if (chess.BB_SQUARES[start] & chess.BB_FILE_A & chess.BB_BACKRANKS
                and board.pieces_mask(chess.ROOK, us) & chess.BB_FILE_F & chess.BB_BACKRANKS
                and board.pieces_mask(chess.PAWN, us) & chess.BB_FILE_F):
            yield Explanation(move, "a_rook_backs_center_leaving_other_rook_on_contested_f_file",
                              ("The a-rook backs a central pawn while the other rook stays behind the f-pawn"
                               " on the file where two rooks press the knight.",),
                              lines=((move,),))
        if (chess.BB_SQUARES[start] & chess.BB_FILE_E and targets & chess.BB_SQUARES[knight]
                and child.attackers_mask(us, end) & board.queens):
            yield Explanation(move, "rook_defends_knight_from_queen_supported_post_behind_pawn",
                              ("Under queen cover the rook protects the knight against doubled rooks"
                               " while keeping the center pawn defended.",),
                              bindings=(("knight", knight),), lines=((move,),))


@rule(moves=moves_by(chess.KNIGHT, from_mask=chess.BB_FILE_F, to_mask=chess.BB_BACKRANKS, capture=False))
def retreat_from_doubled_rooks(context, moves):
    board = context.board
    us = board.turn
    if attacking_rooks(board, not us).bit_count() < 2:
        return
    for move in moves:
        start, end = move.from_square, move.to_square
        if not (board.attackers_mask(not us, start) & board.rooks & chess.BB_FILE_F
                and board.attackers_mask(us, start) & board.rooks
                and not context.captures_on_landing(move)):
            continue
        targets = chess.BB_KNIGHT_ATTACKS[end]
        pawns = board.pieces_mask(chess.PAWN, us) & chess.BB_KING_ATTACKS[board.king(us)]
        if targets & pawns & chess.BB_FILE_G and targets & chess.BB_SQUARES[start]:
            yield Explanation(move, "knight_leaves_doubled_rook_file_guarding_g_pawn_and_vacated_square",
                              ("The knight steps off the file of the doubled rooks, guarding the g-pawn"
                               " and the square where a friendly rook could replace it.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.ROOK, capture=False, to_mask=chess.BB_FILE_F))
def meet_doubled_rooks(context, moves):
    board = context.board
    us = board.turn
    opposing = attacking_rooks(board, not us)
    if opposing.bit_count() < 2:
        return
    for move in moves:
        end = move.to_square
        if (board.attackers_mask(us, end) & board.knights).bit_count() < 2:
            continue
        for take in context.captures_on_landing(move):
            if not chess.BB_SQUARES[take.from_square] & opposing:
                continue
            after = play(context.child(move), take)
            lines = tuple((move, take, back) for back in after.generate_legal_captures(
                from_mask=after.knights, to_mask=chess.BB_SQUARES[end]))
            if len(lines) >= 2:
                yield Explanation(move, "rook_challenges_doubled_rooks_with_two_knight_recaptures",
                                  ("The rook contests the f-file. Either knight can take back if the rooks trade.",),
                                  lines=lines)


@rule(moves=moves_by(chess.ROOK, target=chess.ROOK))
def front_rook_attacks_queen_in_trade(context, moves):
    board = context.board
    us = board.turn
    if attacking_rooks(board, us).bit_count() < 2:
        return
    for move in moves:
        end = move.to_square
        child = context.child(move)
        if not (child.attackers_mask(us, end) & board.rooks & chess.BB_FILE_F
                and child.attacks_mask(end) & board.pieces_mask(chess.QUEEN, not us)):
            continue
        backs = context.captures_on_landing(move)
        if sum(child.piece_type_at(back.from_square) == chess.KNIGHT for back in backs) >= 2:
            yield Explanation(move, "front_rook_trades_with_tempo_on_queen_between_knights",
                              ("The front rook captures and attacks the queen from a square guarded by both knights.",),
                              lines=tuple((move, back) for back in backs))


@rule(moves=moves_by(chess.KNIGHT, from_mask=chess.BB_FILE_D, to_mask=chess.BB_FILE_F, capture=False))
def knight_interposes_in_front_of_pawn(context, moves):
    board = context.board
    us = board.turn
    opposing = attacking_rooks(board, not us)
    if not opposing:
        return
    for move in moves:
        end = move.to_square
        if not (board.attackers_mask(us, end) & board.knights & chess.BB_FILE_H
                and board.attackers_mask(not us, end) & opposing
                and chess.BB_KNIGHT_ATTACKS[end] & board.pieces_mask(chess.PAWN, not us) & CENTER):
            continue
        for pawn in chess.scan_forward(board.pieces_mask(chess.PAWN, us) & chess.BB_FILE_F):
            attackers = board.attackers_mask(not us, pawn)
            if attackers & opposing and attackers & board.bishops and not context.child(move).attackers_mask(not us, pawn) & opposing:
                yield Explanation(move, "knight_blocks_rook_attack_on_f_pawn_with_edge_knight_support",
                                  ("A knight blocks the rook's attack on a pawn also targeted by a bishop."
                                   " The h-file knight protects it and it attacks the center.",),
                                  lines=((move,),))


@rule(moves=moves_by(chess.ROOK, target=chess.PAWN, from_mask=chess.BB_FILE_F, to_mask=chess.BB_FILE_F))
def rook_capture_threatens_queen_mate(context, moves):
    board = context.board
    us = board.turn
    if not board.pieces_mask(chess.QUEEN, us):
        return
    for move in moves:
        end = move.to_square
        if not board.attackers_mask(us, end) & board.bishops or move in context.checking_moves:
            continue
        child = context.child(move)
        passed = play(child, chess.Move.null())
        for check in passed.generate_legal_captures(from_mask=passed.queens, to_mask=child.attacks_mask(end)):
            if not play(passed, check).is_checkmate():
                continue
            for back in context.captures_on_landing(move):
                if child.piece_type_at(back.from_square) != chess.ROOK:
                    continue
                after = play(child, back)
                for take in after.generate_legal_captures(from_mask=after.bishops, to_mask=chess.BB_SQUARES[end]):
                    yield Explanation(move, "rook_takes_f_pawn_threatening_queen_mate_with_bishop_recapture",
                                      ("The invading rook would support a queen capture with mate after a pass."
                                       " If the enemy rook takes, the bishop takes back.",),
                                      bindings=(("mate", check.to_square),), lines=((move, back, take),))
