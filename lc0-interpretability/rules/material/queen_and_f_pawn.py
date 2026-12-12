"""Defending the f-pawn under pressure from a bishop and a rook."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import CENTER, moves_by
from ..registry import rule


@rule(moves=moves_by(chess.QUEEN, target=chess.BISHOP))
def queen_takes_bishop_attacking_f_pawn(context, moves):
    board = context.board
    us = board.turn
    pawn = chess.F2 if us else chess.F7
    if board.piece_at(pawn) != chess.Piece(chess.PAWN, us):
        return
    attackers = board.attackers_mask(not us, pawn)
    if not attackers & board.rooks & chess.BB_FILE_F:
        return
    for move in moves:
        end = move.to_square
        if not (attackers & chess.BB_SQUARES[end] and not context.captures_on_landing(move)):
            continue
        targets = context.child(move).attacks_mask(end)
        if targets & chess.BB_SQUARES[pawn] and targets & board.pieces_mask(chess.KNIGHT, not us):
            yield Explanation(move, "queen_takes_bishop_guarding_f_pawn_and_attacking_knight",
                              ("The queen removes the bishop joining a rook against the f-pawn."
                               " From there it defends the pawn and attacks a knight.",),
                              bindings=(("pawn", pawn), ("knight", chess.lsb(targets & board.pieces_mask(chess.KNIGHT, not us)))), lines=((move,),))


@rule(moves=moves_by(chess.QUEEN, capture=False, to_mask=chess.BB_RANK_2 | chess.BB_RANK_7))
def queen_behind_center_pawn_attacks_bishop(context, moves):
    board = context.board
    us = board.turn
    second = chess.BB_RANK_2 if us else chess.BB_RANK_7
    pawns = board.pieces_mask(chess.PAWN, us) & CENTER
    bishops = board.pieces_mask(chess.BISHOP, not us)
    if not (pawns and bishops):
        return
    for move in moves:
        start, end = move.from_square, move.to_square
        if not chess.BB_SQUARES[end] & second or context.captures_on_landing(move):
            continue
        targets = context.child(move).attacks_mask(end)
        if not (targets & pawns and targets & bishops):
            continue
        if (targets & bishops & chess.BB_FILE_C and targets & board.pieces_mask(chess.PAWN, us) & chess.BB_FILE_F
                and board.attackers_mask(not us, chess.F2 if us else chess.F7) & bishops):
            yield Explanation(move, "queen_guards_f_pawn_and_center_while_targeting_attacking_bishop",
                              ("The queen guards the f-pawn and a central pawn while attacking the bishop"
                               " trained on the f-pawn.",), lines=((move,),))
        if not targets & bishops & chess.BB_FILE_F & second:
            continue
        if board.attackers_mask(not us, start) & board.rooks:
            yield Explanation(move, "queen_evades_rook_covering_center_and_hitting_advanced_bishop",
                              ("The queen leaves the rook attack, covers a central pawn and attacks the bishop"
                               " on the second rank.",), lines=((move,),))
        if (targets & board.pieces_mask(chess.ROOK, us) & chess.BB_FILE_F & chess.BB_BACKRANKS
                and board.attacks_mask(start) & bishops & chess.BB_FILE_F & second):
            yield Explanation(move, "queen_keeps_pressure_on_advanced_bishop_and_covers_rook",
                              ("The queen stays on the bishop's rank, keeping it under attack"
                               " and protecting both the rook and a central pawn.",), lines=((move,),))


@rule(moves=moves_by(chess.BISHOP, from_mask=chess.BB_FILE_F, capture=False))
def bishop_leaves_rook_file_for_pawn_support(context, moves):
    board = context.board
    us = board.turn
    enemy = chess.BB_RANK_7 if us else chess.BB_RANK_2
    for move in moves:
        start, end = move.from_square, move.to_square
        if not (chess.BB_SQUARES[start] & enemy and board.attackers_mask(not us, start) & board.rooks & chess.BB_FILE_F
                and board.attackers_mask(us, start) & board.rooks & chess.BB_FILE_F):
            continue
        if not board.attackers_mask(us, end) & board.pawns:
            continue
        child = context.child(move)
        lines = []
        for take in context.captures_on_landing(move):
            if child.piece_type_at(take.from_square) != chess.QUEEN:
                break
            after = play(child, take)
            back = next(after.generate_legal_captures(from_mask=after.pawns, to_mask=chess.BB_SQUARES[end]), None)
            if not back:
                break
            lines.append((move, take, back))
        else:
            yield Explanation(move, "advanced_bishop_leaves_opposed_rooks_for_pawn_cover",
                              ("The bishop retreats under pawn cover, opening the line between the rooks.",),
                              lines=tuple(lines) or ((move,),))


@rule(moves=moves_by(chess.QUEEN, target=chess.PAWN, to_mask=chess.BB_RANK_2 | chess.BB_RANK_7))
def queen_raids_second_rank(context, moves):
    board = context.board
    us = board.turn
    enemy = chess.BB_RANK_7 if us else chess.BB_RANK_2
    king = board.king(not us)
    pawns = board.pieces_mask(chess.PAWN, not us) & enemy
    for move in moves:
        end = move.to_square
        if not chess.BB_SQUARES[end] & enemy or context.captures_on_landing(move):
            continue
        targets = context.child(move).attacks_mask(end) & pawns
        if targets.bit_count() >= 2 and targets & chess.BB_KING_ATTACKS[king]:
            yield Explanation(move, "queen_wins_pawn_attacking_two_more_on_second_rank",
                              ("The queen takes a pawn on the second rank and attacks two more,"
                               " including one beside the king.",), lines=((move,),))


@rule(moves=moves_by(chess.QUEEN, capture=False))
def queen_retreat_with_rook_cover(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        start, end = move.from_square, move.to_square
        if not (board.attackers_mask(not us, start) & board.queens
                and chess.square_distance(end, board.king(us)) == 1 and not context.captures_on_landing(move)):
            continue
        targets = context.child(move).attacks_mask(end)
        rooks = targets & board.pieces_mask(chess.ROOK, us)
        if (rooks and targets & board.pieces_mask(chess.BISHOP, us)
                and targets & board.attacks_mask(start) & board.pieces_mask(chess.PAWN, not us)
                & chess.BB_KING_ATTACKS[board.king(not us)]):
            yield Explanation(move, "queen_avoids_trade_near_king_covering_rook_and_bishop",
                              ("The queen retreats beside the king to cover a rook and bishop,"
                               " keeping the opposing king's shelter under attack.",), lines=((move,),))
