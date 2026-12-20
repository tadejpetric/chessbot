"""Attacking and supporting both ends of an advanced central pawn chain."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import EDGE_FILES, moves_by
from ..registry import rule
from .advanced_e_pawn import advanced_e_pawn


def chain(board, color):
    head = advanced_e_pawn(board, color)
    if not head:
        return 0
    base = board.attackers_mask(color, chess.lsb(head)) & board.pawns & chess.BB_FILE_D
    return base | head if base else 0


def our_chain(context):
    return chain(context.board, context.board.turn)


def their_chain(context):
    return chain(context.board, not context.board.turn)


@rule(when=their_chain)
def attack_the_base(context):
    board = context.board
    us = board.turn
    pawns = context.query(their_chain)
    base = chess.lsb(pawns & chess.BB_FILE_D)
    attackers = board.attackers_mask(us, base)
    challenger = attackers & board.pawns & chess.BB_FILE_C
    if not challenger:
        return
    enemy = board.pieces_mask(chess.PAWN, not us)
    if board.attackers_mask(not us, base) & enemy & chess.BB_FILE_C:
        for move in context.query(moves_by(chess.QUEEN, from_mask=chess.BB_BACKRANKS, capture=False)):
            ray = context.child(move).attacks_mask(move.to_square)
            if ray & challenger and ray & enemy & chess.BB_FILE_B and not context.captures_on_landing(move):
                yield Explanation(move, "queen_backs_c_pawn_break_attacking_b_pawn",
                                  ("The queen attacks the b-pawn and supports the c-pawn against the chain base.",),
                                  bindings=(("base", base), ("challenger", chess.lsb(challenger))), lines=((move,),))
        if board.attackers_mask(us, chess.lsb(challenger)) & board.queens:
            for move in context.query(moves_by(chess.KNIGHT, from_mask=chess.BB_BACKRANKS, capture=False)):
                if (chess.BB_KNIGHT_ATTACKS[move.to_square] & pawns == pawns
                        and not context.captures_on_landing(move)):
                    yield Explanation(move, "knight_develops_against_both_chain_pawns_beside_c_pawn",
                                      ("The knight attacks both chain pawns. The queen supports the c-pawn break"
                                       " against the base defended by the opposing c-pawn.",), lines=((move,),))
    for move in context.query(moves_by(chess.PAWN, from_mask=challenger, target=chess.PAWN)):
        if move.to_square != base or not board.attackers_mask(not us, move.from_square) & enemy & chess.BB_FILE_B:
            continue
        cover = context.child(move).attackers_mask(us, base)
        if cover & board.queens and cover & board.knights:
            yield Explanation(move, "chased_c_pawn_takes_chain_base_opening_queen_diagonal",
                              ("The b-pawn attacks the c-pawn. Taking the chain base opens queen support"
                               " and keeps knight cover on the capture square.",), lines=((move,),))


def entry_against_base(color):
    """The knight can attack d4 from f5, or d5 from f4."""
    return chess.F4 if color else chess.F5


@rule(when=their_chain)
def knight_route_to_base(context):
    board = context.board
    us = board.turn
    pawns = context.query(their_chain)
    base = chess.lsb(pawns & chess.BB_FILE_D)
    entry = entry_against_base(us)
    if not (board.attackers_mask(us, base) & board.knights
            and board.attackers_mask(us, entry) & board.pawns):
        return
    challenger = board.attackers_mask(us, base) & board.pawns & chess.BB_FILE_C
    queen_backing = challenger and board.attackers_mask(us, chess.lsb(challenger)) & board.queens
    for move in context.query(moves_by(chess.KNIGHT, capture=False)):
        start, end = move.from_square, move.to_square
        loss, line = exchange_on(context.child(move), end)
        if loss:
            continue
        if (chess.BB_SQUARES[start] & chess.BB_BACKRANKS and chess.BB_SQUARES[end] & EDGE_FILES
                and chess.BB_KNIGHT_ATTACKS[end] & chess.BB_SQUARES[entry]
                and queen_backing and board.attackers_mask(us, end) & board.pawns):
            yield Explanation(move, "edge_knight_route_to_double_pressure_on_chain_base",
                              ("The knight develops under pawn cover via the edge toward another attack on the chain base."
                               " The other knight and c-pawn already attack it.",),
                              bindings=(("entry", entry), ("base", base)), lines=((move, *line),))
        if (end == entry and chess.BB_SQUARES[start] & EDGE_FILES
                and not chess.BB_KNIGHT_ATTACKS[start] & chess.BB_SQUARES[base]):
            yield Explanation(move, "edge_knight_joins_attack_on_chain_base",
                              ("The knight comes in from the edge to join the other knight against the chain base.",),
                              bindings=(("base", base),), lines=((move,),))


@rule(when=our_chain)
def develop_around_chain(context):
    board = context.board
    us = board.turn
    pawns = context.query(our_chain)
    base = chess.lsb(pawns & chess.BB_FILE_D)
    attackers = board.attackers_mask(not us, base)
    if not attackers:
        return
    for move in context.query(moves_by(chess.KNIGHT, from_mask=chess.BB_BACKRANKS, capture=False)):
        if (chess.BB_KNIGHT_ATTACKS[move.to_square] & pawns == pawns and attackers & board.pawns
                and not context.captures_on_landing(move)):
            yield Explanation(move, "knight_develops_guarding_both_advanced_chain_pawns",
                              ("The knight defends both ends of the chain against the pawn break.",),
                              lines=((move,),))

    entry = entry_against_base(not us)
    route = board.attackers_mask(not us, entry) & board.knights & EDGE_FILES
    for move in context.query(moves_by(chess.BISHOP, from_mask=chess.BB_BACKRANKS, capture=False)):
        end = move.to_square
        child = context.child(move)
        if context.captures_on_landing(move):
            continue
        if route and child.attacks_mask(end) & chess.BB_SQUARES[entry] and attackers & board.knights:
            yield Explanation(move, "bishop_develops_contesting_edge_knight_entry",
                              ("The bishop covers the edge knight's route to a second attack on the chain base.",),
                              bindings=(("entry", entry), ("knight", chess.lsb(route))), lines=((move,),))
        if (chess.popcount(attackers & board.knights) >= 2 and child.attacks_mask(end) & chess.BB_SQUARES[base]
                and chess.BB_SQUARES[end] & chess.BB_FILE_B):
            yield Explanation(move, "bishop_defends_chain_base_from_vacated_b_pawn_square",
                              ("The bishop uses the open diagonal to guard the chain base from two knights"
                               " without offering either knight an exchange.",),
                              bindings=(("base", base),), lines=((move,),))


@rule(when=our_chain)
def prepare_queenside_expansion(context):
    board = context.board
    us = board.turn
    base = chess.lsb(context.query(our_chain) & chess.BB_FILE_D)
    attackers = board.attackers_mask(not us, base)
    challenger = attackers & board.pawns & chess.BB_FILE_C
    if not challenger or not attackers & board.knights & chess.BB_FILE_C:
        return
    queens = board.attackers_mask(not us, chess.lsb(challenger)) & board.queens & chess.BB_FILE_B
    if not queens:
        return
    launch = chess.square(1, chess.square_rank(base))
    for move in context.query(moves_by(chess.PAWN, from_mask=chess.BB_FILE_A, capture=False)):
        if (chess.BB_PAWN_ATTACKS[us][move.to_square] & chess.BB_SQUARES[launch]
                and chess.BB_PAWN_ATTACKS[us][launch] & challenger
                and context.query(moves_by(chess.PAWN, from_mask=chess.BB_FILE_B,
                                               to_mask=chess.BB_SQUARES[launch], capture=False))):
            yield Explanation(move, "a_pawn_prepares_b_pawn_against_queen_backed_break",
                              ("The a-pawn supports a b-pawn advance against the queen-backed c-pawn."
                               " The c-pawn and knight both attack the chain base.",),
                              bindings=(("launch", launch), ("queen", chess.lsb(queens))), lines=((move,),))


@rule(when=their_chain)
def challenge_chain_head_with_knight_pressure(context):
    board = context.board
    us = board.turn
    chain_pawns = context.query(their_chain)
    base = chess.lsb(chain_pawns & chess.BB_FILE_D)
    head = chess.lsb(chain_pawns & chess.BB_FILE_E)
    knights = board.attackers_mask(us, base) & board.knights
    if chess.popcount(knights) < 2:
        return
    for knight in chess.scan_forward(knights):
        bishops = board.attacks_mask(knight) & board.pieces_mask(chess.BISHOP, not us)
        if not bishops or board.is_attacked_by(not us, knight):
            continue
        for move in context.query(moves_by(chess.PAWN, from_mask=chess.BB_FILE_F, capture=False)):
            take = chess.Move(head, move.to_square)
            child = context.child(move)
            if not child.is_legal(take) or not child.is_capture(take):
                continue
            after = play(child, take)
            for back in after.generate_legal_captures(from_mask=after.pawns & chess.BB_FILE_G,
                                                     to_mask=chess.BB_SQUARES[move.to_square]):
                if not exchange_on(play(after, back), back.to_square)[0]:
                    yield Explanation(move, "f_pawn_break_while_two_knights_pressure_chain_base",
                                      ("Two knights attack the base. One also threatens a bishop and is free"
                                       " from attack. The f-pawn can challenge the head with a g-pawn recapture.",),
                                      bindings=(("knight", knight), ("bishop", chess.lsb(bishops))),
                                      lines=((move, take, back),))
