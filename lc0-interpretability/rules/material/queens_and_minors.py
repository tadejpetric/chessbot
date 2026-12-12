"""Attacking the pawn chain and creating passers after the rooks come off."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import CENTER, EDGE_FILES, moves_by, passed_pawns
from ..registry import rule


def queens_without_rooks(context):
    board = context.board
    return (not board.rooks and board.pieces_mask(chess.QUEEN, chess.WHITE)
            and board.pieces_mask(chess.QUEEN, chess.BLACK))


@rule(when=queens_without_rooks)
def knight_regroups_against_chain(context):
    board = context.board
    us = board.turn
    chain = board.pieces_mask(chess.PAWN, not us) & CENTER
    if chess.popcount(chain) != 2 or not any(board.attackers_mask(not us, sq) & chain
                                              for sq in chess.scan_forward(chain)):
        return
    home = chess.BB_RANK_1 if us else chess.BB_RANK_8
    for move in context.query(moves_by(chess.KNIGHT, to_mask=home, capture=False, check=False)):
        if not chess.BB_KNIGHT_ATTACKS[move.from_square] & chain or context.captures_on_landing(move):
            continue
        child = context.child(move)
        passed = play(child, chess.Move.null())
        for jump in passed.generate_legal_moves(from_mask=chess.BB_SQUARES[move.to_square], to_mask=~child.occupied):
            if (chess.BB_KNIGHT_ATTACKS[jump.to_square] & chain == chain
                    and not exchange_on(play(passed, jump), jump.to_square)[0]):
                yield Explanation(move, "knight_regroups_to_attack_both_central_chain_pawns",
                                  ("The knight currently attacks one pawn of the central chain."
                                   " A retreat gives it a route to attack both after a pass.",),
                                  bindings=(("entry", jump.to_square),), lines=((move,),))


@rule(when=queens_without_rooks)
def bishop_trade_opens_edge_file(context):
    board = context.board
    us = board.turn
    for move in context.query(moves_by(chess.BISHOP, to_mask=EDGE_FILES, capture=False)):
        end = move.to_square
        if not board.attackers_mask(not us, move.from_square) & board.queens:
            continue
        for take in context.captures_on_landing(move):
            if board.piece_type_at(take.from_square) != chess.BISHOP:
                continue
            after = play(context.child(move), take)
            for back in after.generate_legal_captures(from_mask=after.queens, to_mask=chess.BB_SQUARES[end]):
                final = play(after, back)
                targets = final.attacks_mask(end) & chess.BB_FILES[chess.square_file(end)]
                pawns = targets & board.pieces_mask(chess.PAWN, not us)
                if pawns and not exchange_on(final, end)[0]:
                    yield Explanation(move, "bishop_escapes_queen_offering_trade_to_attack_edge_pawn",
                                      ("The attacked bishop offers a trade. A queen recapture would"
                                       " attack the opposing edge pawn along the file.",),
                                      bindings=(("pawn", chess.lsb(pawns)),), lines=((move, take, back),))


@rule(when=queens_without_rooks)
def queen_and_passed_pawn(context):
    board = context.board
    us = board.turn
    if not board.pawns & EDGE_FILES:
        return
    passers = set(passed_pawns(board, us))
    for move in context.query(moves_by(chess.QUEEN, target=chess.PAWN, to_mask=EDGE_FILES)):
        if context.captures_on_landing(move):
            continue
        file = chess.BB_FILES[chess.square_file(move.to_square)]
        for pawn in sorted(set(passed_pawns(context.child(move), us)) - passers):
            if chess.BB_SQUARES[pawn] & file:
                yield Explanation(move, "queen_takes_edge_pawn_creating_passed_pawn_on_same_file",
                                  ("The queen wins an edge pawn without recapture and creates"
                                   " a passed pawn on that file.",), bindings=(("passer", pawn),), lines=((move,),))
    for move in context.query(moves_by(chess.PAWN, from_mask=EDGE_FILES, capture=False)):
        start, end = move.from_square, move.to_square
        if start not in passers or abs(start - end) != 16 or context.captures_on_landing(move):
            continue
        file = chess.BB_FILES[chess.square_file(end)]
        queens = board.attackers_mask(us, end) & board.queens & file
        for queen in chess.scan_forward(queens):
            if (queen > end) != us:
                continue
            yield Explanation(move, "passed_edge_pawn_advances_two_squares_toward_covering_queen",
                              ("The passed edge pawn takes two steps toward its queen."
                               " The queen covers its new square from the same file.",),
                              bindings=(("queen", queen),), lines=((move,),))


def entry_after_retreat(child, queen, knight, entry):
    """Look for a queen fork on the file after the knight goes to the back rank."""
    home = chess.BB_RANK_1 if child.turn else chess.BB_RANK_8
    file = chess.BB_FILES[chess.square_file(entry)]
    for retreat in child.generate_legal_moves(from_mask=chess.BB_SQUARES[knight], to_mask=home):
        after = play(child, retreat)
        for attack in after.generate_legal_moves(from_mask=chess.BB_SQUARES[queen],
                                                 to_mask=(file & home) | chess.BB_SQUARES[entry]):
            end = attack.to_square
            final = play(after, attack)
            targets = final.attacks_mask(end) & final.occupied_co[child.turn]
            if ((final.is_check() and targets & chess.BB_SQUARES[retreat.to_square])
                    or (targets & final.bishops and targets & final.pawns)):
                if not exchange_on(final, end)[0]:
                    yield retreat, attack


@rule(when=queens_without_rooks)
def queen_seeks_entry_against_knight(context):
    board = context.board
    us = board.turn
    seventh = chess.BB_RANK_7 if us else chess.BB_RANK_2
    knights = board.pieces_mask(chess.KNIGHT, not us) & seventh
    pawns = board.pieces_mask(chess.PAWN, not us) & seventh
    if not knights or not pawns:
        return
    for move in context.query(moves_by(chess.QUEEN, capture=False, check=False)):
        end = move.to_square
        file = chess.BB_FILES[chess.square_file(end)]
        if file & board.pawns or context.captures_on_landing(move):
            continue
        child = context.child(move)
        targets = child.attacks_mask(end)
        if not targets & board.pieces_mask(chess.PAWN, us) & CENTER:
            continue
        for entry in chess.scan_forward(targets & seventh & file & ~child.occupied):
            adjacent = chess.BB_KING_ATTACKS[entry]
            if not (adjacent & knights and adjacent & pawns):
                continue
            lines = tuple((move, *line) for line in entry_after_retreat(child, end, chess.lsb(adjacent & knights), entry))
            if lines:
                yield Explanation(move, "queen_guards_center_aiming_between_knight_and_pawn_on_seventh",
                                  ("The queen guards a center pawn and aims up the open file between"
                                   " a knight and a pawn. A knight retreat can allow a queen fork.",),
                                  bindings=(("entry", entry),), lines=lines)
