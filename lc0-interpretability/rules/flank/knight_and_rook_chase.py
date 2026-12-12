"""Chases around a queen-backed knight incursion on the wing."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import CENTER, EDGE_FILES, moves_by
from ..registry import rule


@rule(moves=moves_by(chess.KNIGHT, from_mask=chess.BB_BACKRANKS, capture=False))
def knight_covers_queen_diagonal(context, moves):
    board = context.board
    us = board.turn
    enemy = board.pieces_mask(chess.PAWN, not us)
    for move in moves:
        end = move.to_square
        targets = chess.BB_KNIGHT_ATTACKS[end]
        if (targets & enemy & CENTER and targets & enemy & EDGE_FILES
                and board.attackers_mask(us, end) & board.pawns):
            for queen in board.pieces(chess.QUEEN, us):
                shared = targets & board.attacks_mask(queen) & enemy & EDGE_FILES
                if shared:
                    yield Explanation(move, "knight_attacks_center_joining_queen_against_edge_pawn",
                                      ("The knight attacks a central pawn and joins the queen against an edge pawn.",),
                                      bindings=(("pawn", chess.lsb(shared)),), lines=((move,),))


@rule(moves=moves_by(chess.PAWN, from_mask=EDGE_FILES, capture=False))
def pawn_attacks_chasing_knight(context, moves):
    board = context.board
    us = board.turn
    enemy = board.pieces_mask(chess.KNIGHT, not us)
    for move in moves:
        start, end = move.from_square, move.to_square
        knights = chess.BB_PAWN_ATTACKS[us][end] & enemy & board.attackers_mask(not us, start)
        for knight in chess.scan_forward(knights):
            if (board.attackers_mask(us, knight) & board.queens
                    and board.attackers_mask(not us, start) & board.queens and not context.captures_on_landing(move)):
                yield Explanation(move, "edge_pawn_evades_queen_and_knight_by_attacking_knight",
                                  ("The pawn escapes the queen and knight, joining its own queen against the knight.",),
                                  lines=((move,),))


@rule(moves=moves_by(chess.KNIGHT, capture=False, to_mask=EDGE_FILES))
def chased_knight_attacks_rook_under_queen_cover(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        start, end = move.from_square, move.to_square
        targets = chess.BB_KNIGHT_ATTACKS[end] & board.pieces_mask(chess.ROOK, not us)
        if not (targets and board.attackers_mask(not us, start) & board.pawns & EDGE_FILES):
            continue
        child = context.child(move)
        for take in context.captures_on_landing(move):
            if child.piece_type_at(take.from_square) != chess.QUEEN:
                continue
            after = play(child, take)
            for back in after.generate_legal_captures(from_mask=after.queens, to_mask=chess.BB_SQUARES[end]):
                yield Explanation(move, "knight_evades_edge_pawn_attacking_rook_with_queen_answer",
                                  ("The knight escapes the pawn and attacks a rook. A queen capture loses"
                                   " the queen to the other queen.",), lines=((move, take, back),))


@rule(moves=moves_by(chess.ROOK, capture=False))
def rook_counterattacks_knight_with_queen(context, moves):
    board = context.board
    us = board.turn
    knights = board.pieces_mask(chess.KNIGHT, not us) & EDGE_FILES
    if not knights:
        return
    for move in moves:
        start, end = move.from_square, move.to_square
        child = context.child(move)
        threats = board.attackers_mask(not us, start) & knights & child.attacks_mask(end)
        for knight in chess.scan_forward(threats):
            if (child.attackers_mask(us, knight) & board.queens and child.attackers_mask(not us, knight) & board.queens
                    and not context.captures_on_landing(move)):
                yield Explanation(move, "rook_escapes_edge_knight_joining_queen_against_it",
                                  ("The rook evades the knight and joins its queen in attacking it."
                                   " The opposing queen is defending the knight.",),
                                  bindings=(("knight", knight),), lines=((move,),))


@rule(moves=moves_by(chess.KNIGHT, from_mask=EDGE_FILES, capture=False))
def chased_knight_forks_queen_and_bishop(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        start, end = move.from_square, move.to_square
        targets = chess.BB_KNIGHT_ATTACKS[end] & board.occupied_co[not us]
        if not (targets & board.queens and targets & board.bishops
                and board.attackers_mask(not us, start) & board.rooks):
            continue
        for take in context.captures_on_landing(move):
            if board.piece_type_at(take.from_square) != chess.ROOK:
                continue
            after = play(context.child(move), take)
            for back in after.generate_legal_captures(from_mask=after.pawns, to_mask=chess.BB_SQUARES[end]):
                yield Explanation(move, "knight_evades_rook_forking_queen_and_bishop_under_pawn_cover",
                                  ("The knight escapes the rook and forks queen and bishop."
                                   " The pawn can take back if the rook takes it.",), lines=((move, take, back),))


@rule(moves=moves_by(chess.QUEEN, capture=False))
def queen_escapes_guarding_other_target(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        start, end = move.from_square, move.to_square
        knights = board.attackers_mask(not us, start) & board.knights
        if not knights or context.captures_on_landing(move):
            continue
        child = context.child(move)
        for knight in chess.scan_forward(knights):
            targets = child.attacks_mask(end) & board.occupied_co[us]
            bishops = targets & board.bishops & chess.BB_KNIGHT_ATTACKS[knight]
            rooks = targets & board.rooks & child.attackers_mask(us, knight)
            if bishops and rooks:
                yield Explanation(move, "queen_escapes_fork_guarding_bishop_and_rook_attacking_knight",
                                  ("The queen escapes, guarding both the other fork target"
                                   " and a rook that attacks the knight.",),
                                  bindings=(("bishop", chess.lsb(bishops)), ("rook", chess.lsb(rooks))), lines=((move,),))
