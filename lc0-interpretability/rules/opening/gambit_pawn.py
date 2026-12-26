"""Holding a captured pawn and contesting a central knight's route back."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import CENTER, EDGE_FILES, double_pawn_advances, moves_by
from ..registry import rule


@rule(moves=double_pawn_advances)
def stop_flank_support(context, moves):
    board = context.board
    us = board.turn
    enemy = board.pieces_mask(chess.PAWN, not us)
    for landing, move in moves.items():
        if not chess.BB_SQUARES[landing] & EDGE_FILES:
            continue
        target = chess.lsb(chess.BB_PAWN_ATTACKS[us][landing])
        mask = chess.BB_SQUARES[target]
        if not (chess.BB_PAWN_ATTACKS[not us][target] & enemy
                and board.attackers_mask(us, target) & board.knights
                and board.attackers_mask(not us, target) & enemy):
            continue
        child = context.child(move)
        for push in child.generate_legal_moves(from_mask=enemy, to_mask=mask):
            if abs(push.from_square - target) != 16:
                continue
            take = chess.Move(landing, target)
            advanced = play(child, push)
            if not advanced.is_legal(take):
                continue
            taken = play(advanced, take)
            for back in taken.generate_legal_captures(from_mask=enemy, to_mask=mask):
                after = play(taken, back)
                for knight in after.generate_legal_captures(from_mask=board.knights, to_mask=mask):
                    if not exchange_on(play(after, knight), target)[0]:
                        yield Explanation(move, "edge_double_push_preempts_pawn_support_with_knight_recapture",
                                          ("The opponent can reinforce a pawn by a double push."
                                           " Meeting it in advance lets the edge pawn exchange"
                                           " and the knight recover the final pawn.",),
                                          lines=((move, push, take, back, knight),))


@rule(moves=moves_by(chess.KNIGHT, to_mask=CENTER, capture=False))
def knight_chases_bishop(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        start, end = move.from_square, move.to_square
        attacked = board.attackers_mask(not us, start) & board.bishops
        chase = chess.BB_KNIGHT_ATTACKS[end] & attacked
        if not (chase and board.attackers_mask(us, end) & board.pawns):
            continue
        child = context.child(move)
        if exchange_on(child, end)[0]:
            continue
        for bishop in chess.scan_forward(chase):
            if child.attacks_mask(bishop) & board.pieces_mask(chess.QUEEN, us):
                continue
            yield Explanation(move, "supported_knight_chases_attacking_bishop_without_exposing_queen",
                              ("The knight attacks its attacker from a pawn-backed central square."
                               " The bishop has no uncovered attack on the queen.",),
                              bindings=(("bishop", bishop),))


@rule(moves=moves_by(chess.BISHOP, capture=False))
def bishop_controls_knight_retreat(context, moves):
    board = context.board
    us = board.turn
    knights = board.pieces_mask(chess.KNIGHT, not us) & CENTER
    other = board.pieces_mask(chess.BISHOP, us)
    for move in moves:
        chased = board.attackers_mask(not us, move.from_square) & knights
        if not chased or context.captures_on_landing(move):
            continue
        child = context.child(move)
        entries = child.attacks_mask(move.to_square) & ~child.occupied
        for jump in child.generate_legal_moves(from_mask=chased, to_mask=entries):
            if not chess.BB_KNIGHT_ATTACKS[jump.to_square] & other & ~chess.BB_SQUARES[move.from_square]:
                continue
            take = chess.Move(move.to_square, jump.to_square)
            if play(child, jump).is_legal(take):
                yield Explanation(move, "chased_bishop_can_take_knight_attacking_other_bishop",
                                  ("A central knight attacks the bishop. The bishop chooses a post"
                                   " from which it can take the knight if it attacks the other bishop.",),
                                  lines=((move, jump, take),))


@rule(moves=moves_by(chess.KNIGHT, from_mask=CENTER, capture=False))
def turn_against_pinning_bishop(context, moves):
    board = context.board
    us = board.turn
    other = board.pieces_mask(chess.KNIGHT, us) & ~CENTER
    queens = board.pieces_mask(chess.QUEEN, us)
    bishops = board.pieces_mask(chess.BISHOP, not us)
    if not other or not queens or not bishops:
        return
    for move in moves:
        end = move.to_square
        if context.captures_on_landing(move):
            continue
        for bishop in chess.scan_forward(chess.BB_KNIGHT_ATTACKS[end] & bishops):
            targets = board.attacks_mask(bishop) & other
            if (targets and board.attackers_mask(us, bishop) & queens
                    and board.attackers_mask(not us, bishop) & board.pawns):
                yield Explanation(move, "central_knight_joins_queen_against_bishop_attacking_partner",
                                  ("The knight joins the queen against a pawn-supported bishop"
                                   " attacking the other knight.",), bindings=(("bishop", bishop),))


@rule(moves=moves_by(chess.ROOK, capture=False))
def challenge_center_chain(context, moves):
    board = context.board
    us = board.turn
    if not board.queens or not board.pieces_mask(chess.KNIGHT, not us) & CENTER:
        return
    for move in moves:
        end = move.to_square
        child = context.child(move)
        targets = child.attacks_mask(end) & board.pieces_mask(chess.PAWN, not us) & CENTER
        for pawn in chess.scan_forward(targets & chess.BB_FILES[chess.square_file(end)]):
            post = board.attacks_mask(pawn) & board.pieces_mask(chess.KNIGHT, not us) & CENTER
            if post and not context.captures_on_landing(move):
                yield Explanation(move, "rook_attacks_base_of_central_knight_outpost",
                                  ("The rook attacks along a file ending at a pawn"
                                   " that supports an opposing central knight.",),
                                  bindings=(("pawn", pawn), ("knight", chess.lsb(post))))


@rule(moves=moves_by(chess.QUEEN, capture=False))
def attack_pawn_behind_bishop(context, moves):
    board = context.board
    us = board.turn
    own = board.pieces_mask(chess.BISHOP, us)
    enemy = board.pieces_mask(chess.QUEEN, not us)
    pawns = board.pieces_mask(chess.PAWN, not us) & CENTER
    if not (own and enemy and pawns):
        return
    for move in moves:
        end = move.to_square
        child = context.child(move)
        targets = child.attacks_mask(end) & pawns
        if not targets or context.captures_on_landing(move):
            continue
        for queen in chess.scan_forward(enemy & chess.BB_FILES[chess.square_file(end)]):
            screen = chess.between(queen, end) & child.occupied
            if screen.bit_count() != 1 or not screen & own:
                continue
            for pawn in chess.scan_forward(targets):
                if not child.is_attacked_by(not us, pawn):
                    yield Explanation(move, "queen_backs_bishop_against_queen_and_attacks_loose_center",
                                      ("The queen backs the bishop attacked by the opposing queen"
                                       " on that file. It also attacks an undefended central pawn.",),
                                      bindings=(("pawn", pawn), ("bishop", chess.lsb(screen))))
