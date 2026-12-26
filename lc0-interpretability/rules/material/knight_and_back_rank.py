"""The choice to fork, to trade the knight for a rook, or to gain a tempo first."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import moves_by
from ..registry import rule


@rule(moves=moves_by(chess.KNIGHT))
def fork_forces_heavy_piece_capture(context, moves):
    board = context.board
    enemy = board.occupied_co[not board.turn]
    if not (enemy & board.queens and enemy & board.rooks):
        return
    for move in moves:
        end = move.to_square
        targets = chess.BB_KNIGHT_ATTACKS[end] & enemy
        if not (targets & board.queens and targets & board.rooks):
            continue
        child = context.child(move)
        lines = []
        for reply in child.legal_moves:
            if reply.to_square == end:
                break
            after = play(child, reply)
            captures = after.generate_legal_captures(from_mask=chess.BB_SQUARES[end],
                                                      to_mask=after.queens | after.rooks)
            take = max(captures, key=lambda m: after.piece_type_at(m.to_square), default=None)
            if not take:
                break
            lines.append((move, reply, take))
        else:
            if lines:
                yield Explanation(move, "knight_fork_forces_capture_of_queen_or_rook",
                                  ("The knight attacks a queen and a rook. After every reply"
                                   " the knight can take at least one heavy piece.",),
                                  bindings=(("queen", chess.lsb(targets & board.queens)),
                                            ("rook", chess.lsb(targets & board.rooks))), lines=tuple(lines))


@rule(moves=moves_by(chess.QUEEN, capture=False))
def queen_escapes_knight_preserving_recapture(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        start, end = move.from_square, move.to_square
        threats = board.attackers_mask(not us, start) & board.knights
        if not threats or context.captures_on_landing(move):
            continue
        child = context.child(move)
        for knight in chess.scan_forward(threats & child.attacks_mask(end)):
            rooks = chess.BB_KNIGHT_ATTACKS[knight] & board.pieces_mask(chess.ROOK, us)
            for rook in chess.scan_forward(rooks & child.attacks_mask(end)):
                if chess.square_distance(end, rook) != 1 or chess.square_distance(end, knight) != 1:
                    continue
                take, back = chess.Move(knight, rook), chess.Move(end, rook)
                if child.is_legal(take) and play(child, take).is_legal(back):
                    yield Explanation(move, "queen_steps_beside_both_forking_knight_and_rook",
                                      ("The queen escapes to a square next to both the knight and the rook."
                                       " It attacks the knight and can recapture if the knight takes the rook.",),
                                      lines=((move, take, back),))


@rule(moves=moves_by(chess.KNIGHT, target=chess.ROOK, to_mask=chess.BB_BACKRANKS))
def knight_for_rook_with_queen_recapture(context, moves):
    board = context.board
    for move in moves:
        for back in context.captures_on_landing(move):
            if board.piece_type_at(back.from_square) == chess.QUEEN:
                yield Explanation(move, "knight_takes_back_rank_rook_despite_queen_recapture",
                                  ("The knight takes a back-rank rook, gaining the exchange even if the queen takes.",),
                                  lines=((move, back),))


@rule(moves=moves_by(chess.PAWN, capture=False))
def counterattack_before_taking_knight(context, moves):
    board = context.board
    us = board.turn
    knights = board.pieces_mask(chess.KNIGHT, not us)
    if knights.bit_count() < 2 or not board.pieces_mask(chess.QUEEN, us):
        return
    for move in moves:
        start, end = move.from_square, move.to_square
        attackers = board.attackers_mask(not us, start) & knights & chess.BB_PAWN_ATTACKS[us][end]
        if not attackers or context.captures_on_landing(move):
            continue
        for other in board.generate_legal_captures(from_mask=board.queens, to_mask=knights & chess.BB_BACKRANKS):
            if not chess.BB_SQUARES[other.from_square] & board.attackers_mask(us, start):
                continue
            after = context.child(other)
            for lost in after.generate_legal_captures(from_mask=attackers, to_mask=chess.BB_SQUARES[start]):
                if any(play(after, lost).generate_legal_captures(to_mask=chess.BB_SQUARES[start])):
                    continue
                child = context.child(move)
                lines = []
                for retreat in child.generate_legal_moves(from_mask=chess.BB_SQUARES[lost.from_square]):
                    if play(child, retreat).is_legal(other):
                        lines.append((move, retreat, other))
                if lines:
                    yield Explanation(move, "pawn_counterattacks_knight_before_queen_takes_other_knight",
                                      ("Taking the back-rank knight at once would leave a pawn undefended."
                                       " The pawn can attack its attacker first. Some retreats still allow the queen capture.",),
                                      lines=((other, lost), *lines))


@rule(moves=moves_by(chess.KNIGHT, capture=False))
def chased_knight_returns_to_back_rank_defense(context, moves):
    board = context.board
    us = board.turn
    home = board.occupied_co[us] & chess.BB_BACKRANKS
    if not (home & board.queens and home & board.bishops):
        return
    for move in moves:
        targets = chess.BB_KNIGHT_ATTACKS[move.to_square] & home
        if (targets & board.bishops and targets & board.queens
                and board.attackers_mask(not us, move.from_square) & board.pawns
                and not context.captures_on_landing(move)):
            yield Explanation(move, "chased_knight_retreats_to_guard_queen_and_bishop",
                              ("The knight leaves the pawn attack while covering the queen and bishop.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.KNIGHT, capture=False))
def fork_before_exchange(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        targets = chess.BB_KNIGHT_ATTACKS[end] & board.occupied_co[not us]
        if not (targets & board.queens and targets & board.rooks) or context.captures_on_landing(move):
            continue
        child = context.child(move)
        lines = []
        for retreat in child.generate_legal_moves(from_mask=targets & board.queens, to_mask=~child.occupied):
            after = play(child, retreat)
            for take in after.generate_legal_captures(from_mask=chess.BB_SQUARES[end], to_mask=targets & board.rooks):
                back = chess.Move(retreat.to_square, take.to_square)
                if play(after, take).is_legal(back):
                    lines.append((move, retreat, take, back))
        if lines:
            yield Explanation(move, "safe_knight_fork_allows_exchange_after_queen_retreat",
                              ("The knight attacks a queen and rook without being immediately capturable."
                               " A queen retreat to defend the rook can still concede the exchange.",),
                              lines=tuple(lines))
