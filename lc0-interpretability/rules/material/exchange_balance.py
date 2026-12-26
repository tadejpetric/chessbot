"""Common tactical signals for every move, before more specific combinations."""

import chess

from ..activity import move_activity
from ..core import Explanation
from ..geometry import exchange_on, material_gain, play
from ..piece_activity import piece_activity
from ..registry import rule


def losing_exchanges(board, targets):
    """Profitable legal exchanges for the side to move on the given squares."""
    for square in chess.scan_forward(targets):
        if board.is_attacked_by(board.turn, square):
            gain, line = exchange_on(board, square)
            if gain > 0:
                yield square, (gain, line)


def loss_on_landing(child, end):
    """Account for en passant as well as ordinary captures on the new square."""
    loss, line = (exchange_on(child, end) if child.is_attacked_by(child.turn, end) else (0, ()))
    if child.ep_square is not None and not loss:
        for take in child.generate_legal_ep():
            if not exchange_on(play(child, take), take.to_square)[0]:
                return 1, (take,)
    return loss, line


def is_return_capture(board, move):
    if not board.move_stack or not board.is_capture(move):
        return False
    last = board.peek()
    return last.to_square == move.to_square and board.copy(stack=1).root().is_capture(last)


def material_threats(board, move, child, escaping):
    """The moved piece attacks a non-pawn that can be won if ignored."""
    if child.is_check() or child.has_legal_en_passant():
        # A legal en passant reply removes the pawn before either
        # attack of a double-push fork needs to be answered.
        return
    end = move.to_square
    targets = (child.attacks_mask(end) & child.occupied_co[child.turn] & ~child.pawns
               & ~board.attacks_mask(move.from_square))
    if not targets:
        return
    ready = play(child, chess.Move.null())
    for target in chess.scan_forward(targets):
        take = chess.Move(end, target)
        if not ready.is_legal(take) or material_gain(ready, take) <= exchange_on(play(ready, take), target)[0]:
            continue
        bindings = (("target", target),)
        if board.piece_type_at(target) == chess.QUEEN:
            yield Explanation(move, "attack_queen_with_material_threat",
                              ("The moved piece attacks the queen and the exchange there favors us.",),
                              bindings=bindings, lines=((move,),))
            if escaping:
                yield Explanation(move, "escape_losing_exchange_with_tempo_on_queen",
                                  ("Moving out of a losing exchange also threatens to win the queen.",),
                                  bindings=bindings, lines=((move,),))
        elif board.piece_type_at(target) == chess.ROOK:
            yield Explanation(move, "attack_rook_with_material_threat",
                              ("The moved piece attacks a rook that can lose material if ignored.",),
                              bindings=bindings, lines=((move,),))
        elif child.piece_type_at(end) == chess.PAWN:
            yield Explanation(move, "pawn_chases_minor_with_material_threat",
                              ("The pawn attacks a minor piece and can win material if ignored.",),
                              bindings=bindings, lines=((move,),))
        else:
            yield Explanation(move, "attack_minor_with_material_threat",
                              ("The moved piece attacks a minor piece on a losing exchange square.",),
                              bindings=bindings, lines=((move,),))


def pawn_defense(board, move, child, threats):
    """Track changes of guard, including a vacated line and a blocked recapture."""
    us = board.turn
    guarded = board.attacks_mask(move.from_square) & board.pieces_mask(chess.PAWN, us)
    dropped = guarded & ~child.attacks_mask(move.to_square)
    for square, (_, line) in losing_exchanges(child, dropped):
        if square in threats:
            continue
        yield Explanation(move, "withdraw_defender_losing_pawn",
                          ("A pawn defended by the moving piece can now be won by a local exchange.",),
                          bindings=(("pawn", square),), lines=((move, *line),))
    for square, (_, line) in threats.items():
        if square == move.from_square:
            yield Explanation(move, "move_pawn_out_of_losing_exchange",
                              ("The pawn leaves a square where the opponent could win it.",),
                              bindings=(("attacker", line[0].from_square),), lines=((move,),))
        elif not child.is_check() and not exchange_on(child, square)[0]:
            yield Explanation(move, "prevent_loss_of_attacked_pawn",
                              ("An opposing capture can no longer win the pawn.",),
                              bindings=(("pawn", square), ("attacker", line[0].from_square)), lines=((move,),))


def checking_capture_after_exchange(board, move, replies, cost):
    """A local loss can open a different file for a compensating check."""
    if len(replies) < 3 or len(replies) % 2 == 0:
        return
    us = board.turn
    sliders = (board.rooks | board.queens | board.bishops) & board.occupied_co[us]
    if not sliders:
        return
    after = play(board, move)
    for reply in replies:
        after.push(reply)
    for take in after.generate_legal_captures(from_mask=sliders):
        if take.to_square == move.to_square or not after.gives_check(take):
            continue
        between = chess.between(take.from_square, take.to_square)
        if not between & board.occupied & ~after.occupied:
            continue
        if material_gain(after, take) - exchange_on(play(after, take), take.to_square)[0] >= cost:
            yield Explanation(move, "local_exchange_opens_compensating_capture_with_check",
                              ("After the exchanges on the destination a line opens to another target."
                               " The checking capture there can recover the local deficit.",),
                              lines=((move, *replies, take),))


@rule()
def exchange_balance(context):
    board = context.board
    pieces = board.occupied_co[board.turn] & ~(board.kings | board.pawns)
    rival = None if board.is_check() else play(board, chess.Move.null())
    threats = dict(losing_exchanges(rival, pieces)) if rival else {}
    pawns = board.pieces_mask(chess.PAWN, board.turn)
    pawn_threats = dict(losing_exchanges(rival, pawns)) if rival else {}
    for move in context.legal_moves:
        start, end = move.from_square, move.to_square
        child = context.child(move)
        gain = material_gain(board, move)
        loss, replies = loss_on_landing(child, end)
        balance = gain - loss
        lines = ((move, *replies),)
        # A move can win the exchange on its own square but uncover
        # a more valuable piece elsewhere, even when evading check.
        others = pieces & child.occupied_co[board.turn] & ~chess.BB_SQUARES[end]
        exposed = dict(losing_exchanges(child, others))
        safe_elsewhere = all(cost <= gain for cost, _ in exposed.values())
        yield from move_activity(board, move, child, safe_landing=balance >= 0, safe_elsewhere=safe_elsewhere)
        if balance >= 0 and safe_elsewhere:
            yield from piece_activity(board, move, child)
        if balance < 0:
            yield from checking_capture_after_exchange(board, move, replies, -balance)
            if balance == -1:
                yield Explanation(move, "local_exchange_costs_pawn",
                                  ("Captures at the destination can cost a pawn.",), lines=lines)
            else:
                yield Explanation(move, "local_exchange_costs_more_than_pawn",
                                  ("The opposing captures at the destination can cost more than a pawn.",), lines=lines)
        elif gain and safe_elsewhere:
            if balance == 0:
                yield Explanation(move, "local_exchange_breaks_even",
                                  ("The captures on the destination can end in an even exchange.",), lines=lines)
            elif balance == 1:
                yield Explanation(move, "local_exchange_gains_pawn",
                                  ("After exchanges at the destination, the local gain is a pawn.",), lines=lines)
            else:
                yield Explanation(move, "local_exchange_gains_more_than_pawn",
                                  ("Even after exchanges on this square, the local gain exceeds a pawn.",), lines=lines)
            if is_return_capture(board, move):
                yield Explanation(move, "immediate_recapture_without_local_loss",
                                  ("The move recaptures on the previous capture square without a further local loss.",),
                                  lines=lines)
            elif board.move_stack and end == board.peek().to_square:
                yield Explanation(move, "take_piece_that_just_moved_without_local_loss",
                                  ("The move safely takes the piece that just moved.",), lines=lines)

        if balance >= 0:
            yield from material_threats(board, move, child, start in threats)
            if rival and not gain:
                yield from pawn_defense(board, move, child, pawn_threats)
        for piece, (cost, reply) in exposed.items():
            if child.piece_type_at(piece) == chess.QUEEN and cost - gain >= 4:
                yield Explanation(move, "queen_loss_exceeds_compensation_by_four_or_more",
                                  ("A capture of our queen can cost at least four points more than this move gains.",),
                                  bindings=(("queen", piece),), lines=((move, *reply),))
            if cost > gain:
                yield Explanation(move, "leave_more_valuable_piece_exposed",
                                  ("A capture on another square can win more than this move takes.",),
                                  bindings=(("exposed", piece),), lines=((move, *reply),))

        for piece, (_, line) in threats.items():
            attacker = line[0].from_square
            if piece == start and balance >= 0:
                yield Explanation(move, "move_piece_out_of_losing_exchange",
                                  ("The attacked piece escapes a losing exchange on its original square.",),
                                  bindings=(("attacker", attacker),), lines=lines)
                if (board.piece_type_at(start) == chess.ROOK and chess.square_file(start) != chess.square_file(end)
                        and not child.pawns & chess.BB_FILES[chess.square_file(end)]):
                    yield Explanation(move, "rook_escapes_losing_exchange_onto_open_file",
                                      ("The threatened rook escapes onto a file free of pawns.",),
                                      bindings=(("attacker", attacker),), lines=lines)
            elif piece != start and piece not in exposed:
                yield Explanation(move, "neutralize_losing_exchange_for_other_piece",
                                  ("A losing capture of another piece is no longer available.",),
                                  bindings=(("saved", piece), ("attacker", attacker)), lines=((move,),))
