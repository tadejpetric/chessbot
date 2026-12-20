"""Immediate and forced mating motifs."""

import chess

from .core import Explanation, Strength
from .geometry import mating_checks, play, replies_with_mates
from .queries import has_heavy_piece, moves_by
from .registry import rule


# Tested-by: test_reasoning.MechanicsTests.test_back_rank_mate_checks_flight_squares
@rule()
def immediate_mates(context):
    board = context.board
    king = board.king(not board.turn)
    for move in context.legal_moves:
        if move not in context.checking_moves or not context.child(move).is_checkmate():
            continue
        rank = chess.square_rank(king)
        rear_rank = 7 if board.turn else 0
        mover = move.promotion or board.piece_type_at(move.from_square)
        back_rank = (
            rank == rear_rank == chess.square_rank(move.to_square)
            and mover in (chess.ROOK, chess.QUEEN)
            and move.to_square in context.child(move).checkers()
        )
        fact = (
            "A rook or queen checks along the back rank, and the king has no legal escape."
            if back_rank else "The check leaves no legal reply."
        )
        yield Explanation(move, "back_rank_mate" if back_rank else "immediate_mate", (fact,), ((move,),), Strength.MATE)


@rule(moves=moves_by(chess.BISHOP, check=True))
def pawn_backed_bishop_check_with_mate_branch(context, moves):
    board = context.board
    color = board.turn
    bishops = board.pieces_mask(chess.BISHOP, color)
    pawns = board.pieces_mask(chess.PAWN, color)
    rooks = board.pieces_mask(chess.ROOK, color)
    king = board.king(not color)
    if king is None or not all((bishops, pawns, rooks)):
        return
    for move in moves:
        child = context.child(move)
        target = chess.BB_SQUARES[move.to_square]
        recaptures = []
        for reply in child.generate_legal_captures(to_mask=target):
            recapture = next(play(child, reply).generate_legal_captures(from_mask=pawns, to_mask=target), None)
            if recapture:
                recaptures.append((move, reply, recapture))
        if not recaptures:
            continue
        for escape in child.generate_legal_moves(from_mask=chess.BB_SQUARES[king]):
            if child.is_capture(escape):
                continue
            mate = next(mating_checks(play(child, escape), rooks), None)
            if mate:
                yield Explanation(
                    move, "pawn_backed_bishop_check_with_mate_branch",
                    ("A pawn can recapture if the checking bishop is taken.",
                     "One king escape allows a rook mate."),
                    bindings=(("bishop", move.to_square), ("mating_rook", mate.from_square)),
                    lines=((move, escape, mate), *recaptures),
                )


@rule()
def rook_checks_forcing_king_back(context):
    board = context.board
    color = board.turn
    king = board.king(not color)
    rooks = board.pieces_mask(chess.ROOK, color)
    center_files = chess.BB_FILE_D | chess.BB_FILE_E
    if king is None or not rooks or not chess.BB_SQUARES[king] & center_files:
        return
    rank = chess.square_rank(king)
    for move in board.generate_legal_moves(from_mask=rooks, to_mask=center_files):
        if move not in context.checking_moves or board.is_capture(move):
            continue
        child = context.child(move)
        evasions = tuple(child.legal_moves)
        if evasions and all(reply.from_square == king and not child.is_capture(reply)
                            and (chess.square_rank(reply.to_square) - rank) * (1 if color else -1) > 0
                            for reply in evasions):
            yield Explanation(
                move, "rook_checks_forcing_king_back",
                ("The rook checks on a central file. Every legal reply moves the king back a rank.",),
                bindings=(("rook", move.to_square), ("king", king)),
                lines=tuple((move, reply) for reply in evasions),
            )


@rule()
def rook_checks_uncastled_king_on_open_file(context):
    board = context.board
    color = board.turn
    opponent = not color
    king = board.king(opponent)
    if king is None or not board.has_castling_rights(opponent):
        return
    file = chess.BB_FILES[chess.square_file(king)]
    if board.pawns & file or not file & (chess.BB_FILE_D | chess.BB_FILE_E):
        return
    for move in board.generate_legal_moves(from_mask=board.pieces_mask(chess.ROOK, color), to_mask=file):
        if move in context.checking_moves and not board.is_capture(move):
            yield Explanation(
                move, "rook_checks_uncastled_king_on_open_file",
                ("The rook takes the open central file with check before the king can castle.",),
                bindings=(("king", king), ("rook", move.to_square)),
                lines=((move,),),
            )


# Tested-by: test_reasoning.MechanicsTests.test_quiet_mate_threat_is_verified_against_all_defenses
@rule(when=has_heavy_piece)
def quiet_mate_threats(context):
    board = context.board
    if board.is_check():
        return
    heavy_pieces = board.pieces(chess.ROOK, board.turn) | board.pieces(chess.QUEEN, board.turn)
    bishops = board.pieces_mask(chess.BISHOP, board.turn)
    for move in board.generate_legal_moves(from_mask=int(heavy_pieces)):
        if board.is_capture(move) or move in context.checking_moves:
            continue
        child = context.child(move)
        passed = play(child, chess.Move.null())
        threat = next(mating_checks(passed, chess.BB_SQUARES[move.to_square]), None)
        if threat is None:
            continue
        yield Explanation(
            move, "relocated_piece_threatens_mate",
            (f"After a pass the relocated piece has {passed.san(threat)}.",),
            bindings=(("landing", move.to_square), ("mate_destination", threat.to_square)),
        )
        if (board.piece_type_at(move.from_square) == chess.QUEEN
                and not context.captures_on_landing(move)):
            after_mate = play(passed, threat)
            for bishop in chess.scan_forward(after_mate.attackers_mask(board.turn, threat.to_square) & bishops):
                yield Explanation(
                    move, "safe_queen_forms_bishop_mate_battery",
                    ("The queen can reach this square safely and threatens mate with bishop support.",),
                    bindings=(("bishop", bishop), ("queen", move.to_square), ("mate_destination", threat.to_square)),
                    lines=((move,),),
                )
                enemy = not board.turn
                if (board.attackers_mask(enemy, bishop) & board.queens
                        and child.attacks_mask(move.to_square) & chess.BB_SQUARES[bishop]
                        and child.attacks_mask(bishop) & chess.BB_SQUARES[move.to_square]):
                    yield Explanation(
                        move, "queen_protects_attacked_bishop_while_forming_mate_battery",
                        ("The queen and the attacked bishop now protect each other"
                         " and threaten mate together.",),
                        bindings=(("bishop", bishop), ("mate_destination", threat.to_square)),
                        lines=((move,),),
                    )
                attacks = board.attackers_mask(enemy, move.from_square) & board.pieces_mask(chess.QUEEN, enemy)
                for opposing_queen in chess.scan_forward(attacks):
                    if not board.attackers_mask(enemy, opposing_queen) & board.pieces_mask(chess.ROOK, enemy):
                        continue
                    yield Explanation(
                        move, "queen_leaves_contested_file_with_mate_threat",
                        ("The queen steps away from an opposing queen backed by a rook and threatens mate with bishop support.",),
                        bindings=(("opposing_queen", opposing_queen), ("mate_destination", threat.to_square)),
                        lines=((move,),),
                    )
        branches = replies_with_mates(child)
        if branches:
            yield Explanation(
                move, "quiet_mate_threat",
                (f"The relocated piece threatens {passed.san(threat)}. Every legal defense allows mate.",),
                tuple((move, branch.reply, branch.mate) for branch in branches),
                Strength.FORCED_MATE_NEXT_TURN,
            )


# Tested-by: test_reasoning.MechanicsTests.test_sacrifice_requires_a_working_follow_up_through_the_file
@rule(when=has_heavy_piece)
def sacrifices_for_mate(context):
    board = context.board
    heavy_pieces = board.pieces(chess.ROOK, board.turn) | board.pieces(chess.QUEEN, board.turn)
    for move in board.generate_legal_moves(from_mask=int(heavy_pieces)):
        if move not in context.checking_moves:
            continue
        child = context.child(move)
        acceptance = next(child.generate_legal_captures(to_mask=chess.BB_SQUARES[move.to_square]), None)
        if acceptance is None:
            continue
        yield Explanation(move, "checking_heavy_piece_can_be_taken",
                          ("The opponent can capture the piece that moved.",), ((move, acceptance),))
        king = child.king(child.turn)
        king_capture = chess.Move(king, move.to_square) if king is not None else None
        if (board.piece_type_at(move.from_square) == chess.QUEEN
                and board.piece_type_at(move.to_square) != chess.QUEEN
                and king_capture is not None
                and child.is_legal(king_capture)
                and not any(mating_checks(play(child, king_capture)))):
            yield Explanation(
                move, "king_takes_checking_queen_without_immediate_mate",
                ("The opposing king can take the checking queen and survive the next move.",),
                lines=((move, king_capture),),
            )
        branches = replies_with_mates(child)
        if branches:
            yield Explanation(
                move, "checking_sacrifice",
                ("The checking piece can be taken. Even accepting the sacrifice allows mate on the next move.",),
                tuple((move, branch.reply, branch.mate) for branch in branches),
                Strength.FORCED_MATE_NEXT_TURN,
            )



@rule(when=has_heavy_piece)
def protected_checks_for_mate(context):
    board = context.board
    for move in context.legal_moves:
        if (move not in context.checking_moves or context.captures_on_landing(move)
                or board.piece_type_at(move.from_square) not in (chess.QUEEN, chess.ROOK)):
            continue
        branches = replies_with_mates(context.child(move))
        if branches:
            yield Explanation(
                move, "heavy_piece_check_forces_mate",
                ("The checking piece cannot be taken and every legal evasion allows mate in one.",),
                tuple((move, branch.reply, branch.mate) for branch in branches),
                Strength.FORCED_MATE_NEXT_TURN,
            )


def mate_after_deflection(child, reply):
    """Prove mate after a particular recapture, possibly via a second capture.

    In the two-move case the recapturing piece must have guarded the square
    of the checking capture. Keep every legal evasion in the evidence.
    """
    after = play(child, reply)
    mate = next(mating_checks(after), None)
    if mate:
        return ((reply, mate),)
    guarded = child.attacks_mask(reply.from_square)
    for check in after.generate_legal_captures(to_mask=guarded):
        if not after.gives_check(check):
            continue
        branches = replies_with_mates(play(after, check))
        if branches:
            return tuple((reply, check, branch.reply, branch.mate) for branch in branches)
    return ()


@rule()
def piece_capture_with_poisoned_recaptures(context):
    """A recapture loses to mate. The opponent may have better moves elsewhere."""
    board = context.board
    targets = board.occupied_co[not board.turn] & ~board.pawns
    for move in board.generate_legal_captures(to_mask=targets):
        lines = []
        child = context.child(move)
        for reply in context.captures_on_landing(move):
            continuations = mate_after_deflection(child, reply)
            if not continuations:
                break
            lines.extend((move, *line) for line in continuations)
        else:
            if lines:
                yield Explanation(move, "taking_piece_back_allows_mate",
                                  ("Every direct recapture allows mate immediately or after a checking capture."
                                   " Other replies remain possible.",),
                                  lines=tuple(lines))
