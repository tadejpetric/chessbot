"""King activity after the major pieces have been exchanged."""

import chess

from .core import Explanation
from .geometry import play
from .queries import CENTER, moves_by
from .registry import rule


def opposed_rook_file(board):
    if board.queens or board.rooks.bit_count() != 2:
        return chess.BB_EMPTY
    own = board.pieces_mask(chess.ROOK, board.turn)
    if not own:
        return chess.BB_EMPTY
    file = chess.BB_FILES[chess.square_file(chess.lsb(own))]
    return file if board.rooks & ~own & file and not board.pawns & file else chess.BB_EMPTY


def distance_to_center(square):
    file = chess.square_file(square)
    rank = chess.square_rank(square)
    return min(abs(file - 3), abs(file - 4)) + min(abs(rank - 3), abs(rank - 4))


@rule()
def king_approaches_center_in_minor_piece_endgame(context):
    board = context.board
    if board.queens or board.rooks or not board.pawns:
        return
    minors = board.knights | board.bishops
    # A bishop pair can also leave the back rank to its king while
    # covering the long diagonals from a distance.
    limit = 2 if len(board.pieces(chess.BISHOP, board.turn)) == 2 else 1
    if any((minors & board.occupied_co[color]).bit_count() > limit for color in chess.COLORS):
        return
    king = board.king(board.turn)
    if king is None:
        return
    distance = distance_to_center(king)
    for move in board.generate_legal_moves(from_mask=chess.BB_SQUARES[king]):
        improvement = distance - distance_to_center(move.to_square)
        if improvement > 0:
            yield Explanation(
                move, "king_approaches_center_in_minor_piece_endgame",
                ("With the major pieces gone, the king can move closer to the center.",
                 "A step inward by both file and rank brings the king closer than a sideways step."),
                activation=float(improvement),
                bindings=(("king_start", king), ("king_landing", move.to_square)),
                lines=((move,),),
            )


@rule()
def king_approaches_center_with_rooks_opposed(context):
    board = context.board
    file = opposed_rook_file(board)
    king = board.king(board.turn)
    if not file or king is None or board.is_check():
        return
    distance = distance_to_center(king)
    rook_file = chess.square_file(chess.lsb(file))
    file_distance = abs(chess.square_file(king) - rook_file)
    for move in board.generate_legal_moves(from_mask=chess.BB_SQUARES[king]):
        improvement = distance - distance_to_center(move.to_square)
        nearer_file = abs(chess.square_file(move.to_square) - rook_file) < file_distance
        if improvement > 0 and nearer_file and not board.is_capture(move):
            yield Explanation(
                move, "king_approaches_center_with_rooks_opposed",
                ("With queens gone and the rooks contesting a file, the king steps closer to the center.",),
                bindings=(("king", move.to_square),),
                lines=((move,),),
                activation=float(improvement),
            )


@rule()
def pawn_blocks_bishop_line_to_shelter(context):
    board = context.board
    color = board.turn
    king = board.king(color)
    if king is None:
        return
    pawns = board.pieces(chess.PAWN, color)
    bishops = board.pieces(chess.BISHOP, not color)
    for pawn in pawns & chess.BB_KING_ATTACKS[king]:
        for bishop in board.attackers(not color, pawn) & bishops:
            blocks = chess.between(bishop, pawn)
            for move in board.generate_legal_moves(from_mask=int(pawns), to_mask=blocks):
                reply = chess.Move(bishop, move.to_square)
                recapture = chess.Move(pawn, move.to_square)
                child = context.child(move)
                if not (child.is_legal(reply) and play(child, reply).is_legal(recapture)):
                    continue
                if opposed_rook_file(board):
                    yield Explanation(
                        move, "pawn_blocks_bishop_line_to_shelter",
                        ("The pawn interrupts the bishop's attack on the king shelter.",
                         "The sheltered pawn can recapture if the bishop takes the blocker."),
                        bindings=(("block", move.to_square), ("shelter_pawn", pawn)),
                        lines=((move, reply, recapture),),
                    )

                # The same interposition can meet a pawn break higher up the diagonal.
                contested = child.attacks_mask(move.to_square) & child.attacks_mask(bishop)
                for advance in child.generate_legal_moves(from_mask=child.pawns, to_mask=contested):
                    if child.is_capture(advance):
                        continue
                    stop = chess.Move(move.to_square, advance.to_square)
                    if play(child, advance).is_legal(stop):
                        yield Explanation(
                            move, "shelter_interposition_contests_bishop_backed_pawn_break",
                            ("The pawn blocks the bishop and challenges a pawn break backed by that bishop.",),
                            bindings=(("bishop", bishop), ("shelter_pawn", pawn)),
                            lines=((move, reply, recapture), (move, advance, stop)),
                        )


@rule(moves=moves_by(chess.PAWN))
def pawn_backs_advance_under_pawn_pressure(context, moves):
    board = context.board
    if not opposed_rook_file(board):
        return
    color = board.turn
    step = 8 if color else -8
    pawns = board.pieces_mask(chess.PAWN, color)
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    for move in moves:
        if move.to_square - move.from_square != 2 * step or board.is_capture(move):
            continue
        covered = chess.BB_PAWN_ATTACKS[color][move.to_square] & CENTER & ~board.occupied
        for square in chess.scan_forward(covered):
            source = square - step
            if not pawns & chess.BB_SQUARES[source]:
                continue
            child = context.child(move)
            if child.is_check():
                continue
            next_turn = play(child, chess.Move.null())
            advance = chess.Move(source, square)
            if not next_turn.is_legal(advance):
                continue
            after = play(next_turn, advance)
            for take in after.generate_legal_captures(from_mask=enemy_pawns, to_mask=chess.BB_SQUARES[square]):
                recapture = chess.Move(move.to_square, square)
                if play(after, take).is_legal(recapture):
                    yield Explanation(
                        move, "pawn_backs_advance_under_pawn_pressure",
                        ("The pawn prepares a recapture if the opposing pawn takes after the central advance.",),
                        bindings=(("advance", square), ("attacking_pawn", take.from_square)),
                        lines=((move,),),
                    )


@rule()
def bishop_retreat_keeps_rook_and_pawn_recaptures(context):
    board = context.board
    color = board.turn
    file = opposed_rook_file(board)
    if not file:
        return
    rook = board.pieces(chess.ROOK, color).pop()
    enemy_rook = board.pieces(chess.ROOK, not color).pop()
    rooks = chess.Move(enemy_rook, rook)
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    pawns = board.pieces_mask(chess.PAWN, color)
    for move in board.generate_legal_moves(from_mask=board.pieces_mask(chess.BISHOP, color) & file):
        if board.is_capture(move) or not board.attackers_mask(not color, move.from_square) & enemy_pawns:
            continue
        child = context.child(move)
        landed = chess.BB_SQUARES[move.to_square]
        if not child.is_legal(rooks) or any(child.generate_legal_captures(to_mask=landed)):
            continue
        if not play(child, rooks).is_legal(chess.Move(move.to_square, rook)):
            continue
        for take in child.generate_legal_captures(from_mask=enemy_pawns, to_mask=pawns & child.attacks_mask(move.to_square)):
            recapture = chess.Move(move.to_square, take.to_square)
            if play(child, take).is_legal(recapture):
                yield Explanation(
                    move, "bishop_retreat_keeps_rook_and_pawn_recaptures",
                    ("The bishop evades the pawn attack while keeping recaptures on both the rook and pawn squares.",),
                    bindings=(("bishop", move.to_square), ("pawn", take.to_square), ("rook", rook)),
                    lines=((move, rooks, chess.Move(move.to_square, rook)), (move, take, recapture)),
                )


@rule()
def bishop_and_pawn_exchanges(context):
    board = context.board
    color = board.turn
    if board.rooks or board.queens or board.knights:
        return
    pawns = board.pieces_mask(chess.PAWN, color)
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    bishops = board.pieces_mask(chess.BISHOP, color)
    enemy_bishops = board.pieces_mask(chess.BISHOP, not color)
    for move in board.generate_legal_captures(from_mask=pawns, to_mask=enemy_pawns):
        child = context.child(move)
        square = chess.BB_SQUARES[move.to_square]
        opened_bishop = board.attackers_mask(color, move.from_square) & bishops
        for take in child.generate_legal_captures(to_mask=square):
            for reply in play(child, take).generate_legal_captures(from_mask=opened_bishop, to_mask=square):
                yield Explanation(
                    move, "pawn_exchange_opens_bishop_recapture",
                    ("The pawn takes and clears its bishop's path to recapture on that square.",),
                    bindings=(("bishop", reply.from_square), ("exchange_square", move.to_square)),
                    lines=((move, take, reply),),
                )
        if any(child.generate_legal_captures(from_mask=enemy_bishops, to_mask=square)):
            step = 8 if color else -8
            advance = chess.Move(move.from_square, move.from_square + step)
            if (board.is_legal(advance) and not board.is_capture(advance)
                    and not any(context.child(advance).generate_legal_captures(to_mask=chess.BB_SQUARES[advance.to_square]))):
                yield Explanation(
                    advance, "pawn_steps_past_attack_instead_of_trading_into_bishop",
                    ("The pawn can advance out of the attack, while an exchange lets the opposing bishop take it.",),
                    bindings=(("pawn", advance.to_square), ("exchange_square", move.to_square)),
                    lines=((advance,),),
                )
    for move in board.generate_legal_captures(from_mask=bishops, to_mask=enemy_pawns & CENTER):
        if not context.captures_on_landing(move):
            yield Explanation(
                move, "bishop_takes_unprotected_central_pawn",
                ("The bishop can take the central pawn with no immediate recapture.",),
                bindings=(("pawn", move.to_square),),
                lines=((move,),),
            )


@rule()
def queenside_pawns_contest_flank_break(context):
    board = context.board
    color = board.turn
    if board.rooks or board.queens or board.knights:
        return
    rank = 1 if color else 6
    step = 8 if color else -8
    edge = chess.square(0, rank)
    own_pawn = chess.Piece(chess.PAWN, color)
    enemy_pawn = chess.Piece(chess.PAWN, not color)
    if board.piece_at(edge) != own_pawn:
        return
    middle = chess.square(2, rank) + 2 * step
    if board.piece_at(middle) != own_pawn or board.piece_at(middle + step) != enemy_pawn:
        return
    flank = chess.square(1, rank) + step
    if board.piece_at(flank) == own_pawn:
        advance = chess.Move(edge, edge + step)
        if board.is_legal(advance):
            yield Explanation(
                advance, "edge_pawn_prepares_flank_break_against_locked_pawns",
                ("The edge pawn backs the neighboring pawn's break against the locked c-pawns.",),
                bindings=(("break_square", flank + step),),
                lines=((advance,),),
            )
    opponent_flank = chess.square(1, rank) + 4 * step
    if board.piece_at(opponent_flank) == enemy_pawn and board.piece_at(edge + 4 * step) == enemy_pawn:
        advance = chess.Move(edge, edge + 2 * step)
        if board.is_legal(advance):
            child = context.child(advance)
            push = chess.Move(opponent_flank, opponent_flank - step)
            take = chess.Move(advance.to_square, push.to_square)
            if not child.is_legal(push):
                return
            after = play(child, push)
            other_take = chess.Move(middle, push.to_square)
            if after.is_legal(take) and after.is_legal(other_take):
                yield Explanation(
                    advance, "edge_pawn_restrains_supported_flank_break",
                    ("The edge pawn adds a second capture against the neighboring pawn's supported break.",),
                    bindings=(("break_square", push.to_square),),
                    lines=((advance, push, take), (advance, push, other_take)),
                )


@rule(moves=moves_by(chess.PAWN))
def attacked_pawn_advances_under_pawn_cover(context, moves):
    board = context.board
    color = board.turn
    if board.rooks or board.queens or board.knights:
        return
    pawns = board.pieces_mask(chess.PAWN, color)
    bishops = board.pieces_mask(chess.BISHOP, not color)
    for move in moves:
        if move.to_square - move.from_square != (8 if color else -8):
            continue
        if not board.attackers_mask(not color, move.from_square) & bishops:
            continue
        child = context.child(move)
        defenders = child.attackers_mask(color, move.to_square) & pawns
        if defenders and not context.captures_on_landing(move):
            yield Explanation(
                move, "attacked_pawn_advances_under_pawn_cover",
                ("The pawn steps off the opposing bishop's diagonal and stays under friendly pawn cover.",),
                bindings=(("pawn", move.to_square), ("defender", chess.lsb(defenders))),
                lines=((move,),),
            )
