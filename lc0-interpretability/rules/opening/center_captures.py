"""Center captures."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import CENTER, moves_by
from ..registry import rule


@rule()
def pawn_and_knight_capture_on_opening_center_file(context):
    board = context.board
    color = board.turn
    enemy_pawns = board.pieces_mask(chess.PAWN, not color) & CENTER
    enemy_knights = board.pieces_mask(chess.KNIGHT, not color)
    own_knights = board.pieces_mask(chess.KNIGHT, color)
    pawns = board.pieces_mask(chess.PAWN, color)
    for move in board.generate_legal_captures(from_mask=pawns & ~CENTER, to_mask=enemy_pawns):
        target = chess.BB_SQUARES[move.to_square]
        if not any(board.generate_legal_captures(from_mask=own_knights, to_mask=target)):
            continue
        child = context.child(move)
        for take in child.generate_legal_captures(from_mask=enemy_knights, to_mask=target):
            for reply in play(child, take).generate_legal_captures(from_mask=own_knights, to_mask=target):
                yield Explanation(
                    move, "flank_pawn_exchanges_before_contesting_with_knight",
                    ("The pawn can trade first and the knight can recapture if the opposing knight takes.",),
                    bindings=(("center", move.to_square), ("knight", reply.from_square)),
                    lines=((move, take, reply),),
                )
    own_queens = board.pieces_mask(chess.QUEEN, color)
    for move in board.generate_legal_captures(from_mask=own_knights, to_mask=enemy_pawns):
        target = chess.BB_SQUARES[move.to_square]
        file = chess.BB_FILES[chess.square_file(move.to_square)]
        child = context.child(move)
        if not child.attackers_mask(color, move.to_square) & own_queens & file:
            continue
        for take in child.generate_legal_captures(from_mask=enemy_knights, to_mask=target):
            after = play(child, take)
            for reply in after.generate_legal_captures(from_mask=own_queens & file, to_mask=target):
                recaptured = play(after, reply)
                refutation = next(recaptured.generate_legal_captures(to_mask=target), None)
                if refutation:
                    yield Explanation(
                        move, "second_defender_can_take_recapturing_queen",
                        ("After the knight exchange a further defender could take the recapturing queen.",),
                        bindings=(("center", move.to_square), ("defender", refutation.from_square)),
                        lines=((move, take, reply, refutation),),
                    )
                    continue
                yield Explanation(
                    move, "knight_takes_center_pawn_with_queen_recapture",
                    ("The knight takes first and the queen can retake if the opposing knight exchanges.",),
                    bindings=(("center", move.to_square), ("queen", reply.from_square)),
                    lines=((move, take, reply),),
                )


@rule()
def pawn_capture_invites_adjacent_bishop_recapture(context):
    board = context.board
    color = board.turn
    pawns = board.pieces_mask(chess.PAWN, color) & CENTER
    enemy_bishops = board.pieces_mask(chess.BISHOP, not color)
    opposing_third = chess.BB_RANK_6 if color else chess.BB_RANK_3
    for move in board.generate_legal_captures(from_mask=pawns, to_mask=opposing_third):
        child = context.child(move)
        for reply in child.generate_legal_captures(from_mask=enemy_bishops,
                                                   to_mask=chess.BB_SQUARES[move.to_square]):
            if chess.square_distance(reply.from_square, reply.to_square) == 1:
                yield Explanation(
                    move, "pawn_capture_invites_adjacent_bishop_recapture",
                    ("The advanced pawn captures and offers a recapture to an adjacent opposing bishop.",),
                    bindings=(("capture_square", move.to_square), ("bishop", reply.from_square)),
                    lines=((move, reply),),
                )


@rule()
def pawn_exchanges_to_open_queen_file(context):
    board = context.board
    color = board.turn
    enemy_home = chess.BB_RANK_8 if color else chess.BB_RANK_1
    for move in board.generate_legal_captures(
            from_mask=board.pieces_mask(chess.PAWN, color) & CENTER,
            to_mask=board.pieces_mask(chess.PAWN, not color) & ~CENTER):
        child = context.child(move)
        file = chess.BB_FILES[chess.square_file(move.from_square)]
        for take in child.generate_legal_captures(
                from_mask=child.pieces_mask(chess.BISHOP, not color) & ~enemy_home,
                to_mask=chess.BB_SQUARES[move.to_square]):
            replied = play(child, take)
            for queen in replied.pieces(chess.QUEEN, color) & file:
                targets = (replied.attacks_mask(queen) & ~board.attacks_mask(queen)
                           & file & CENTER & replied.pieces_mask(chess.PAWN, not color))
                for target in chess.scan_forward(targets):
                    yield Explanation(
                        move, "pawn_exchanges_to_open_queen_file",
                        ("Exchanging the flank pawn with its bishop recapture opens the queen's file onto the remaining central pawn.",),
                        bindings=(("queen", queen), ("central_pawn", target)),
                        lines=((move, take),),
                    )


@rule()
def minor_piece_recaptures_in_center(context):
    board = context.board
    color = board.turn
    advanced_rank = chess.BB_RANK_5 if color else chess.BB_RANK_4
    targets = board.pieces_mask(chess.PAWN, not color) & CENTER
    knights = board.pieces_mask(chess.KNIGHT, color)
    bishops = board.pieces_mask(chess.BISHOP, color)
    for move in board.generate_legal_captures(from_mask=knights, to_mask=targets):
        target = chess.BB_SQUARES[move.to_square]
        if not any(board.generate_legal_captures(from_mask=bishops, to_mask=target)):
            continue
        child = context.child(move)
        for take in child.generate_legal_captures(from_mask=child.pieces_mask(chess.KNIGHT, not color), to_mask=target):
            after = play(child, take)
            for reply in after.generate_legal_captures(from_mask=bishops, to_mask=target):
                lost = next(play(after, reply).generate_legal_captures(to_mask=target), None)
                if lost:
                    yield Explanation(
                        move, "another_defender_can_take_recapturing_bishop",
                        ("After the knight exchange, a further defender could take the recapturing bishop.",),
                        bindings=(("center", move.to_square), ("defender", lost.from_square)),
                        lines=((move, take, reply, lost),),
                    )
                    continue
                yield Explanation(
                    move, "knight_takes_center_pawn_to_keep_bishop",
                    ("The knight can take first so a bishop remains after the opposing knight exchanges.",),
                    bindings=(("center", move.to_square), ("bishop", reply.from_square)),
                    lines=((move, take, reply),),
                )
    for move in board.generate_legal_captures(
            from_mask=board.pieces_mask(chess.PAWN, color) & CENTER, to_mask=targets & advanced_rank):
        child = context.child(move)
        opposing_minors = child.occupied_co[not color] & (child.knights | child.bishops)
        for take in child.generate_legal_captures(from_mask=opposing_minors, to_mask=chess.BB_SQUARES[move.to_square]):
            for reply in play(child, take).generate_legal_captures(
                    from_mask=knights, to_mask=chess.BB_SQUARES[move.to_square]):
                yield Explanation(
                    move, "pawn_captures_advanced_pawn_with_knight_recapture",
                    ("A central pawn can take the advanced pawn and a knight can recapture if a minor piece replies.",),
                    bindings=(("center", move.to_square), ("knight", reply.from_square)),
                    lines=((move, take, reply),),
                )


@rule()
def flank_pawn_captures_to_open_doubled_pawn_file(context):
    board = context.board
    color = board.turn
    pawns = board.pieces_mask(chess.PAWN, color)
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    flank = chess.BB_ALL & ~(chess.BB_FILE_D | chess.BB_FILE_E)
    for move in board.generate_legal_captures(from_mask=pawns & flank, to_mask=enemy_pawns & CENTER):
        file = chess.BB_FILES[chess.square_file(move.from_square)]
        doubled = file & enemy_pawns
        if doubled.bit_count() < 2:
            continue
        child = context.child(move)
        for reply in child.generate_legal_captures(from_mask=doubled, to_mask=chess.BB_SQUARES[move.to_square]):
            yield Explanation(
                move, "flank_pawn_captures_to_open_doubled_pawn_file",
                ("The flank pawn captures in the center.",
                 "Recapturing with the forward doubled pawn leaves the rear pawn on a half-open file."),
                bindings=(("captured_pawn", move.to_square), ("recapturing_pawn", reply.from_square)),
                lines=((move, reply),),
            )


@rule(moves=moves_by(chess.PAWN, capture=True))
def pawn_capture_forms_central_pair(context, moves):
    board = context.board
    color = board.turn
    pawns = board.pieces_mask(chess.PAWN, color)
    central_pawns = pawns & CENTER
    for move in moves:
        landing = move.to_square
        adjacent = (chess.BB_SQUARES[landing] << 1) & ~chess.BB_FILE_A
        adjacent |= (chess.BB_SQUARES[landing] >> 1) & ~chess.BB_FILE_H
        adjacent &= central_pawns & ~chess.BB_SQUARES[move.from_square]
        if adjacent:
            yield Explanation(
                move, "pawn_capture_forms_central_pair",
                ("The capture places a pawn alongside a friendly central pawn.",),
                bindings=(("landing", landing), ("central_pawn", chess.lsb(adjacent))),
                lines=((move,),),
            )


@rule()
def pawn_capture_opens_backed_queen_exchange(context):
    board = context.board
    color = board.turn
    queens = board.pieces(chess.QUEEN, color)
    opposing_queens = board.pieces_mask(chess.QUEEN, not color)
    rooks = board.pieces_mask(chess.ROOK, color)
    if not queens or not opposing_queens or not rooks:
        return
    for move in board.generate_legal_captures(
            from_mask=board.pieces_mask(chess.PAWN, color) & CENTER,
            to_mask=board.pieces_mask(chess.PAWN, not color)):
        file = chess.BB_FILES[chess.square_file(move.from_square)]
        child = context.child(move)
        for queen in queens & file:
            if not child.attackers_mask(color, queen) & rooks & file:
                continue
            targets = child.attacks_mask(queen) & opposing_queens & file
            for take in child.generate_legal_captures(from_mask=targets, to_mask=chess.BB_SQUARES[queen]):
                for recapture in play(child, take).generate_legal_captures(
                        from_mask=rooks & file, to_mask=chess.BB_SQUARES[queen]):
                    yield Explanation(
                        move, "pawn_capture_opens_backed_queen_exchange",
                        ("The pawn takes while opening the file between the two queens.",
                         "The rook behind the queen can recapture if the opposing queen trades."),
                        bindings=(("queen", queen), ("rook", recapture.from_square)),
                        lines=((move, take, recapture),),
                    )
