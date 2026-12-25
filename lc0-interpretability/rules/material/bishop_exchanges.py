"""Bishop exchanges."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import CENTER, moves_by
from ..registry import rule


@rule()
def minor_exchange_center_with_queen_recapture(context):
    board = context.board
    color = board.turn
    bishops = board.pieces_mask(chess.BISHOP, color)
    enemy_knights = board.pieces_mask(chess.KNIGHT, not color)
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    own_queens = board.pieces_mask(chess.QUEEN, color)
    for move in board.generate_legal_captures(from_mask=bishops, to_mask=enemy_knights & CENTER):
        land = move.to_square
        square = chess.BB_SQUARES[land]
        child = context.child(move)
        for take in child.generate_legal_captures(from_mask=enemy_pawns, to_mask=square):
            after = play(child, take)
            for reply in after.generate_legal_captures(from_mask=own_queens, to_mask=square):
                taken = play(after, reply)
                if exchange_on(taken, land)[0] > 0:
                    continue
                # The apparent extra pawn can be returned with check on
                # a neighboring square even if the queen itself is safe.
                counters = []
                pawns = taken.pieces_mask(chess.PAWN, color) & CENTER
                for counter in taken.generate_legal_captures(to_mask=pawns):
                    if not taken.gives_check(counter):
                        continue
                    checked = play(taken, counter)
                    loss, line = exchange_on(checked, counter.to_square)
                    if not loss:
                        counters.append((move, take, reply, counter, *line))
                if counters:
                    yield Explanation(
                        move, "queen_recapture_allows_recovery_of_center_pawn_with_check",
                        ("Taking back with the queen lets the opponent regain a central pawn with check.",),
                        lines=tuple(counters),
                    )
                    continue
                yield Explanation(
                    move, "bishop_takes_central_knight_with_queen_recapture",
                    ("The bishop exchanges the central knight, leaving the queen available to retake the pawn.",),
                    bindings=(("center", land), ("queen", reply.from_square)),
                    lines=((move, take, reply),),
                )
    own_pawns = board.pieces_mask(chess.PAWN, color)
    enemy_bishops = board.pieces_mask(chess.BISHOP, not color)
    enemy_queens = board.pieces_mask(chess.QUEEN, not color)
    for move in board.generate_legal_captures(from_mask=own_pawns & CENTER, to_mask=enemy_bishops & CENTER):
        land = move.to_square
        file = chess.BB_FILES[chess.square_file(land)]
        child = context.child(move)
        for take in child.generate_legal_captures(from_mask=enemy_queens & file, to_mask=chess.BB_SQUARES[land]):
            yield Explanation(
                move, "pawn_takes_central_bishop_before_queen_recapture",
                ("The pawn takes the central bishop even if the opposing queen retakes the pawn.",),
                bindings=(("center", land), ("opposing_queen", take.from_square)),
                lines=((move, take),),
            )


@rule()
def bishop_takes_wing_pawn_with_knight_recapture(context):
    board = context.board
    color = board.turn
    if not board.has_kingside_castling_rights(color):
        return
    home = chess.F1 if color else chess.F8
    if board.piece_at(home) != chess.Piece(chess.BISHOP, color):
        return
    wings = chess.BB_FILE_A | chess.BB_FILE_B | chess.BB_FILE_G | chess.BB_FILE_H
    pawns = board.pieces_mask(chess.PAWN, not color)
    bishops = board.pieces_mask(chess.BISHOP, not color)
    knights = board.pieces_mask(chess.KNIGHT, color)
    for move in board.generate_legal_captures(from_mask=chess.BB_SQUARES[home], to_mask=pawns & wings):
        square = chess.BB_SQUARES[move.to_square]
        child = context.child(move)
        for take in child.generate_legal_captures(from_mask=bishops, to_mask=square):
            for reply in play(child, take).generate_legal_captures(from_mask=knights, to_mask=square):
                yield Explanation(
                    move, "bishop_takes_wing_pawn_with_knight_recapture",
                    ("The bishop develops by taking a wing pawn, and the knight can retake if the bishops exchange.",),
                    bindings=(("pawn", move.to_square), ("knight", reply.from_square)),
                    lines=((move, take, reply),),
                )


@rule(moves=moves_by(chess.BISHOP, target=chess.QUEEN))
def bishop_takes_queen_without_leaving_bishop_hanging(context, moves):
    board = context.board
    color = board.turn
    knights = board.pieces_mask(chess.KNIGHT, color)
    enemy_bishops = board.pieces_mask(chess.BISHOP, not color)
    for move in moves:
        target = chess.BB_SQUARES[move.to_square]
        child = context.child(move)
        for alternative in board.generate_legal_captures(from_mask=knights, to_mask=target):
            after_knight = context.child(alternative)
            for loss in after_knight.generate_legal_captures(
                    from_mask=enemy_bishops, to_mask=chess.BB_SQUARES[move.from_square]):
                lost_square = chess.BB_SQUARES[loss.to_square]
                if any(play(after_knight, loss).generate_legal_captures(to_mask=lost_square)):
                    continue
                take = chess.Move(loss.from_square, move.to_square)
                if take not in child.legal_moves:
                    continue
                reply = chess.Move(alternative.from_square, move.to_square)
                if reply in play(child, take).legal_moves:
                    yield Explanation(
                        move, "bishop_takes_queen_without_leaving_bishop_hanging",
                        ("Taking with the knight would leave the bishop en prise.",
                         "Taking with the bishop keeps the knight available to finish the exchange."),
                        bindings=(("bishop", move.from_square), ("opposing_bishop", loss.from_square)),
                        lines=((move, take, reply), (alternative, loss)),
                    )


def shelter_pawn_recaptures(board, capture):
    child = play(board, capture)
    color = child.turn
    king = child.king(color)
    target = capture.to_square
    if king is None or chess.square_file(king) != chess.square_file(target) or chess.square_distance(king, target) != 2:
        return ()
    home_pawns = chess.BB_RANK_2 if color else chess.BB_RANK_7
    shield = child.pieces_mask(chess.PAWN, color) & home_pawns
    return tuple(child.generate_legal_captures(from_mask=shield, to_mask=chess.BB_SQUARES[target]))


@rule(moves=moves_by(chess.BISHOP, target=chess.BISHOP))
def bishops_exchange_near_king_shelter(context, moves):
    board = context.board
    color = board.turn
    queens = board.pieces_mask(chess.QUEEN, color)
    king = board.king(color)
    for move in moves:
        source, target = move.from_square, move.to_square
        recaptures = shelter_pawn_recaptures(board, move)
        if recaptures and board.attackers_mask(color, source) & queens:
            yield Explanation(
                move, "queen_backs_bishop_exchange_into_king_shelter",
                ("The queen backs the bishop along the exchange diagonal.",
                 "A pawn from the opposing king's shelter can recapture."),
                lines=tuple((move, reply) for reply in recaptures),
                bindings=(("bishop", source), ("opposing_bishop", target)),
            )
        if king is None or chess.square_file(king) != chess.square_file(source):
            continue
        if chess.square_distance(king, source) != 2 or board.is_check():
            continue
        opponent = board.copy(stack=False)
        opponent.turn = not color
        opponent.ep_square = None
        reverse = chess.Move(target, source)
        if reverse in opponent.legal_moves and shelter_pawn_recaptures(opponent, reverse):
            yield Explanation(
                move, "bishop_exchanges_to_preserve_king_shelter",
                ("The bishop can take first. If the opposing bishop took it, a shelter pawn could recapture.",
                 "Taking now removes that threat to the pawn shelter."),
                lines=((move,),),
                bindings=(("bishop", source), ("opposing_bishop", target), ("king", king)),
            )


@rule(moves=moves_by(chess.BISHOP, target=chess.BISHOP))
def bishop_exchange_keeps_connected_flank_pawns(context, moves):
    board = context.board
    if board.queens or board.rooks:
        return
    color = board.turn
    bishops = board.pieces_mask(chess.BISHOP, color)
    enemy_bishops = board.pieces_mask(chess.BISHOP, not color)
    if bishops.bit_count() != 1 or enemy_bishops.bit_count() != 1:
        return
    pawns = board.pieces_mask(chess.PAWN, color)
    enemy_knights = board.pieces_mask(chess.KNIGHT, not color)
    inner_files = {1: 0, 6: 7}
    for move in moves:
        landing = move.to_square
        file = chess.square_file(landing)
        if file not in inner_files:
            continue
        inner_pawns = pawns & chess.BB_FILES[file]
        outer_pawns = pawns & chess.BB_FILES[inner_files[file]]
        if not inner_pawns or not outer_pawns:
            continue
        child = context.child(move)
        reply = next(child.generate_legal_captures(from_mask=enemy_knights,
                                                   to_mask=chess.BB_SQUARES[landing]), None)
        if reply is None:
            continue
        for inner in chess.scan_forward(inner_pawns):
            for outer in chess.scan_forward(outer_pawns):
                if abs(chess.square_rank(inner) - chess.square_rank(outer)) <= 1:
                    yield Explanation(
                        move, "bishop_exchange_keeps_connected_flank_pawns",
                        ("The last bishops can trade while leaving connected pawns on the wing.",
                         "The opposing knight recaptures on the inner pawn's file."),
                        bindings=(("inner_pawn", inner), ("outer_pawn", outer), ("knight", landing)),
                        lines=((move, reply),),
                    )


@rule()
def bishop_takes_pawn_under_rook_cover(context):
    board = context.board
    color = board.turn
    bishops = board.pieces_mask(chess.BISHOP, color)
    rooks = board.pieces_mask(chess.ROOK, color)
    enemy_rooks = board.pieces_mask(chess.ROOK, not color)
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    edge = chess.BB_FILE_A | chess.BB_FILE_H
    king = board.king(not color)
    home_rank = chess.BB_RANK_8 if color else chess.BB_RANK_1
    if (king is None or rooks.bit_count() < 2 or not (enemy_rooks and enemy_pawns & edge)
            or not home_rank & chess.BB_SQUARES[king]):
        return
    for move in board.generate_legal_captures(from_mask=bishops, to_mask=enemy_pawns & edge):
        square = move.to_square
        target = chess.BB_SQUARES[square]
        file = chess.BB_FILES[chess.square_file(square)]
        alternatives = tuple(board.generate_legal_captures(from_mask=rooks & file, to_mask=target))
        child = context.child(move)
        if not alternatives or child.is_check():
            continue
        advance = child.copy(stack=False)
        advance.turn = color
        advance.ep_square = None
        entry = next((check for check in advance.generate_legal_moves(
            from_mask=rooks & ~file, to_mask=child.attacks_mask(square) & home_rank)
            if advance.gives_check(check)), None)
        if entry is None:
            continue
        for take in child.generate_legal_captures(from_mask=enemy_rooks & file, to_mask=target):
            after = play(child, take)
            for rook_capture in alternatives:
                reply = chess.Move(rook_capture.from_square, square)
                if reply in after.legal_moves:
                    yield Explanation(
                        move, "bishop_takes_pawn_under_rook_cover",
                        ("The bishop takes the pawn under rook cover.",
                         "The bishop also supports an entry square for the other rook on the back rank."),
                        bindings=(("bishop", square), ("covering_rook", reply.from_square),
                                  ("entry_square", entry.to_square)),
                        lines=((move, take, reply),),
                    )
