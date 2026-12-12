"""Rook files."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import CENTER
from ..registry import rule


@rule()
def rooks_on_central_files(context):
    board = context.board
    color = board.turn
    home = chess.BB_RANK_1 if color else chess.BB_RANK_8
    files = chess.BB_FILE_D | chess.BB_FILE_E
    rooks = board.pieces_mask(chess.ROOK, color) & home
    enemy_rooks = board.pieces_mask(chess.ROOK, not color)
    shelter = board.pieces_mask(chess.PAWN, color)
    queen = board.pieces_mask(chess.QUEEN, color)
    enemy_queen = board.pieces_mask(chess.QUEEN, not color)
    forward = 8 if color else -8
    king = board.king(color)
    if king is None or not chess.BB_SQUARES[king] & home:
        return
    for move in board.generate_legal_moves(from_mask=rooks, to_mask=files & home):
        landing = move.to_square
        if board.is_capture(move):
            continue
        child = context.child(move)
        file = chess.BB_FILES[chess.square_file(landing)]
        queen_line = child.attacks_mask(landing) & queen & file
        opposing_queen = enemy_queen & file
        if (chess.square_file(move.from_square) < chess.square_file(landing)
                and chess.square_file(king) >= 5 and queen_line and opposing_queen):
            between_queens = chess.between(chess.lsb(queen_line), chess.lsb(opposing_queen))
            for other in board.generate_legal_moves(from_mask=rooks, to_mask=chess.BB_SQUARES[landing]):
                if (between_queens & board.pawns & CENTER and not between_queens & (board.occupied & ~board.pawns)
                        and abs(chess.square_file(other.from_square) - chess.square_file(king)) == 1):
                    yield Explanation(
                        move, "far_rook_backs_queen_on_contested_file",
                        ("The queenside rook backs the queen on the contested file and keeps the other rook beside the king.",),
                        bindings=(("queen", chess.lsb(queen_line)), ("retained_rook", other.from_square)),
                        lines=((move,), (other,)),
                    )
        bishops_in_line = child.attacks_mask(landing) & board.pieces_mask(chess.BISHOP, color) & file
        if bishops_in_line and not enemy_rooks & file and not (queen or enemy_queen):
            enemy_home = chess.BB_RANK_8 if color else chess.BB_RANK_1
            for reply in child.generate_legal_moves(from_mask=enemy_rooks & enemy_home, to_mask=file & enemy_home):
                contested = play(child, reply).attacks_mask(reply.to_square) & bishops_in_line
                if contested:
                    yield Explanation(
                        move, "rook_backs_bishop_on_contestable_file",
                        ("The rook guards the bishop on a central file the opposing rook can contest.",),
                        bindings=(("bishop", chess.lsb(contested)), ("opposing_rook", reply.to_square)),
                        lines=((move, reply),),
                    )
        if (abs(chess.square_file(move.from_square) - chess.square_file(king)) == 1
                and chess.BB_SQUARES[move.from_square + forward] & shelter
                and child.attackers_mask(color, landing) & queen):
            yield Explanation(
                move, "sheltered_king_rook_centralizes",
                ("The rook beside the king moves to a central file under queen support.",
                 "A friendly pawn remains in front of the rook's old square."),
                bindings=(("rook", landing), ("shelter_pawn", move.from_square + forward)),
                lines=((move,),),
            )
        opposing_rooks = enemy_rooks & chess.BB_FILES[chess.square_file(landing)]
        if opposing_rooks:
            yield Explanation(
                move, "rook_opposes_rook_on_central_file",
                ("The rook takes a central file already occupied by an opposing rook.",),
                bindings=(("rook", landing), ("opposing_rook", chess.lsb(opposing_rooks))),
                lines=((move,),),
            )
            direct_targets = child.attacks_mask(landing) & opposing_rooks
            if direct_targets:
                yield Explanation(
                    move, "rook_attacks_opposing_rook_on_central_file",
                    ("The rook's line to the opposing rook on the central file is clear.",),
                    bindings=(("rook", landing), ("opposing_rook", chess.lsb(direct_targets))),
                    lines=((move,),),
                )


@rule()
def rook_attacks_queen_and_keeps_adjacent_rook(context):
    board = context.board
    color = board.turn
    home = chess.BB_RANK_1 if color else chess.BB_RANK_8
    rooks = board.pieces_mask(chess.ROOK, color) & home
    if rooks.bit_count() < 2:
        return
    for queen in board.pieces(chess.QUEEN, not color):
        file = chess.BB_FILES[chess.square_file(queen)]
        square = file & home
        for move in board.generate_legal_moves(from_mask=rooks, to_mask=square):
            if board.is_capture(move):
                continue
            landing = move.to_square
            beside = rooks & chess.BB_CORNERS & chess.BB_KING_ATTACKS[landing]
            if not beside or beside & chess.BB_SQUARES[move.from_square]:
                continue
            child = context.child(move)
            take = chess.Move(queen, landing)
            if take not in child.legal_moves:
                continue
            reply = next(play(child, take).generate_legal_captures(from_mask=beside, to_mask=square), None)
            if reply:
                yield Explanation(
                    move, "rook_attacks_queen_and_keeps_adjacent_rook",
                    ("The rook attacks the queen along its file and the corner rook stays beside it.",
                     "The corner rook can recapture if the queen takes."),
                    bindings=(("rook", landing), ("queen", queen), ("covering_rook", reply.from_square)),
                    lines=((move, take, reply),),
                )


@rule()
def rook_backs_attacked_pawn_on_contested_file(context):
    board = context.board
    color = board.turn
    home = chess.BB_RANK_1 if color else chess.BB_RANK_8
    rooks = board.pieces_mask(chess.ROOK, color) & home
    other_rooks = board.pieces_mask(chess.ROOK, not color)
    queens = board.pieces_mask(chess.QUEEN, not color)
    pawns = board.pieces_mask(chess.PAWN, color) & CENTER
    for pawn in chess.scan_forward(pawns):
        file = chess.BB_FILES[chess.square_file(pawn)]
        if not (other_rooks & file and board.attackers_mask(not color, pawn) & queens):
            continue
        for move in board.generate_legal_moves(from_mask=rooks, to_mask=home & file):
            if board.is_capture(move):
                continue
            child = context.child(move)
            if child.attacks_mask(move.to_square) & chess.BB_SQUARES[pawn]:
                yield Explanation(
                    move, "rook_backs_attacked_pawn_on_contested_file",
                    ("The rook stays behind a pawn attacked by the queen on a file contested by an opposing rook.",),
                    bindings=(("rook", move.to_square), ("pawn", pawn)),
                    lines=((move,),),
                )


@rule()
def king_side_rook_lines_up_behind_bishop(context):
    board = context.board
    color = board.turn
    king = board.king(color)
    home = chess.BB_RANK_1 if color else chess.BB_RANK_8
    rooks = board.pieces_mask(chess.ROOK, color) & home
    bishops = board.pieces_mask(chess.BISHOP, color)
    enemy_bishops = board.pieces_mask(chess.BISHOP, not color)
    knights = board.pieces_mask(chess.KNIGHT, color)
    queens = board.pieces_mask(chess.QUEEN, color)
    center_files = chess.BB_FILE_D | chess.BB_FILE_E
    if king is None or rooks.bit_count() < 2 or not (home & chess.BB_SQUARES[king]):
        return
    for move in board.generate_legal_moves(from_mask=rooks, to_mask=home & center_files):
        source, target = move.from_square, move.to_square
        if abs(chess.square_file(source) - chess.square_file(king)) != 1 or board.is_capture(move):
            continue
        target_mask = chess.BB_SQUARES[target]
        if not any(board.generate_legal_moves(from_mask=rooks & ~chess.BB_SQUARES[source], to_mask=target_mask)):
            continue
        child = context.child(move)
        if any(child.generate_legal_captures(to_mask=queens)):
            continue
        file = chess.BB_FILES[chess.square_file(target)]
        for bishop in chess.scan_forward(child.attacks_mask(target) & bishops & file):
            for opposing_bishop in chess.scan_forward(enemy_bishops & file):
                if chess.between(target, opposing_bishop) & child.occupied != chess.BB_SQUARES[bishop]:
                    continue
                if child.attackers_mask(color, opposing_bishop) & knights:
                    yield Explanation(
                        move, "king_side_rook_lines_up_behind_bishop",
                        ("The rook beside the king supports its bishop and lines up with the bishop the knight attacks.",),
                        bindings=(("rook", target), ("friendly_bishop", bishop), ("opposing_bishop", opposing_bishop)),
                        lines=((move,),),
                    )


@rule()
def bishop_steps_clear_of_two_rook_files(context):
    board = context.board
    color = board.turn
    rooks = board.pieces_mask(chess.ROOK, color)
    bishops = board.pieces_mask(chess.BISHOP, color)
    enemy_bishops = board.pieces_mask(chess.BISHOP, not color)
    center_pawns = board.pieces_mask(chess.PAWN, color) & CENTER
    if rooks.bit_count() < 2 or not all((bishops, enemy_bishops, center_pawns)):
        return
    for bishop in chess.scan_forward(bishops):
        file = chess.BB_FILES[chess.square_file(bishop)]
        screened_rooks = board.attackers_mask(color, bishop) & rooks & file
        for rook in chess.scan_forward(screened_rooks):
            contested = enemy_bishops & file
            for other in chess.scan_forward(rooks & ~file):
                other_file = chess.BB_FILES[chess.square_file(other)]
                defended = board.attacks_mask(other) & center_pawns & other_file
                if not defended:
                    continue
                for move in board.generate_legal_moves(from_mask=chess.BB_SQUARES[bishop], to_mask=~other_file & chess.BB_ALL):
                    if board.is_capture(move):
                        continue
                    child = context.child(move)
                    threats = child.attacks_mask(rook) & contested
                    if threats and not context.captures_on_landing(move):
                        yield Explanation(
                            move, "bishop_steps_clear_of_two_rook_files",
                            ("The bishop clears one rook's line to the opposing bishop and leaves the other rook covering its pawn.",),
                            bindings=(("bishop", move.to_square), ("attacking_rook", rook), ("covering_rook", other)),
                            lines=((move,),),
                        )
