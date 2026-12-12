"""Pawn captures, knight entries and rook exchanges around a contested file."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import CENTER, in_check, moves_by
from ..registry import rule


@rule(moves=moves_by(chess.PAWN, target=chess.PAWN, from_mask=chess.BB_FILE_F))
def open_pawn_chain_with_knight_tempo(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        targets = chess.BB_PAWN_ATTACKS[us][end] & board.occupied_co[not us]
        if (targets & board.pawns and targets & board.knights
                and board.attackers_mask(us, end) & board.knights & CENTER):
            for back in context.captures_on_landing(move):
                if chess.BB_SQUARES[back.from_square] & targets & board.pawns:
                    yield Explanation(move, "f_pawn_takes_under_knight_cover_drawing_pawn_off_king",
                                      ("The pawn takes with tempo on the knight. Recapturing with the attacked"
                                       " pawn opens the f-file near the king.",),
                                      lines=((move, back),))


@rule(moves=moves_by(chess.KNIGHT, from_mask=CENTER, target=chess.PAWN))
def invade_from_center(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        targets = chess.BB_KNIGHT_ATTACKS[end] & board.pieces_mask(chess.PAWN, not us)
        if ((board.attackers_mask(us, end) & board.pawns).bit_count() >= 2 and targets.bit_count() >= 2
                and targets & chess.BB_KING_ATTACKS[board.king(not us)] and not context.captures_on_landing(move)):
            yield Explanation(move, "knight_takes_between_two_pawns_attacking_king_shelter",
                              ("Two pawns support the knight capture. The knight attacks two more pawns,"
                               " including one beside the king.",), lines=((move,),))


@rule(moves=moves_by(chess.PAWN, from_mask=chess.BB_FILE_G, capture=False))
def pawn_chases_knight_pressuring_shelter(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        if chess.square_distance(move.from_square, board.king(us)) != 1:
            continue
        targets = chess.BB_PAWN_ATTACKS[us][end] & board.pieces_mask(chess.KNIGHT, not us)
        for knight in chess.scan_forward(targets):
            if board.attackers_mask(not us, move.from_square) & chess.BB_SQUARES[knight]:
                yield Explanation(move, "shelter_pawn_advances_against_knight_that_attacks_it",
                                  ("The g-pawn escapes the attacking knight and threatens it in turn.",),
                                  bindings=(("knight", knight),), lines=((move,),))


@rule(moves=moves_by(chess.KNIGHT, to_mask=CENTER, capture=False))
def knight_challenges_distant_bishop(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        guards = board.attackers_mask(us, end)
        if not (guards & board.queens and (guards & board.pawns).bit_count() >= 2
                and chess.BB_KNIGHT_ATTACKS[end] & board.pieces_mask(chess.KNIGHT, not us)):
            continue
        for take in context.captures_on_landing(move):
            if not chess.BB_SQUARES[take.from_square] & board.bishops & chess.BB_CORNERS:
                continue
            after = play(context.child(move), take)
            lines = tuple((move, take, back) for back in after.generate_legal_captures(
                from_mask=after.pawns, to_mask=chess.BB_SQUARES[end]))
            if len(lines) == 2:
                yield Explanation(move, "knight_attacks_knight_with_two_pawn_answers_to_corner_bishop",
                                  ("The queen and two pawns support a knight attack in the center."
                                   " Either pawn can take back if the distant bishop exchanges.",),
                                  lines=lines)


@rule(moves=moves_by(chess.ROOK, from_mask=chess.BB_FILE_A, capture=False))
def rook_doubles_against_center_pawn(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        file = chess.BB_FILES[chess.square_file(end)]
        cover = board.attackers_mask(us, end)
        targets = context.child(move).attacks_mask(end) & board.pieces_mask(chess.PAWN, not us) & CENTER
        if (cover & board.rooks & file and cover & board.bishops and targets & file
                and not context.captures_on_landing(move)):
            yield Explanation(move, "a_rook_doubles_under_bishop_cover_against_center_pawn",
                              ("The rook swings across under bishop cover and doubles against a central pawn.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.BISHOP, target=chess.KNIGHT, to_mask=CENTER))
def bishop_removes_knight_attacking_doubled_rooks(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        attacked = chess.BB_KNIGHT_ATTACKS[move.to_square] & board.pieces_mask(chess.ROOK, us)
        for rook in chess.scan_forward(attacked):
            file = chess.BB_FILES[chess.square_file(rook)]
            if board.attackers_mask(us, rook) & board.rooks & file:
                yield Explanation(move, "bishop_takes_knight_attacking_front_rook",
                                  ("The bishop removes the knight attacking the front rook of a doubled pair.",),
                                  bindings=(("rook", rook),), lines=((move,),))


@rule(moves=moves_by(chess.PAWN, target=chess.BISHOP, to_mask=CENTER))
def preserve_screen_between_rooks(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        for other in moves:
            if move == other or move.to_square != other.to_square:
                continue
            start = other.from_square
            file = chess.BB_FILES[chess.square_file(start)]
            rooks = board.attackers_mask(us, start) & board.rooks & file
            if not rooks or not board.attackers_mask(not us, start) & board.rooks & file:
                continue
            after = context.child(other)
            for take in after.generate_legal_captures(from_mask=after.rooks, to_mask=rooks):
                if after.gives_check(take):
                    yield Explanation(move, "pawn_takes_bishop_preserving_screen_against_checking_rook_capture",
                                      ("Both pawns can take the bishop. This capture keeps the file closed"
                                       " against a rook exchange with check.",),
                                      bindings=(("screen", start),), lines=((move,), (other, take)))


@rule(when=in_check)
def bishop_takes_checking_rook_in_front_of_queen(context):
    board = context.board
    for move in context.query(moves_by(chess.BISHOP, target=chess.ROOK)):
        target = chess.BB_SQUARES[move.to_square]
        if not (target & board.checkers_mask() and board.attackers_mask(board.turn, move.to_square) & board.queens):
            continue
        for take in context.captures_on_landing(move):
            if board.piece_type_at(take.from_square) != chess.ROOK:
                continue
            after = play(context.child(move), take)
            for back in after.generate_legal_captures(from_mask=board.queens, to_mask=target):
                yield Explanation(move, "bishop_takes_checking_rook_with_queen_behind_exchange",
                                  ("The bishop takes the checking rook. If the other rook follows,"
                                   " the queen takes it.",), lines=((move, take, back),))


@rule(moves=moves_by(chess.ROOK, target=chess.ROOK, check=True))
def doubled_rooks_exchange_with_check(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        child = context.child(move)
        behind = child.attackers_mask(us, end) & board.rooks & chess.BB_FILES[chess.square_file(end)]
        if not behind:
            continue
        lines = []
        for take in context.captures_on_landing(move):
            after = play(child, take)
            for back in after.generate_legal_captures(from_mask=behind, to_mask=chess.BB_SQUARES[end]):
                if after.gives_check(back):
                    lines.append((move, take, back))
        if lines:
            yield Explanation(move, "front_rook_takes_rook_with_second_rook_check_after_recapture",
                              ("The front rook captures with check. After a recapture the second rook"
                               " can capture on the same square with check again.",),
                              lines=tuple(lines))
