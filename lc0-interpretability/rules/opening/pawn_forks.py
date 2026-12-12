"""Knight exchanges and pawn forks when the king pawns meet."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import CENTER, moves_by
from ..registry import rule


def fork_with_double_push(board):
    """Pawn forks of a knight and bishop in which BxP permits QxB."""
    for push in board.generate_legal_moves(from_mask=board.pawns, to_mask=CENTER):
        if abs(push.from_square - push.to_square) != 16:
            continue
        targets = chess.BB_PAWN_ATTACKS[board.turn][push.to_square] & board.occupied_co[not board.turn]
        if not (targets & board.bishops and targets & board.knights):
            continue
        forked = play(board, push)
        landing = chess.BB_SQUARES[push.to_square]
        for take in forked.generate_legal_captures(from_mask=targets & board.bishops, to_mask=landing):
            after = play(forked, take)
            for back in after.generate_legal_captures(from_mask=after.queens, to_mask=landing):
                yield chess.lsb(targets & board.knights), (push, take, back)


@rule(moves=moves_by(chess.KNIGHT, to_mask=CENTER, target=chess.PAWN))
def knight_sacrifice_for_pawn_fork(context, moves):
    board = context.board
    if not board.pieces_mask(chess.BISHOP, not board.turn):
        return
    for move in moves:
        for reply in context.captures_on_landing(move):
            if board.piece_type_at(reply.from_square) != chess.KNIGHT:
                continue
            after = play(context.child(move), reply)
            for knight, line in fork_with_double_push(after):
                if knight == move.to_square:
                    yield Explanation(move, "knight_takes_center_pawn_drawing_knight_into_pawn_fork",
                                      ("If the other knight takes, a double pawn push forks it and a bishop.",
                                       "The queen covers the forking pawn against the bishop."),
                                      bindings=(("fork", line[0].to_square), ("bishop", line[1].from_square)),
                                      lines=((move, reply, *line),))


@rule()
def pawn_forks_knight_and_bishop(context):
    board = context.board
    if not (board.pieces_mask(chess.KNIGHT, not board.turn) & CENTER
            and board.pieces_mask(chess.BISHOP, not board.turn)):
        return
    for knight, line in fork_with_double_push(board):
        yield Explanation(line[0], "double_pawn_push_forks_knight_and_bishop_under_queen_cover",
                          ("The double push forks knight and bishop. A bishop capture allows a queen recapture.",),
                          bindings=(("knight", knight), ("bishop", line[1].from_square)), lines=(line,))


@rule(moves=moves_by(chess.PAWN, to_mask=CENTER, capture=False))
def pawn_forks_bishop_and_pawn(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        targets = chess.BB_PAWN_ATTACKS[us][end] & board.occupied_co[not us]
        if not (targets & board.bishops and targets & board.pawns and abs(move.from_square - end) == 16):
            continue
        for take in context.captures_on_landing(move):
            if not chess.BB_SQUARES[take.from_square] & targets & board.pawns:
                continue
            after = play(context.child(move), take)
            for back in after.generate_legal_captures(from_mask=after.knights, to_mask=chess.BB_SQUARES[end]):
                yield Explanation(move, "pawn_forks_bishop_and_pawn_with_knight_recapture",
                                  ("A central double push attacks a bishop and a pawn.",
                                   "A knight can take back if the pawn captures."),
                                  lines=((move, take, back),))


@rule(moves=moves_by(chess.PAWN, target=chess.PAWN, to_mask=CENTER))
def pawn_removes_bishop_fork(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        if (board.attacks_mask(end) & board.pieces_mask(chess.BISHOP, us)
                and chess.BB_PAWN_ATTACKS[us][end] & board.pieces_mask(chess.KNIGHT, not us)):
            yield Explanation(move, "pawn_removes_attack_on_bishop_with_knight_tempo",
                              ("The pawn takes the pawn attacking the bishop and threatens a knight.",),
                              lines=((move,),))
