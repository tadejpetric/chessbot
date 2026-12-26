"""Coordinated queen and knight play on a contested central square."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import CENTER, moves_by
from ..registry import rule


def knight_exchange_with_queen_finish(board, queen, target):
    """Trace both knight captures before the queen takes on the same square."""
    square = chess.BB_SQUARES[target]
    for take in board.generate_legal_captures(from_mask=board.knights, to_mask=square):
        after = play(board, take)
        for reply in after.generate_legal_captures(from_mask=after.knights, to_mask=square):
            traded = play(after, reply)
            back = chess.Move(queen, target)
            if traded.is_legal(back) and traded.gives_check(back) and not exchange_on(play(traded, back), target)[0]:
                yield take, reply, back


@rule(moves=moves_by(chess.QUEEN, to_mask=CENTER, capture=False, check=False))
def queen_contests_pawn_break(context, moves):
    board = context.board
    for move in moves:
        end = move.to_square
        child = context.child(move)
        targets = child.attacks_mask(end) & CENTER & ~board.attacks_mask(move.from_square)
        if not targets or context.captures_on_landing(move):
            continue
        for push in child.generate_legal_moves(from_mask=child.pawns, to_mask=targets & ~child.occupied):
            if abs(push.from_square - push.to_square) != 16:
                continue
            advanced = play(child, push)
            for line in knight_exchange_with_queen_finish(advanced, end, push.to_square):
                yield Explanation(move, "queen_meets_center_push_with_knight_trade_and_check",
                                  ("After the opposing double push, the knights can trade"
                                   " on that square and the queen can retake with check.",),
                                  lines=((move, push, *line),))


@rule(moves=moves_by(chess.PAWN, capture=False))
def chase_queen_before_knight_entry(context, moves):
    board = context.board
    us = board.turn
    queens = board.pieces_mask(chess.QUEEN, not us) & CENTER
    if not queens:
        return
    for move in moves:
        end = move.to_square
        for queen in chess.scan_forward(queens & chess.BB_PAWN_ATTACKS[us][end]):
            child = context.child(move)
            entries = chess.between(queen, board.king(us)) & CENTER & ~child.occupied
            for jump in child.generate_legal_moves(from_mask=child.knights, to_mask=entries):
                if not (board.attackers_mask(us, jump.to_square) & board.knights
                        and board.attacks_mask(queen) & chess.BB_SQUARES[jump.to_square]):
                    continue
                take = chess.Move(end, queen)
                if play(child, jump).is_legal(take) and not exchange_on(child, end)[0]:
                    yield Explanation(move, "pawn_chases_queen_supporting_contested_knight_entry",
                                      ("The pawn attacks the queen before the opposing knight"
                                       " can occupy the central square she covers.",),
                                      lines=((move, jump, take),))


@rule(moves=moves_by(chess.KNIGHT, to_mask=CENTER, capture=False))
def knight_offers_queen_fork(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        child = context.child(move)
        if not chess.BB_KNIGHT_ATTACKS[end] & board.pieces_mask(chess.BISHOP, not us):
            continue
        for take in child.generate_legal_captures(from_mask=child.knights, to_mask=chess.BB_SQUARES[end]):
            after = play(child, take)
            for back in after.generate_legal_captures(from_mask=after.queens, to_mask=chess.BB_SQUARES[end]):
                fork = play(after, back)
                attacked = fork.attacks_mask(end) & fork.occupied_co[not us]
                if not attacked & fork.rooks or exchange_on(fork, end)[0]:
                    continue
                for pawn in chess.scan_forward(attacked & fork.pawns):
                    if not fork.is_attacked_by(not us, pawn):
                        yield Explanation(move, "knight_attacks_bishop_with_queen_fork_after_exchange",
                                          ("The knight attacks a bishop. Trading knights lets the queen"
                                           " attack a rook and an undefended pawn together.",),
                                          lines=((move, take, back),),
                                          bindings=(("rook", chess.lsb(attacked & fork.rooks)), ("pawn", pawn)))


def queen_check_after_bishop_recapture(board, take):
    """On the knight square, the bishop could recapture into a checking queen capture."""
    after = play(board, take)
    target = chess.BB_SQUARES[take.to_square]
    for back in after.generate_legal_captures(from_mask=after.bishops, to_mask=target):
        traded = play(after, back)
        for check in traded.generate_legal_captures(from_mask=traded.queens, to_mask=target):
            if traded.gives_check(check):
                yield back, check, play(traded, check)


@rule(moves=moves_by(chess.KNIGHT, target=chess.KNIGHT))
def choose_between_knight_and_recapturing_bishop(context, moves):
    board = context.board
    for take in moves:
        target = chess.BB_SQUARES[take.to_square]
        if not board.attackers_mask(board.turn, take.to_square) & board.queens:
            continue
        for back, check, checked in queen_check_after_bishop_recapture(board, take):
            alternative = chess.Move(take.from_square, back.from_square)
            if not board.is_legal(alternative):
                continue
            line = (take, back, check)
            pawn = next(checked.generate_legal_captures(from_mask=checked.pawns, to_mask=target), None)
            if pawn:
                yield Explanation(alternative, "knight_takes_bishop_instead_of_trading_on_pawn_guarded_square",
                                  ("The knight can take the defending bishop directly. In the knight trade"
                                   " the bishop could recapture and a pawn would answer the queen check.",),
                                  lines=((alternative,), (*line, pawn)))
            elif not exchange_on(checked, take.to_square)[0]:
                yield Explanation(take, "knight_exchange_permits_safe_queen_check_if_bishop_recaptures",
                                  ("If the bishop takes the knight, the queen can take the bishop"
                                   " with check and cannot be won on that square.",), lines=(line,))
