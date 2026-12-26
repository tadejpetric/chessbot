"""Countering material threats and aligning pieces behind contested pawns."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import CENTER, EDGE_FILES, moves_by
from ..registry import rule


@rule(moves=moves_by(chess.BISHOP, capture=False))
def line_through_center_pawn(context, moves):
    board = context.board
    them = not board.turn
    queens = board.pieces_mask(chess.QUEEN, them)
    pawns = board.pieces_mask(chess.PAWN, them) & CENTER
    if not (queens and pawns):
        return
    for move in moves:
        end = move.to_square
        for queen in chess.scan_forward(queens & chess.BB_DIAG_ATTACKS[end][0]):
            child = context.child(move)
            screen = chess.between(end, queen) & child.occupied
            if (screen.bit_count() == 1 and screen & pawns
                    and child.attackers_mask(not them, chess.lsb(screen)) & child.knights
                    and not exchange_on(child, end)[0]):
                yield Explanation(move, "bishop_attacks_queen_screen_with_knight_help",
                                  ("A central pawn shields the queen from the bishop."
                                   " A friendly knight can also attack the screen.",),
                                  bindings=(("pawn", chess.lsb(screen)), ("queen", queen)))


@rule(moves=moves_by(chess.PAWN, from_mask=EDGE_FILES, capture=False))
def exchange_attacked_bishops(context, moves):
    board = context.board
    us = board.turn
    own = board.pieces_mask(chess.BISHOP, us)
    if not own:
        return
    for move in moves:
        end = move.to_square
        targets = chess.BB_PAWN_ATTACKS[us][end] & board.pieces_mask(chess.BISHOP, not us)
        if not targets:
            continue
        child = context.child(move)
        for take in child.generate_legal_captures(from_mask=child.pawns, to_mask=own):
            after = play(child, take)
            for back in after.generate_legal_captures(from_mask=chess.BB_SQUARES[end], to_mask=targets):
                if not exchange_on(play(after, back), back.to_square)[0]:
                    yield Explanation(move, "edge_pawn_counterattacks_bishop_with_safe_reply",
                                      ("A pawn threatens our bishop. The edge pawn attacks an opposing bishop"
                                       " and can take it safely if the opponent takes ours.",),
                                      lines=((move, take, back),))


@rule(moves=moves_by(chess.KNIGHT, capture=False))
def knight_forks_rook_and_bishop(context, moves):
    board = context.board
    them = not board.turn
    for move in moves:
        targets = chess.BB_KNIGHT_ATTACKS[move.to_square] & board.occupied_co[them]
        if (targets & board.rooks and targets & board.bishops
                and not exchange_on(context.child(move), move.to_square)[0]):
            yield Explanation(move, "knight_forks_rook_and_bishop_without_local_loss",
                              ("The knight attacks a rook and bishop from a square"
                               " where captures cannot win it outright.",))


@rule(moves=moves_by(chess.ROOK, capture=False))
def answer_knight_fork(context, moves):
    board = context.board
    us = board.turn
    bishops = board.pieces_mask(chess.BISHOP, us)
    if not bishops:
        return
    for move in moves:
        start, end = move.from_square, move.to_square
        knights = board.attackers_mask(not us, start) & board.knights
        if not knights:
            continue
        child = context.child(move)
        for knight in chess.scan_forward(knights & child.attacks_mask(end)):
            for take in child.generate_legal_captures(from_mask=chess.BB_SQUARES[knight], to_mask=bishops):
                after = play(child, take)
                for back in after.generate_legal_captures(from_mask=board.pawns,
                                                          to_mask=chess.BB_SQUARES[take.to_square]):
                    yield Explanation(move, "rook_counterattacks_forking_knight_with_bishop_recapture",
                                      ("The rook attacks the knight that forked it and a bishop."
                                       " Taking the bishop allows a pawn recapture.",), lines=((move, take, back),))


@rule(moves=moves_by(chess.ROOK, capture=False))
def change_rook_file(context, moves):
    board = context.board
    us = board.turn
    own = board.pieces_mask(chess.PAWN, us)
    enemy = board.pieces_mask(chess.PAWN, not us)
    locked = own & ((enemy >> 8) if us else (enemy << 8)) & EDGE_FILES
    for move in moves:
        start, end = move.from_square, move.to_square
        if chess.square_rank(start) != chess.square_rank(end):
            continue
        child = context.child(move)
        file = chess.BB_FILES[chess.square_file(end)]
        pressure = child.attacks_mask(end) & file
        if (locked & chess.BB_FILES[chess.square_file(start)]
                and pressure & board.pieces_mask(chess.BISHOP, not us)):
            for bishop in chess.scan_forward(pressure & board.pieces_mask(chess.BISHOP, not us)):
                if child.attackers_mask(not us, bishop) & board.rooks & file and not context.captures_on_landing(move):
                    yield Explanation(move, "rook_leaves_locked_flank_to_attack_rook_backed_bishop",
                                      ("The rook leaves a file closed by opposing edge pawns and attacks"
                                       " a bishop backed by an opposing rook.",))
        for queen in chess.scan_forward(pressure & board.pieces_mask(chess.QUEEN, us)):
            for pawn in chess.scan_forward(child.attacks_mask(queen) & file & enemy):
                if (board.attackers_mask(us, pawn) & own and not context.captures_on_landing(move)
                        and chess.between(end, pawn) & chess.BB_SQUARES[queen]):
                    yield Explanation(move, "rook_joins_queen_behind_pawn_exchange",
                                      ("The rook backs its queen on the file where a pawn exchange is possible.",),
                                      bindings=(("queen", queen), ("pawn", pawn)))


@rule(moves=moves_by(chess.KNIGHT, capture=False))
def queen_backs_knight_fork(context, moves):
    board = context.board
    them = not board.turn
    for move in moves:
        end = move.to_square
        targets = chess.BB_KNIGHT_ATTACKS[end] & board.occupied_co[them]
        if not (targets & board.bishops and targets & board.queens):
            continue
        child = context.child(move)
        for take in child.generate_legal_captures(from_mask=child.bishops, to_mask=chess.BB_SQUARES[end]):
            after = play(child, take)
            for back in after.generate_legal_captures(from_mask=after.queens, to_mask=chess.BB_SQUARES[end]):
                if not exchange_on(play(after, back), end)[0]:
                    yield Explanation(move, "knight_forks_queen_and_bishop_with_queen_recapture",
                                      ("The knight attacks queen and bishop. The other bishop can take the knight,"
                                       " but our queen can recapture safely.",),
                                      lines=((move, take, back),))
