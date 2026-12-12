"""Pawn breaks, exchanges and battery formation around a centralized queen."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import CENTER, moves_by, passed_pawns
from ..registry import rule


@rule(moves=moves_by(chess.PAWN, from_mask=chess.BB_FILE_C))
def flank_pawn_works_with_center_queen(context, moves):
    board = context.board
    us = board.turn
    queens = board.pieces_mask(chess.QUEEN, us) & CENTER
    if not queens:
        return
    for move in moves:
        end = move.to_square
        if not board.attackers_mask(us, end) & queens:
            continue
        if chess.BB_PAWN_ATTACKS[us][end] & CENTER & board.pieces_mask(chess.PAWN, not us):
            yield Explanation(move, "queen_backs_c_pawn_break",
                              ("A central queen supports the c-pawn break against the opposing center.",),
                              lines=((move,),))
        if board.piece_type_at(end) == chess.PAWN and chess.BB_SQUARES[end] & CENTER:
            yield Explanation(move, "queen_backs_c_pawn_exchange",
                              ("The c-pawn takes in the center under its queen's protection.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.QUEEN, from_mask=chess.BB_BACKRANKS, capture=False))
def queen_steps_off_contested_file(context, moves):
    board = context.board
    us = board.turn
    second = chess.BB_RANK_2 if us else chess.BB_RANK_7
    for move in moves:
        file = chess.BB_FILES[chess.square_file(move.from_square)]
        if (not file & chess.BB_FILE_D or not board.pieces_mask(chess.ROOK, not us) & file
                or not chess.BB_SQUARES[move.to_square] & second & chess.BB_FILE_E):
            continue
        if board.pieces_mask(chess.QUEEN, not us) & file & CENTER:
            yield Explanation(move, "queen_leaves_opposing_central_battery",
                              ("The queen steps off the file facing an opposing central queen and rook.",),
                              lines=((move,),))
        if board.pieces_mask(chess.ROOK, not us) & file & board.attacks_mask(move.from_square):
            yield Explanation(move, "queen_evades_rook_toward_center",
                              ("The queen steps diagonally away from a direct rook attack on the d-file.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.BISHOP, from_mask=chess.BB_BACKRANKS, capture=False))
def bishop_develops_to_back_contested_pawn(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        if not chess.BB_SQUARES[move.to_square] & (chess.BB_FILE_B | chess.BB_FILE_G):
            continue
        targets = context.child(move).attacks_mask(move.to_square) & board.pieces_mask(chess.PAWN, us) & CENTER
        for pawn in chess.scan_forward(targets):
            attackers = board.attackers_mask(not us, pawn)
            if attackers & board.pawns and attackers & board.queens:
                yield Explanation(move, "bishop_develops_behind_pawn_facing_queen",
                                  ("A fianchetto defends a center pawn attacked by both a pawn and a queen.",),
                                  bindings=(("pawn", pawn),))


@rule(moves=moves_by(chess.QUEEN, target=chess.PAWN, to_mask=CENTER))
def queen_invites_exchange_on_file(context, moves):
    for move in moves:
        child = context.child(move)
        for reply in context.captures_on_landing(move):
            if child.piece_type_at(reply.from_square) != chess.QUEEN:
                continue
            after = play(child, reply)
            for take in after.generate_legal_captures(from_mask=after.bishops,
                                                     to_mask=chess.BB_SQUARES[move.to_square]):
                cost, line = exchange_on(child, move.to_square)
                if cost > 1:
                    yield Explanation(move, "queen_takes_center_pawn_but_loses_material_to_another_exchange",
                                      ("The opponent need not exchange queens on the central pawn."
                                       " The best local capture sequence costs more than the pawn.",),
                                      lines=((move, *line),))
                    continue
                yield Explanation(move, "queen_takes_center_pawn_offering_bishop_recapture",
                                  ("If the queens trade over the pawn, a bishop can recapture in the center.",),
                                  lines=((move, reply, take),))


@rule(moves=moves_by(chess.BISHOP, capture=False, from_mask=CENTER))
def bishop_evades_pawn_against_rook(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        if not board.attackers_mask(not us, move.from_square) & board.pawns:
            continue
        rooks = context.child(move).attacks_mask(move.to_square) & board.pieces_mask(chess.ROOK, not us)
        if rooks and not context.captures_on_landing(move):
            yield Explanation(move, "chased_central_bishop_attacks_rook",
                              ("The bishop evades a pawn by attacking a rook.",),
                              bindings=(("rook", chess.lsb(rooks)),))


@rule(moves=moves_by(chess.ROOK, capture=False))
def rook_counters_on_bishop_rank(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        start, end = move.from_square, move.to_square
        ranks = chess.BB_RANKS[chess.square_rank(end)]
        attackers = board.attackers_mask(not us, start) & board.bishops
        child = context.child(move)
        if child.attacks_mask(end) & ranks & attackers and not context.captures_on_landing(move):
            yield Explanation(move, "rook_counterattacks_chasing_bishop",
                              ("The rook evades a bishop and attacks it across the rank.",),
                              lines=((move,),))
        targets = child.attacks_mask(end) & board.pieces_mask(chess.QUEEN, not us)
        if (targets & chess.BB_FILES[chess.square_file(end)]
                and board.attackers_mask(us, end) & board.bishops):
            yield Explanation(move, "rook_attacks_queen_under_bishop_cover",
                              ("The rook attacks a queen along the file from a bishop-protected square.",),
                              bindings=(("queen", chess.lsb(targets)),))


@rule(moves=moves_by(chess.PAWN, capture=False))
def pawn_protects_attacked_bishop(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        targets = chess.BB_PAWN_ATTACKS[us][move.to_square] & board.pieces_mask(chess.BISHOP, us)
        for bishop in chess.scan_forward(targets):
            if board.attackers_mask(not us, bishop) & board.rooks and not board.is_attacked_by(us, bishop):
                yield Explanation(move, "pawn_defends_loose_bishop_from_rook",
                                  ("A pawn advances to defend an exposed bishop against a rook.",),
                                  bindings=(("bishop", bishop),))


@rule(moves=moves_by(chess.QUEEN, capture=False))
def queen_penetrates_under_bishop_cover(context, moves):
    board = context.board
    us = board.turn
    seventh = chess.BB_RANK_7 if us else chess.BB_RANK_2
    for move in moves:
        end = move.to_square
        if not chess.BB_SQUARES[end] & seventh or not board.attackers_mask(us, end) & board.bishops:
            continue
        targets = context.child(move).attacks_mask(end) & board.pieces_mask(chess.BISHOP, not us)
        if targets and not context.captures_on_landing(move):
            yield Explanation(move, "queen_invades_seventh_attacking_bishop",
                              ("The queen invades the seventh under bishop cover and attacks an opposing bishop.",),
                              bindings=(("bishop", chess.lsb(targets)),))


@rule(moves=moves_by(chess.QUEEN, target=chess.QUEEN))
def queen_trade_creates_passer(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        for back in context.captures_on_landing(move):
            child = context.child(move)
            if child.piece_type_at(back.from_square) != chess.PAWN:
                continue
            after = play(child, back)
            file = chess.BB_FILES[chess.square_file(back.from_square)]
            for pawn in passed_pawns(after, us):
                if not file & chess.BB_SQUARES[pawn] or pawn in passed_pawns(board, us):
                    continue
                yield Explanation(move, "queen_trade_creates_passer",
                                  ("A pawn recapture after the queen trade leaves a friendly passed pawn on its old file.",),
                                  lines=((move, back),))
