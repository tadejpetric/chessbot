"""Attacks along the central files and the diagonals crossing them."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import CENTER, moves_by
from ..registry import rule


@rule(moves=moves_by(chess.QUEEN, capture=False, check=True))
def queen_checks_and_attacks_corner_rook(context, moves):
    board = context.board
    rooks = board.pieces_mask(chess.ROOK, not board.turn) & chess.BB_CORNERS
    for move in moves:
        targets = context.child(move).attacks_mask(move.to_square) & rooks
        if targets and not context.captures_on_landing(move):
            yield Explanation(move, "queen_checks_forking_corner_rook",
                              ("The queen checks and attacks a corner rook.",),
                              bindings=(("rook", chess.lsb(targets)),))


@rule(moves=moves_by(chess.BISHOP, from_mask=chess.BB_BACKRANKS, capture=False))
def bishop_develops_against_edge_pawn(context, moves):
    board = context.board
    us = board.turn
    enemy = board.pieces_mask(chess.PAWN, not us) & (chess.BB_FILE_A | chess.BB_FILE_H)
    for move in moves:
        targets = context.child(move).attacks_mask(move.to_square) & enemy
        rooks = list(board.pieces(chess.ROOK, us))
        if (targets and context.child(move).attacks_mask(move.to_square) & CENTER
                and not context.captures_on_landing(move) and len(rooks) == 2 and chess.between(*rooks) & chess.BB_SQUARES[move.from_square]
                and context.child(move).attacks_mask(rooks[0]) & chess.BB_SQUARES[rooks[1]]):
            yield Explanation(move, "bishop_connects_rooks_attacking_edge_pawn",
                              ("The bishop connects the rooks and attacks an edge pawn.",),
                              bindings=(("pawn", chess.lsb(targets)),))


@rule(moves=moves_by(chess.PAWN, from_mask=CENTER, target=chess.PAWN))
def pawn_tempo_opens_center(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        bishops = chess.BB_PAWN_ATTACKS[us][move.to_square] & board.pieces_mask(chess.BISHOP, not us)
        if (bishops and not chess.BB_SQUARES[move.to_square] & CENTER
                and board.attackers_mask(us, move.from_square) & board.knights):
            yield Explanation(move, "center_pawn_opens_knight_post_attacking_bishop",
                              ("The pawn takes with tempo on a bishop, vacating a central square for a knight.",),
                              bindings=(("post", move.from_square), ("bishop", chess.lsb(bishops))))


@rule(moves=moves_by(chess.QUEEN, capture=False))
def queen_joins_rook_behind_bishop(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        file = chess.BB_FILES[chess.square_file(end)]
        if file & board.pawns or not file & (chess.BB_FILE_D | chess.BB_FILE_E):
            continue
        child = context.child(move)
        rooks = child.attackers_mask(us, end) & file & board.rooks
        bishops = child.attacks_mask(end) & board.pieces_mask(chess.BISHOP, us)
        if (rooks & chess.BB_BACKRANKS and bishops and chess.square_rank(move.from_square) == chess.square_rank(end)
                and not context.captures_on_landing(move)):
            yield Explanation(move, "queen_joins_rook_on_open_file_guarding_bishop",
                              ("The queen joins a rook on an open central file and protects a bishop.",),
                              bindings=(("rook", chess.lsb(rooks)), ("bishop", chess.lsb(bishops))))


@rule(moves=moves_by(chess.KNIGHT, target=chess.PAWN, to_mask=CENTER))
def knight_capture_with_rook_recapture(context, moves):
    for move in moves:
        child = context.child(move)
        for reply in context.captures_on_landing(move):
            if child.piece_type_at(reply.from_square) != chess.KNIGHT:
                continue
            after = play(child, reply)
            for take in after.generate_legal_captures(from_mask=after.rooks, to_mask=chess.BB_SQUARES[move.to_square]):
                yield Explanation(move, "knight_takes_center_pawn_with_rook_recapture",
                                  ("A knight takes a central pawn with a rook ready to recapture an opposing knight.",),
                                  lines=((move, reply, take),))
