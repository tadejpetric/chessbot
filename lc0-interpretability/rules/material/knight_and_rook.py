"""Chases, forks and counterattacks around a rook on a central file."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import CENTER, EDGE_FILES, moves_by
from ..registry import rule


@rule(moves=moves_by(chess.KNIGHT, to_mask=EDGE_FILES, capture=False))
def knight_finds_edge_shelter(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        start, end = move.from_square, move.to_square
        attackers = board.attackers_mask(not us, start)
        if not attackers or not board.attackers_mask(us, end) & board.pawns or context.captures_on_landing(move):
            continue
        if attackers & board.pawns:
            block = chess.BB_SQUARES[end + (8 if us else -8)] if 8 <= end < 56 else 0
            if block & board.pieces_mask(chess.PAWN, not us):
                yield Explanation(move, "knight_evades_pawn_by_blockading_edge_pawn",
                                  ("A pawn-backed knight retreat blocks the advance of the neighboring edge pawn.",),
                                  lines=((move,),))
        if attackers & board.rooks and chess.BB_KNIGHT_ATTACKS[end] & attackers & board.bishops:
            yield Explanation(move, "knight_escapes_rook_and_bishop_with_counterattack",
                              ("The knight leaves a double attack and attacks the bishop from a pawn-protected square.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.QUEEN, capture=False))
def queen_joins_bishop_attack_on_knight(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        file = chess.BB_FILES[chess.square_file(end)]
        advanced = chess.BB_RANK_4 if us else chess.BB_RANK_5
        targets = context.child(move).attacks_mask(end) & board.pieces_mask(chess.KNIGHT, not us) & file & advanced
        for knight in chess.scan_forward(targets):
            if (chess.square_distance(knight, end) == 1 and board.attackers_mask(us, knight) & board.bishops
                    and not context.captures_on_landing(move)):
                yield Explanation(move, "queen_joins_bishop_against_knight_from_adjacent_file_square",
                                  ("The queen joins a bishop in attacking an advanced knight from the knight's own file.",),
                                  bindings=(("knight", knight),))


@rule(moves=moves_by(chess.BISHOP, target=chess.PAWN, to_mask=CENTER))
def bishop_recovers_center_pawn_with_rook(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        support = board.attackers_mask(us, move.to_square)
        if support & board.queens and support & board.rooks and support & board.knights:
            child = context.child(move)
            for take in context.captures_on_landing(move):
                if child.piece_type_at(take.from_square) == chess.KNIGHT:
                    after = play(child, take)
                    for back in after.generate_legal_captures(from_mask=after.rooks, to_mask=chess.BB_SQUARES[move.to_square]):
                        yield Explanation(move, "bishop_takes_center_pawn_with_rook_replacement",
                                              ("The bishop captures a central pawn. If a knight takes, a rook can replace it under queen and knight cover.",),
                                              lines=((move, take, back),))


@rule(moves=moves_by(chess.KNIGHT, from_mask=EDGE_FILES, capture=False))
def knight_fork_from_edge(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        targets = chess.BB_KNIGHT_ATTACKS[end] & board.occupied_co[not us]
        if targets & board.rooks and targets & board.pawns & CENTER:
            yield Explanation(move, "edge_knight_forks_rook_and_center_pawn",
                              ("The knight comes off the edge to fork a rook and central pawn.",),
                              bindings=(("rook", chess.lsb(targets & board.rooks)), ("pawn", chess.lsb(targets & board.pawns & CENTER))))
        if targets & board.queens and not context.captures_on_landing(move):
            yield Explanation(move, "edge_knight_returns_with_tempo_on_queen",
                              ("The knight returns from the rim with a safe attack on the queen.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.ROOK, target=chess.KNIGHT, to_mask=CENTER))
def rook_takes_beside_queen(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        support = board.attackers_mask(us, end)
        attacked = context.child(move).attacks_mask(end) & board.pieces_mask(chess.QUEEN, not us)
        if support & board.queens and support & board.knights and attacked:
            yield Explanation(move, "rook_takes_knight_attacking_queen_under_double_cover",
                              ("The rook takes a knight and attacks the opposing queen with queen and knight support.",),
                              bindings=(("queen", chess.lsb(attacked)),))


@rule(moves=moves_by(chess.QUEEN, capture=False))
def queen_escapes_rook_hitting_knight_and_pawn(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        if not board.attackers_mask(not us, move.from_square) & board.rooks or context.captures_on_landing(move):
            continue
        targets = context.child(move).attacks_mask(move.to_square) & board.occupied_co[not us]
        if targets & board.knights and targets & board.pawns & CENTER:
            yield Explanation(move, "queen_escapes_rook_pressing_knight_and_center_pawn",
                              ("The queen escapes a rook with attacks on a knight and a central pawn.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.PAWN, from_mask=chess.BB_FILE_F, capture=False))
def reinforce_center_with_rook_pawn(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        if not board.attackers_mask(us, move.from_square) & board.rooks & chess.BB_FILE_F:
            continue
        targets = chess.BB_PAWN_ATTACKS[us][end]
        if (targets & CENTER & board.pieces_mask(chess.PAWN, us)
                and targets & chess.BB_FILE_G & board.pieces_mask(chess.PAWN, not us)):
            yield Explanation(move, "rook_backed_f_pawn_backs_center_and_challenges_g_pawn",
                              ("The f-pawn reinforces the center and challenges the advanced g-pawn with a rook behind it.",),
                              lines=((move,),))
