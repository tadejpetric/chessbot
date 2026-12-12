"""Knight entries beside a corner rook and play along the open files."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import EDGE_FILES, moves_by
from ..registry import rule


@rule(moves=moves_by(chess.BISHOP, to_mask=EDGE_FILES, capture=False))
def chased_bishop_retreats_above_rook(context, moves):
    board = context.board
    us = board.turn
    second = chess.BB_RANK_2 if us else chess.BB_RANK_7
    for move in moves:
        start, end = move.from_square, move.to_square
        if not (chess.BB_SQUARES[end] & second and board.attackers_mask(not us, start) & board.knights):
            continue
        child = context.child(move)
        if not child.attackers_mask(us, end) & board.rooks & chess.BB_CORNERS or context.captures_on_landing(move):
            continue
        for reply in child.generate_legal_moves(from_mask=child.knights, to_mask=child.attacks_mask(end)):
            if (not child.is_capture(reply) and chess.BB_KNIGHT_ATTACKS[reply.to_square] & board.rooks & chess.BB_CORNERS
                    and play(child, reply).is_legal(chess.Move(end, reply.to_square))):
                yield Explanation(move, "chased_bishop_retreats_to_cover_knight_entry_by_corner_rook",
                                  ("The bishop evades a knight and covers a possible knight attack on its corner rook.",),
                                  lines=((move, reply, chess.Move(end, reply.to_square)),))


@rule(moves=moves_by(chess.KNIGHT))
def knight_invasion_with_edge_pawn(context, moves):
    board = context.board
    us = board.turn
    sixth = chess.BB_RANK_6 if us else chess.BB_RANK_3
    for move in moves:
        start, end = move.from_square, move.to_square
        if not chess.BB_SQUARES[end] & sixth:
            continue
        guards = board.attackers_mask(us, end)
        if not guards & board.pawns & EDGE_FILES:
            continue
        child = context.child(move)
        targets = chess.BB_KNIGHT_ATTACKS[end] & board.occupied_co[not us]
        if (targets & board.rooks & chess.BB_CORNERS and targets & board.knights
                and guards & board.knights & ~chess.BB_SQUARES[start]):
            for bishop in board.pieces(chess.BISHOP, us):
                uncovered = child.attacks_mask(bishop) & ~board.attacks_mask(bishop) & board.pieces_mask(chess.PAWN, not us)
                if uncovered:
                    yield Explanation(move, "knight_forks_corner_rook_and_knight_uncovering_bishop_attack",
                                      ("The knight forks a corner rook and knight, freeing a bishop attack on a pawn.",),
                                      bindings=(("bishop", bishop), ("pawn", chess.lsb(uncovered))))
        if board.piece_type_at(end) != chess.KNIGHT:
            continue
        for reply in context.captures_on_landing(move):
            if child.piece_type_at(reply.from_square) == chess.QUEEN:
                after = play(child, reply)
                for back in after.generate_legal_captures(from_mask=after.pawns & EDGE_FILES, to_mask=chess.BB_SQUARES[end]):
                    yield Explanation(move, "knight_takes_knight_with_edge_pawn_deterring_queen",
                                      ("The knight recaptures under edge-pawn cover. The queen cannot take without being lost.",),
                                      lines=((move, reply, back),))


@rule(moves=moves_by(chess.ROOK, from_mask=chess.BB_CORNERS, capture=False))
def corner_rook_escapes_knight(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        start, end = move.from_square, move.to_square
        if chess.square_distance(start, end) != 1 or context.captures_on_landing(move):
            continue
        child = context.child(move)
        if (board.attackers_mask(not us, start) & board.knights and child.attackers_mask(us, end) & board.queens
                and child.attacks_mask(end) & board.pieces_mask(chess.PAWN, us) & chess.BB_KING_ATTACKS[end]):
            yield Explanation(move, "corner_rook_escapes_knight_behind_pawn_under_queen_cover",
                              ("The rook steps out of the knight attack to a queen-guarded square behind a pawn.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.QUEEN, capture=False))
def queen_connects_minor_pieces(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        child = context.child(move)
        targets = child.attacks_mask(end)
        if context.captures_on_landing(move):
            continue
        if (chess.popcount(targets & board.pieces_mask(chess.KNIGHT, not us)) >= 2
                and child.attackers_mask(us, end) & board.knights):
            yield Explanation(move, "knight_backed_queen_attacks_both_knights",
                              ("The queen attacks both enemy knights from a knight-protected square.",),
                              lines=((move,),))
        if (chess.BB_SQUARES[move.from_square] & chess.BB_BACKRANKS
                and board.pieces_mask(chess.ROOK, not us) & chess.BB_FILES[chess.square_file(move.from_square)]
                and chess.square_file(end) != chess.square_file(move.from_square)
                and chess.popcount(targets & board.pieces_mask(chess.BISHOP, us)) >= 2
                and targets & board.pieces_mask(chess.KNIGHT, us)):
            yield Explanation(move, "queen_develops_guarding_both_bishops_and_knight",
                              ("The queen leaves the opposing rook's file to guard the bishop pair and a knight.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.KNIGHT, capture=False))
def knight_challenges_intruder_between_rooks(context, moves):
    board = context.board
    us = board.turn
    rooks = board.pieces_mask(chess.ROOK, us)
    if chess.popcount(rooks) < 2:
        return
    for move in moves:
        end = move.to_square
        targets = chess.BB_KNIGHT_ATTACKS[end]
        if (chess.popcount(targets & rooks) >= 2 and targets & board.pieces_mask(chess.KNIGHT, not us)
                and board.attackers_mask(us, end) & board.bishops):
            yield Explanation(move, "knight_challenges_intruder_guarding_both_rooks",
                              ("The knight challenges the opposing knight while guarding both rooks.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.BISHOP, capture=False))
def bishop_unmasks_rook_against_bishop(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        child = context.child(move)
        if not child.attacks_mask(move.to_square) & board.pieces_mask(chess.KNIGHT, not us):
            continue
        for rook in chess.scan_forward(board.attackers_mask(us, move.from_square) & board.rooks):
            attacked = child.attacks_mask(rook) & ~board.attacks_mask(rook) & board.pieces_mask(chess.BISHOP, not us)
            if attacked:
                yield Explanation(move, "bishop_attacks_knight_unmasking_rook_against_bishop",
                                  ("The bishop attacks a knight and uncovers the rook's attack on a bishop.",),
                                  bindings=(("rook", rook), ("bishop", chess.lsb(attacked))))
