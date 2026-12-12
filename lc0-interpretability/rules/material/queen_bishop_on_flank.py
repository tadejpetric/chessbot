"""A bishop and queen targeting a blocked b-pawn and its defenders."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import moves_by
from ..registry import rule


@rule(moves=moves_by(chess.BISHOP, to_mask=chess.BB_FILE_D, capture=False))
def bishop_from_wing_to_d_file(context, moves):
    board = context.board
    us = board.turn
    third = chess.BB_RANK_3 if us else chess.BB_RANK_6
    guards = board.pieces_mask(chess.QUEEN, us) & chess.BB_FILE_D
    rooks = board.pieces_mask(chess.ROOK, us) & chess.BB_FILE_B
    if not guards or not rooks:
        return
    for move in moves:
        end = move.to_square
        if not (chess.BB_SQUARES[end] & third and board.attackers_mask(us, end) & guards):
            continue
        child = context.child(move)
        targets = child.attacks_mask(end)
        pawns = targets & board.pieces_mask(chess.PAWN, not us) & chess.BB_FILE_G
        if pawns and targets & rooks and not exchange_on(child, end)[0]:
            yield Explanation(move, "queen_backed_bishop_links_b_file_rook_to_attack_on_g_pawn",
                              ("The bishop moves under queen cover, defending the b-file rook"
                               " and attacking the opposing g-pawn.",),
                              bindings=(("pawn", chess.lsb(pawns)), ("rook", chess.lsb(targets & rooks))),
                              lines=((move,),))


@rule(moves=moves_by(chess.PAWN, from_mask=chess.BB_FILE_G, capture=False))
def g_file_break_against_f_pawn(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        if not chess.BB_SQUARES[end] & (chess.BB_RANK_4 if us else chess.BB_RANK_5):
            continue
        if not board.pieces_mask(chess.QUEEN, us) or not board.pieces_mask(chess.QUEEN, not us):
            continue
        for take in context.captures_on_landing(move):
            if not chess.BB_SQUARES[take.from_square] & board.pawns & chess.BB_FILE_F:
                continue
            after = play(context.child(move), take)
            for back in after.generate_legal_captures(from_mask=after.bishops, to_mask=chess.BB_SQUARES[end]):
                if not exchange_on(play(after, back), end)[0]:
                    yield Explanation(move, "g_pawn_challenges_f_pawn_with_safe_bishop_recapture",
                                      ("The g-pawn challenges the f-pawn with a bishop ready"
                                       " to recapture on the g-file.",), lines=((move, take, back),))


@rule(moves=moves_by(chess.QUEEN, from_mask=chess.BB_FILE_A, to_mask=chess.BB_FILE_A, capture=False))
def queen_flanks_bishop_and_b_pawn(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        targets = context.child(move).attacks_mask(end) & board.occupied_co[not us]
        bishops = targets & board.bishops & chess.BB_RANKS[chess.square_rank(end)]
        pawns = targets & board.pawns & chess.BB_FILE_B
        if bishops and pawns and not context.captures_on_landing(move):
            yield Explanation(move, "queen_invades_a_file_attacking_bishop_and_b_pawn",
                              ("The queen enters on the a-file, attacking both the b-pawn"
                               " and the bishop on the same rank as the queen.",),
                              bindings=(("bishop", chess.lsb(bishops)), ("pawn", chess.lsb(pawns))), lines=((move,),))


@rule(moves=moves_by(chess.BISHOP, target=chess.PAWN, to_mask=chess.BB_FILE_B))
def bishop_takes_b_pawn_to_escape_queen(context, moves):
    board = context.board
    for move in moves:
        if (board.attackers_mask(not board.turn, move.from_square) & board.queens
                and not context.captures_on_landing(move)):
            yield Explanation(move, "bishop_escapes_queen_by_winning_b_pawn",
                              ("The bishop escapes the queen and takes an undefended b-pawn.",), lines=((move,),))


@rule(moves=moves_by(chess.BISHOP, capture=True, to_mask=chess.BB_FILE_B))
def take_with_bishop_between_queens(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        child = context.child(move)
        queens = child.attacks_mask(end) & board.pieces_mask(chess.QUEEN, not us)
        cover = child.attackers_mask(us, end) & board.queens
        if not queens or not cover or exchange_on(child, end)[0]:
            continue
        lines = []
        for take in context.captures_on_landing(move):
            after = play(child, take)
            gain, rest = exchange_on(after, end)
            if gain < 3 or not rest:
                break
            lines.append((move, take, *rest))
        else:
            if lines:
                yield Explanation(move, "queen_backed_bishop_takes_on_b_file_with_tempo_against_queen",
                                  ("A queen-backed bishop capture attacks the opposing queen."
                                   " Each direct capture of the bishop allows at least a minor piece"
                                   " of material to be recovered on the same square.",), lines=tuple(lines))


@rule(moves=moves_by(chess.ROOK, target=chess.ROOK))
def rook_exchange_between_bishop_and_queen(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        if not board.attackers_mask(us, end) & board.queens:
            continue
        for take in context.captures_on_landing(move):
            if board.piece_type_at(take.from_square) != chess.BISHOP:
                continue
            after = play(context.child(move), take)
            targets = after.attacks_mask(end) & board.pieces_mask(chess.QUEEN, us)
            if targets and after.attackers_mask(not us, end) & board.queens:
                yield Explanation(move, "rook_exchange_allows_bishop_recapture_between_queens",
                                  ("Taking the rook trades rooks even if the bishop recaptures"
                                   " with an attack on the queen. The opposing queen covers that bishop.",),
                                  lines=((move, take),))
