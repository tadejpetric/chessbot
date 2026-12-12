"""Attacks down a half-open flank file and on the long diagonal beside it."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import CENTER, EDGE_FILES, moves_by
from ..registry import rule


@rule(moves=moves_by(chess.ROOK, from_mask=chess.BB_CORNERS, capture=False))
def attack_pawn_beside_corner_rook(context, moves):
    board = context.board
    us = board.turn
    seventh = chess.BB_RANK_7 if us else chess.BB_RANK_2
    for move in moves:
        start, end = move.from_square, move.to_square
        if chess.square_distance(start, end) != 1 or chess.square_file(start) == chess.square_file(end):
            continue
        targets = context.child(move).attacks_mask(end) & board.pieces_mask(chess.PAWN, not us) & seventh
        for pawn in chess.scan_forward(targets):
            if (chess.BB_KING_ATTACKS[pawn] & board.pieces_mask(chess.ROOK, not us) & chess.BB_CORNERS
                    and board.attackers_mask(not us, pawn) & board.bishops
                    and not context.captures_on_landing(move)):
                for queen in chess.scan_forward(board.pieces_mask(chess.QUEEN, us) & CENTER):
                    blockers = chess.between(queen, pawn) & board.occupied
                    if chess.popcount(blockers) == 1 and blockers & board.pieces_mask(chess.KNIGHT, not us):
                        yield Explanation(move, "corner_rook_targets_flank_pawn_on_queen_diagonal",
                                          ("The rook attacks a pawn beside the corner rook. A single knight"
                                           " blocks the central queen's line to the same pawn.",),
                                          bindings=(("pawn", pawn), ("knight", chess.lsb(blockers))), lines=((move,),))


@rule(moves=moves_by(chess.QUEEN, target=chess.PAWN))
def queen_takes_pawn_beside_corner_rook(context, moves):
    board = context.board
    us = board.turn
    corners = board.pieces_mask(chess.ROOK, not us) & chess.BB_CORNERS
    for move in moves:
        end = move.to_square
        attacked = context.child(move).attacks_mask(end) & corners & chess.BB_KING_ATTACKS[end]
        if attacked and not context.captures_on_landing(move):
            yield Explanation(move, "queen_takes_loose_pawn_attacking_corner_rook",
                              ("The queen wins a pawn with tempo on the corner rook.",),
                              bindings=(("rook", chess.lsb(attacked)),))


@rule(moves=moves_by(chess.KNIGHT, to_mask=EDGE_FILES, capture=False))
def knight_chases_bishop_exposing_diagonal(context, moves):
    board = context.board
    us = board.turn
    queens = board.pieces_mask(chess.QUEEN, not us) & CENTER
    for move in moves:
        end = move.to_square
        bishops = chess.BB_KNIGHT_ATTACKS[end] & board.pieces_mask(chess.BISHOP, not us)
        if not bishops or context.captures_on_landing(move):
            continue
        for queen in chess.scan_forward(queens):
            child = context.child(move)
            newly_exposed = child.attacks_mask(queen) & ~board.attacks_mask(queen) & board.pieces_mask(chess.PAWN, us)
            for pawn in chess.scan_forward(newly_exposed):
                if child.attackers_mask(us, pawn) & board.bishops & chess.BB_BACKRANKS:
                    yield Explanation(move, "edge_knight_chases_bishop_leaving_pawn_under_bishop_cover",
                                      ("The knight attacks a bishop. A home bishop guards the pawn now exposed to the queen.",),
                                      bindings=(("pawn", pawn), ("bishop", chess.lsb(bishops))))


@rule(moves=moves_by(chess.BISHOP, capture=False))
def retreat_with_two_pawn_recaptures(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        start, end = move.from_square, move.to_square
        attackers = board.attackers_mask(not us, start) & board.knights
        if not attackers or chess.popcount(board.attackers_mask(us, end) & board.pawns) < 2:
            continue
        for take in context.captures_on_landing(move):
            if not chess.BB_SQUARES[take.from_square] & attackers:
                continue
            after = play(context.child(move), take)
            backs = tuple(after.generate_legal_captures(from_mask=after.pawns, to_mask=chess.BB_SQUARES[end]))
            if len(backs) == 2:
                yield Explanation(move, "bishop_retreats_with_two_pawn_recaptures_against_chasing_knight",
                                  ("If the attacking knight follows the bishop and takes it, either pawn can recapture.",),
                                  lines=tuple((move, take, back) for back in backs))


@rule(moves=moves_by(chess.PAWN, target=chess.KNIGHT, from_mask=EDGE_FILES))
def outside_recapture_opens_rook_file(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        file = chess.BB_FILES[chess.square_file(move.from_square)]
        rooks = board.pieces_mask(chess.ROOK, us) & chess.BB_CORNERS & file
        for rook in chess.scan_forward(rooks):
            attacked = context.child(move).attacks_mask(rook) & file & board.pieces_mask(chess.PAWN, not us)
            if not attacked:
                continue
            for other in board.generate_legal_captures(from_mask=board.pawns & ~file, to_mask=chess.BB_SQUARES[move.to_square]):
                yield Explanation(move, "edge_pawn_takes_knight_opening_rook_attack_on_pawn",
                                  ("Both pawns can take the knight. The outside capture opens a rook attack on a pawn.",),
                                  lines=((move,), (other,)))


@rule(moves=moves_by(chess.BISHOP, from_mask=chess.BB_BACKRANKS, capture=False))
def bishop_develops_against_advanced_flank(context, moves):
    board = context.board
    us = board.turn
    queens = board.pieces_mask(chess.QUEEN, not us) & CENTER
    fourth = chess.BB_RANK_5 if us else chess.BB_RANK_4
    second = chess.BB_RANK_2 if us else chess.BB_RANK_7
    if not queens:
        return
    for move in moves:
        end = move.to_square
        if not chess.BB_SQUARES[end] & second or context.captures_on_landing(move):
            continue
        targets = context.child(move).attacks_mask(end) & board.pieces_mask(chess.PAWN, not us) & fourth
        for pawn in chess.scan_forward(targets & ~CENTER):
            for queen in chess.scan_forward(board.attackers_mask(not us, pawn) & queens):
                entries = context.child(move).attacks_mask(end) & ~board.occupied
                for entry in chess.scan_forward(entries & chess.BB_KING_ATTACKS[end]):
                    if chess.BB_SQUARES[entry] & board.attacks_mask(queen) & chess.BB_DIAG_ATTACKS[queen][0]:
                        yield Explanation(move, "bishop_develops_against_flank_pawn_with_route_to_queen",
                                          ("The bishop attacks a queen-guarded flank pawn and has a path"
                                           " to the central queen's diagonal.",),
                                          bindings=(("pawn", pawn), ("entry", entry)), lines=((move,),))


@rule(moves=moves_by(chess.BISHOP, capture=False))
def bishop_attacks_queen_in_front_of_knight(context, moves):
    board = context.board
    us = board.turn
    queens = board.pieces_mask(chess.QUEEN, not us)
    knights = board.pieces_mask(chess.KNIGHT, not us)
    if not queens or not knights:
        return
    for move in moves:
        end = move.to_square
        if not board.attackers_mask(us, end) & board.pawns:
            continue
        for queen in chess.scan_forward(context.child(move).attacks_mask(end) & queens):
            for knight in chess.scan_forward(knights):
                if chess.between(end, knight) & board.occupied == chess.BB_SQUARES[queen]:
                    yield Explanation(move, "pawn_backed_bishop_skewers_queen_and_knight",
                                      ("The pawn-backed bishop attacks the queen with a knight behind it.",),
                                      bindings=(("queen", queen), ("knight", knight)), lines=((move,),))


@rule(moves=moves_by(chess.KNIGHT, to_mask=EDGE_FILES, capture=False))
def knight_chases_bishop_beside_queen(context, moves):
    board = context.board
    us = board.turn
    for queen in chess.scan_forward(board.pieces_mask(chess.QUEEN, not us) & CENTER):
        guarded = board.attacks_mask(queen) & chess.BB_RANKS[chess.square_rank(queen)] & board.occupied_co[not us]
        for pawn in chess.scan_forward(guarded & board.pawns):
            if not board.attackers_mask(us, pawn) & board.bishops:
                continue
            for move in moves:
                bishops = chess.BB_KNIGHT_ATTACKS[move.to_square] & guarded & board.bishops
                if bishops and not context.captures_on_landing(move):
                    yield Explanation(move, "knight_chases_bishop_sharing_queen_guard_with_attacked_pawn",
                                      ("The knight attacks a bishop guarded by the same queen as a pawn under bishop attack.",),
                                      bindings=(("queen", queen), ("bishop", chess.lsb(bishops)), ("pawn", pawn)))
