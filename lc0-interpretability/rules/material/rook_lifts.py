"""Access to an exposed queen through a half-open rook file."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import moves_by
from ..registry import rule


@rule(moves=moves_by(chess.ROOK, capture=False, to_mask=chess.BB_BACKRANKS))
def rook_seeks_queen_on_half_open_file(context, moves):
    board = context.board
    us = board.turn
    queens = board.pieces_mask(chess.QUEEN, not us)
    if not queens:
        return
    for move in moves:
        start, end = move.from_square, move.to_square
        file = chess.BB_FILES[chess.square_file(end)]
        if (chess.square_distance(start, end) != 1 or board.pieces_mask(chess.PAWN, us) & file
                or not board.pieces_mask(chess.PAWN, not us) & file
                or context.captures_on_landing(move)):
            continue
        child = context.child(move)
        for queen in chess.scan_forward(queens):
            rank = chess.BB_RANKS[chess.square_rank(queen)]
            lift = child.attacks_mask(end) & file & rank & ~child.occupied
            if not lift:
                continue
            entry = chess.lsb(lift)
            if (chess.between(queen, entry) & child.occupied
                    or child.attackers_mask(not us, entry) & child.pawns):
                continue
            if board.attacks_mask(queen) & chess.BB_SQUARES[start]:
                yield Explanation(move, "rook_escapes_queen_with_lift",
                                  ("The rook steps out of the queen's attack while preparing to attack her.",),
                                  bindings=(("queen", queen), ("entry", entry)))
            yield Explanation(move, "rook_prepares_lift_against_queen",
                              ("The rook steps onto a half-open file with a clear route to attack the queen from the side.",),
                              bindings=(("entry", entry), ("queen", queen)), lines=((move,),))


@rule(moves=moves_by(chess.ROOK, capture=False))
def rook_leaves_bishop_attack_for_center(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        if not board.attackers_mask(not us, move.from_square) & board.bishops:
            continue
        file = chess.BB_FILES[chess.square_file(move.to_square)]
        if (file & board.pieces_mask(chess.PAWN, us) and file & (chess.BB_FILE_D | chess.BB_FILE_E)
                and not context.captures_on_landing(move)):
            yield Explanation(move, "rook_evades_bishop_to_back_center_pawn",
                              ("The rook escapes a bishop attack and backs its central pawn.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.ROOK, capture=False, to_mask=chess.BB_FILE_A | chess.BB_FILE_H))
def rook_attacks_queen_in_front_of_own_pawn(context, moves):
    board = context.board
    us = board.turn
    third = chess.BB_RANK_3 if us else chess.BB_RANK_6
    for move in moves:
        end = move.to_square
        if not chess.BB_SQUARES[end] & third or not context.child(move).attackers_mask(us, end) & board.queens:
            continue
        file = chess.BB_FILES[chess.square_file(end)]
        child = context.child(move)
        targets = child.attacks_mask(end) & file
        if not (targets & board.pieces_mask(chess.QUEEN, not us) and targets & board.pieces_mask(chess.PAWN, us)):
            continue
        for take in context.captures_on_landing(move):
            if board.piece_type_at(take.from_square) == chess.QUEEN:
                after = play(child, take)
                for back in after.generate_legal_captures(from_mask=after.queens, to_mask=chess.BB_SQUARES[end]):
                    yield Explanation(move, "rook_swings_in_front_of_edge_pawn_attacking_queen_under_queen_cover",
                                      ("The rook swings to the wing, attacking the queen and defending the edge pawn."
                                       " The friendly queen can recapture.",), lines=((move, take, back),))


@rule(moves=moves_by(chess.ROOK, from_mask=chess.BB_CORNERS, capture=False, to_mask=chess.BB_BACKRANKS))
def corner_rook_prepares_invasion(context, moves):
    board = context.board
    us = board.turn
    seventh = chess.BB_RANK_7 if us else chess.BB_RANK_2
    pawns = board.pieces_mask(chess.PAWN, not us) & seventh
    if chess.popcount(pawns) < 3:
        return
    for move in moves:
        end = move.to_square
        child = context.child(move)
        for pawn in chess.scan_forward(child.attacks_mask(end) & pawns):
            if child.is_attacked_by(not us, pawn) or context.captures_on_landing(move):
                continue
            # Check both directions on the seventh. A nearer piece can
            # screen either of the remaining pawns.
            ready = play(child, chess.Move.null())
            take = chess.Move(end, pawn)
            if not ready.is_legal(take):
                continue
            after = play(ready, take)
            if chess.popcount(after.attacks_mask(pawn) & pawns) == 2:
                yield Explanation(move, "corner_rook_aims_at_loose_pawn_between_two_seventh_rank_targets",
                                  ("A loose pawn offers the corner rook entry between two further pawns on the seventh rank.",),
                                  bindings=(("pawn", pawn),))


@rule(moves=moves_by(chess.QUEEN, capture=False))
def evade_rook_covering_seventh(context, moves):
    board = context.board
    us = board.turn
    home = chess.BB_RANK_2 if us else chess.BB_RANK_7
    enemy = chess.BB_RANK_7 if us else chess.BB_RANK_2
    king = board.king(not us)
    if king is None:
        return
    for move in moves:
        start, end = move.from_square, move.to_square
        rooks = board.attackers_mask(not us, start) & board.rooks
        if not rooks or not chess.BB_SQUARES[end] & home or context.captures_on_landing(move):
            continue
        targets = context.child(move).attacks_mask(end)
        shelter = targets & board.pieces_mask(chess.PAWN, not us) & enemy & chess.BB_KING_ATTACKS[king]
        if not shelter:
            continue
        for pawn in chess.scan_forward(targets & board.pieces_mask(chess.PAWN, us) & home):
            if board.attackers_mask(not us, pawn) & rooks:
                yield Explanation(move, "queen_evades_rook_guarding_its_pawn_target_and_aiming_at_shelter",
                                  ("The queen escapes the rook, covers its target and attacks a pawn beside the opposing king.",),
                                  bindings=(("pawn", pawn), ("shelter", chess.lsb(shelter))))


@rule(moves=moves_by(chess.PAWN, capture=False))
def pawn_duo_with_advanced_rook(context, moves):
    board = context.board
    us = board.turn
    fifth = chess.BB_RANK_5 if us else chess.BB_RANK_4
    rooks = board.pieces_mask(chess.ROOK, us) & fifth
    if not rooks:
        return
    for move in moves:
        end = move.to_square
        bishops = board.attackers_mask(us, end) & board.bishops
        rank = chess.BB_RANKS[chess.square_rank(end)]
        adjacent = chess.BB_KING_ATTACKS[end] & rank & board.pieces_mask(chess.PAWN, us)
        if bishops and adjacent and rank & (chess.BB_RANK_4 | chess.BB_RANK_5) and not exchange_on(context.child(move), end)[0]:
            yield Explanation(move, "bishop_supports_pawn_duo_with_rook_on_fifth",
                              ("With the rook on the fifth rank a bishop supports the advance beside a friendly pawn.",),
                              bindings=(("rook", chess.lsb(rooks)), ("bishop", chess.lsb(bishops)),
                                        ("pawn", chess.lsb(adjacent))))


@rule(moves=moves_by(chess.QUEEN, capture=False, from_mask=chess.BB_BACKRANKS))
def queen_connects_rook_and_pawn_chain(context, moves):
    board = context.board
    us = board.turn
    fifth = chess.BB_RANK_5 if us else chess.BB_RANK_4
    rooks = board.pieces_mask(chess.ROOK, us) & fifth
    if not rooks:
        return
    for move in moves:
        end = move.to_square
        targets = context.child(move).attacks_mask(end)
        if not targets & rooks or context.captures_on_landing(move):
            continue
        enemy = targets & board.pieces_mask(chess.PAWN, not us)
        if not enemy:
            continue
        pawns = targets & board.pieces_mask(chess.PAWN, us)
        for base in chess.scan_forward(pawns):
            if chess.BB_PAWN_ATTACKS[us][base] & pawns:
                yield Explanation(move, "queen_covers_fifth_rank_rook_and_both_pawns_in_chain",
                                  ("The queen attacks a pawn while defending the advanced rook and both pawns in the chain.",),
                                  bindings=(("rook", chess.lsb(targets & rooks)), ("base", base),
                                            ("target", chess.lsb(enemy))))


@rule(moves=moves_by(chess.ROOK, capture=False))
def pawn_supported_queen_attack(context, moves):
    board = context.board
    us = board.turn
    queens = board.pieces_mask(chess.QUEEN, not us)
    for move in moves:
        end = move.to_square
        if not board.attackers_mask(us, end) & board.pawns:
            continue
        child = context.child(move)
        targets = child.attacks_mask(end) & queens & ~board.attacks_mask(move.from_square)
        if not targets or exchange_on(child, end)[0]:
            continue
        for take in child.generate_legal_captures(from_mask=targets, to_mask=chess.BB_SQUARES[end]):
            after = play(child, take)
            for back in after.generate_legal_captures(from_mask=after.pawns, to_mask=chess.BB_SQUARES[end]):
                yield Explanation(move, "rook_attacks_queen_with_pawn_recapture",
                                  ("The rook attacks the queen from a square where a pawn can retake.",),
                                  lines=((move, take, back),))
