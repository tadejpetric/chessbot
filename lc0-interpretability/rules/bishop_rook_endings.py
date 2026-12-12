"""King activity and long diagonals with a rook and bishop on each side."""

import chess

from .core import Explanation
from .endgame import distance_to_center
from .geometry import play
from .queries import CENTER, EDGE_FILES, moves_by, passed_pawns
from .registry import rule


def rook_and_bishop(context):
    board = context.board
    return (not (board.queens or board.knights)
            and all(board.pieces_mask(piece, side).bit_count() == 1
                    for side in chess.COLORS for piece in (chess.ROOK, chess.BISHOP)))


def relative_rank(square, color):
    rank = chess.square_rank(square)
    return 1 + rank if color else 8 - rank


@rule(when=rook_and_bishop)
def active_kings(context):
    board = context.board
    us = board.turn
    own = board.pieces_mask(chess.PAWN, us)
    enemy = board.pieces_mask(chess.PAWN, not us)
    rook = chess.lsb(board.pieces_mask(chess.ROOK, not us))
    for move in context.query(moves_by(chess.KING, capture=False)):
        start, end = move.from_square, move.to_square
        old, new = relative_rank(start, us), relative_rank(end, us)
        cover = chess.BB_KING_ATTACKS[end]
        if old == new == 1 and distance_to_center(end) < distance_to_center(start):
            yield Explanation(move, "king_centralizes_on_back_rank_with_rook_and_bishop",
                              ("The king moves toward the center along the back rank.",))
        if old == 1 and new == 2:
            if ((cover & own).bit_count() >= 2 and chess.BB_SQUARES[end] & (chess.BB_FILE_D | chess.BB_FILE_E)
                    and board.pieces_mask(chess.ROOK, us) & (chess.BB_RANK_7 if us else chess.BB_RANK_2)):
                yield Explanation(move, "king_leaves_back_rank_to_guard_two_pawns",
                                  ("With the rook on the seventh, the king steps forward to guard two pawns.",))
            threatened = board.attacks_mask(rook) & own & cover
            if (threatened and chess.square_file(start) == chess.square_file(end)
                    and relative_rank(rook, us) == 2):
                yield Explanation(move, "king_steps_up_beside_pawn_under_rook_attack",
                                  ("The king joins the defense of a pawn attacked along the second rank.",),
                                  bindings=(("pawn", chess.lsb(threatened)),))
        if new > old and cover & chess.BB_SQUARES[rook] and cover & own:
            yield Explanation(move, "king_approaches_invading_rook_while_guarding_pawn",
                              ("The king approaches the invading rook and guards a pawn.",),
                              bindings=(("rook", rook),))
        if (new == 4 and old == 3 and cover & enemy and not cover & CENTER & enemy
                and chess.square_file(end) == chess.square_file(board.king(not us))
                and chess.square_distance(end, board.king(not us)) == 2):
            yield Explanation(move, "king_opposes_enemy_king_and_attacks_flank_pawn",
                              ("The king steps up opposite its counterpart and attacks a flank pawn.",),
                              bindings=(("pawn", chess.lsb(cover & enemy)),))
        if board.is_check() and new > old and cover & enemy & CENTER and cover & own:
            yield Explanation(move, "king_escapes_check_attacking_center_pawn_and_guarding_own",
                              ("The king escapes forward to attack a central pawn while protecting one of its own.",))


@rule(when=rook_and_bishop)
def rook_activity(context):
    board = context.board
    us = board.turn
    enemy = board.occupied_co[not us]
    for move in context.query(moves_by(chess.ROOK, capture=False)):
        end = move.to_square
        child = context.child(move)
        targets = child.attacks_mask(end) & enemy
        if (move in context.checking_moves and relative_rank(end, us) == 1
                and chess.square_file(end) == chess.square_file(board.king(not us))
                and not context.captures_on_landing(move) and targets & board.kings):
            yield Explanation(move, "rook_checks_down_free_file_from_back_rank",
                              ("The rook steps onto the open file with check and cannot be taken.",))
        if chess.BB_SQUARES[end] & CENTER:
            if (targets & board.pawns and targets & board.bishops
                    and board.attackers_mask(us, end) & board.pawns):
                yield Explanation(move, "rook_forks_bishop_and_pawn_from_pawn_cover",
                                  ("The rook attacks a bishop and a pawn from a pawn-guarded central square.",),
                                  bindings=(("bishop", chess.lsb(targets & board.bishops)),))
            for take in context.captures_on_landing(move):
                if (board.piece_type_at(take.from_square) != chess.ROOK
                        or chess.square_file(take.from_square) != chess.square_file(end)):
                    continue
                after = play(child, take)
                for back in after.generate_legal_captures(from_mask=after.bishops, to_mask=chess.BB_SQUARES[end]):
                    yield Explanation(move, "rook_offers_central_exchange_with_bishop_recapture",
                                      ("The rook contests the center. A rook exchange activates the bishop.",),
                                      lines=((move, take, back),))
        if (move in context.checking_moves and relative_rank(end, us) == 7
                and targets & board.pawns & EDGE_FILES and not context.captures_on_landing(move)):
            yield Explanation(move, "rook_checks_on_seventh_attacking_edge_pawn",
                              ("The rook checks along the seventh rank and attacks an edge pawn.",),
                              lines=((move,),))


@rule(when=rook_and_bishop)
def bishop_activity(context):
    board = context.board
    us = board.turn
    own = board.occupied_co[us]
    enemy = board.occupied_co[not us]
    king = board.king(not us)
    rook = chess.lsb(board.rooks & own)
    for move in context.query(moves_by(chess.BISHOP, capture=False)):
        start, end = move.from_square, move.to_square
        if context.captures_on_landing(move):
            continue
        child = context.child(move)
        targets = child.attacks_mask(end)
        rank = relative_rank(end, us)
        if rank == 6 and relative_rank(king, us) == 8:
            if (targets & chess.BB_KING_ATTACKS[king] and targets & chess.BB_BACKRANKS & EDGE_FILES
                    and targets & chess.BB_BACKRANKS & (chess.BB_FILE_D | chess.BB_FILE_E)):
                yield Explanation(move, "bishop_restricts_back_rank_king_from_sixth",
                                  ("The bishop controls a king flight and two entry squares on the back rank.",))
        if (rank == 5 and relative_rank(king, us) == 7 and board.attackers_mask(us, end) & board.pawns
                and relative_rank(start, us) == 6
                and targets & chess.BB_BACKRANKS and targets & chess.BB_SQUARES[start]):
            yield Explanation(move, "bishop_retreats_to_pawn_cover_keeping_back_rank_diagonal",
                              ("A short retreat puts the bishop under pawn protection on the same long diagonal.",))
        if (rank == 8 and chess.square_distance(start, king) == 1 and targets & enemy & board.pawns):
            yield Explanation(move, "bishop_evades_king_on_back_rank_attacking_pawn",
                              ("The bishop evades the king by attacking a pawn from behind.",),
                              bindings=(("pawn", chess.lsb(targets & enemy & board.pawns)),))
        if (rank == 3 and chess.BB_SQUARES[end] & EDGE_FILES and move in context.checking_moves
                and relative_rank(rook, us) == 5 and targets & child.attacks_mask(rook)):
            yield Explanation(move, "bishop_checks_along_diagonal_crossing_rook_on_fifth",
                              ("The bishop checks on a diagonal that crosses the rook's line of control.",),
                              bindings=(("rook", rook),), lines=((move,),))
        if (rank == 2 and chess.BB_SQUARES[start] & EDGE_FILES and relative_rank(rook, us) == 7
                and targets & CENTER):
            if (targets & board.pawns & enemy & CENTER or targets & chess.BB_KING_ATTACKS[king]
                    or targets & chess.BB_SQUARES[king]):
                yield Explanation(move, "edge_bishop_returns_to_long_diagonal_with_rook_on_seventh",
                                  ("With the rook on the seventh, the bishop returns to the long diagonal"
                                   " toward the enemy king or a central pawn.",), lines=((move,),))
        if (rank == 7 and relative_rank(rook, us) == 7 and board.attacks_mask(rook) & chess.BB_SQUARES[end]
                and targets & board.pawns & enemy & EDGE_FILES and targets & chess.BB_BACKRANKS):
            yield Explanation(move, "bishop_joins_rook_on_seventh_aiming_at_edge_pawn",
                              ("The bishop joins the rook on the seventh and targets an edge pawn.",))
        if (rank < relative_rank(start, us) and chess.BB_SQUARES[start] & EDGE_FILES
                and targets & board.pawns & enemy):
            for pawn in chess.scan_forward(targets & board.pawns & enemy):
                if relative_rank(pawn, us) == 7 and not child.is_attacked_by(not us, pawn):
                    yield Explanation(move, "edge_bishop_reaches_unguarded_pawn_on_seventh",
                                      ("The bishop retreats from the rim to attack an unguarded pawn on the seventh.",),
                                      bindings=(("pawn", pawn),))


@rule(when=rook_and_bishop)
def pawn_breaks(context):
    board = context.board
    us = board.turn
    own = board.pieces_mask(chess.PAWN, us)
    enemy = board.pieces_mask(chess.PAWN, not us)
    for move in context.query(moves_by(chess.PAWN, capture=False)):
        start, end = move.from_square, move.to_square
        targets = chess.BB_PAWN_ATTACKS[us][end] & enemy
        supported = board.attackers_mask(us, end) & own
        if abs(end - start) == 16 and supported:
            under_attack = board.attackers_mask(not us, start) & board.rooks
            blockade = chess.BB_SQUARES[end + (8 if us else -8)] & enemy
            interposes = board.checkers_mask() & board.bishops
            escapes = under_attack and not board.attackers_mask(us, start) & board.rooks
            if blockade and (interposes or escapes):
                yield Explanation(move, "guarded_double_push_blockades_pawn_under_pressure",
                                  ("A pawn under rook attack or interposing against a bishop check"
                                   " advances to a protected blockade.",),
                                  lines=((move,),))
        if (chess.BB_SQUARES[end] & CENTER and chess.BB_KING_ATTACKS[board.king(us)] & chess.BB_SQUARES[end]
                and chess.BB_KING_ATTACKS[end] & chess.BB_RANKS[chess.square_rank(end)] & own
                and board.pieces_mask(chess.ROOK, us) & (chess.BB_RANK_7 if us else chess.BB_RANK_2)):
            yield Explanation(move, "king_supports_connected_pawn_advance_with_rook_on_seventh",
                              ("The king supports a central advance that brings two pawns abreast.",))
        if supported and targets.bit_count() == 2 and relative_rank(end, us) == 6:
            yield Explanation(move, "supported_pawn_forks_two_pawns_on_sixth",
                              ("The supported advance attacks two pawns on their starting rank.",),
                              lines=((move,),))
        if (relative_rank(end, us) == 6 and chess.BB_SQUARES[end] & EDGE_FILES
                and board.attackers_mask(not us, start) & board.pawns
                and board.pieces_mask(chess.ROOK, us) & (chess.BB_RANK_7 if us else chess.BB_RANK_2)):
            yield Explanation(move, "attacked_edge_pawn_passes_flank_pawn_with_rook_on_seventh",
                              ("The edge pawn slips past its attacker with a rook already on the seventh.",),
                              lines=((move,),))
    for move in context.query(moves_by(chess.PAWN, target=chess.PAWN)):
        start, end = move.from_square, move.to_square
        if (chess.BB_SQUARES[end] & CENTER and board.attackers_mask(not us, start) & board.pawns
                and board.attackers_mask(us, start) & own and not context.captures_on_landing(move)):
            yield Explanation(move, "supported_pawn_resolves_center_contact_without_recapture",
                              ("The pawn takes its attacker in the center and cannot be taken in reply.",),
                              lines=((move,),))
        if chess.BB_SQUARES[end] & EDGE_FILES:
            if (end in passed_pawns(context.child(move), us) and board.attackers_mask(not us, start) & enemy
                    and board.attackers_mask(not us, end) & board.rooks):
                yield Explanation(move, "flank_capture_creates_outside_passer_in_front_of_enemy_rook",
                                  ("The pawn takes its attacker and becomes a passer on the enemy rook's file.",),
                                  lines=((move,),))
        elif relative_rank(end, us) == 3 and not chess.BB_SQUARES[start] & EDGE_FILES:
            for other in board.generate_legal_captures(from_mask=own & EDGE_FILES, to_mask=chess.BB_SQUARES[end]):
                file = chess.BB_FILES[chess.square_file(other.from_square)]
                if chess.BB_PAWN_ATTACKS[us][end] & enemy & file:
                    yield Explanation(move, "take_toward_edge_preserving_blockade",
                                      ("Taking toward the edge leaves the rook pawn in front of the enemy rook pawn"
                                       " and attacks it with the capturing pawn."),
                                      lines=((move,), (other,)))
