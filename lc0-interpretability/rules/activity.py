"""Move geometry shared across positions, conditional on the local exchanges.

These are candidate comparisons. Knowing that *some* legal move is a
queen move, for example, supplies little useful evidence to a value head.
"""

import chess

from .core import Explanation
from .endgame import distance_to_center
from .geometry import play
from .queries import EDGE_FILES


def signal(move, name, fact, amount=1.):
    return Explanation(move, name, (fact,), activation=amount, policy_only=True)


def relative_rank(square, color):
    rank = chess.square_rank(square)
    return rank if color else 7 - rank


def pawn_control(board, color):
    pawns = board.pieces_mask(chess.PAWN, color)
    if color:
        return chess.shift_up_left(pawns) | chess.shift_up_right(pawns)
    return chess.shift_down_left(pawns) | chess.shift_down_right(pawns)


def mobility(board, square, color):
    """Geometric reach, excluding friendly men and opposing pawn control."""
    return (board.attacks_mask(square) & ~board.occupied_co[color]
            & ~pawn_control(board, not color)).bit_count()


def check_pressure(move, child, new_targets):
    replies = list(child.legal_moves)
    yield signal(move, "gives_check", "The opponent must answer check.")
    if not replies:
        yield signal(move, "check_without_reply", "There is no legal answer to the check.")
    else:
        yield signal(move, "check_reply_count", f"The check has {len(replies)} legal replies.",
                     min(len(replies), 10) / 10)
        king = child.king(child.turn)
        if all(reply.from_square == king for reply in replies):
            yield signal(move, "check_requires_king_move", "Every reply to check moves the king.")
    if new_targets & ~child.kings:
        yield signal(move, "check_adds_target", "The move checks and attacks a new target besides the king.")


def development(board, move, child, piece, quiet):
    us = board.turn
    start, end = move.from_square, move.to_square
    if piece in (chess.KNIGHT, chess.BISHOP) and relative_rank(start, us) == 0:
        if (piece == chess.KNIGHT and relative_rank(end, us) == 2
                and not chess.BB_SQUARES[end] & EDGE_FILES):
            yield signal(move, "knight_develops_inward", "A back rank knight reaches the third rank off the rim.")
        ready = play(child, chess.Move.null())
        if any(ready.is_kingside_castling(m) for m in ready.generate_castling_moves()):
            yield signal(move, "develop_with_short_castling_available",
                         "After the minor piece moves, short castling is available if the opponent passes.")
    if piece == chess.QUEEN and quiet:
        yield signal(move, "quiet_queen_before_castling", "The queen moves quietly while castling rights remain.")
    if piece == chess.PAWN:
        bishops = child.pieces_mask(chess.BISHOP, us) & chess.BB_BACKRANKS
        if any(child.attacks_mask(s) & ~board.attacks_mask(s) for s in chess.scan_forward(bishops)):
            yield signal(move, "pawn_frees_back_rank_bishop", "The pawn move extends a home bishop's diagonal.")
    if not board.is_castling(move) and not child.has_castling_rights(us):
        yield signal(move, "forgo_castling", "The move gives up the last castling right.")


def king_activity(board, move, child, friends, inward):
    if board.queens:
        yield signal(move, "king_move_with_queens", "The king moves while a queen is on the board.")
    if friends & child.pawns:
        yield signal(move, "king_covers_pawn", "The king covers a friendly pawn.")
    if friends & ~child.pawns:
        yield signal(move, "king_covers_piece", "The king covers a friendly piece other than a pawn.")
    if any(chess.square_distance(pawn, move.to_square) < chess.square_distance(pawn, move.from_square)
           for pawn in child.pieces(chess.PAWN, child.turn)):
        yield signal(move, "king_closes_on_pawn", "The king takes a step closer to an opposing pawn.")
    if inward and child.occupied.bit_count() <= 12:
        yield signal(move, "sparse_board_king_centralization",
                     f"With little material left, the king gains {inward} steps toward the center.", inward / 2)


def move_activity(board, move, child, *, safe_landing, safe_elsewhere):
    """Compare forcing moves, piece activity and development after a legal move."""
    us, them = board.turn, child.turn
    start, end = move.from_square, move.to_square
    piece = board.piece_type_at(start)
    name = chess.piece_name(piece)
    capture, check = board.is_capture(move), child.is_check()
    quiet = not capture and not check
    own, enemy = child.occupied_co[us], child.occupied_co[them]
    attacks = child.attacks_mask(end)
    new = attacks & ~board.attacks_mask(start)
    targets, friends = attacks & enemy, attacks & own
    file = chess.BB_FILES[chess.square_file(end)]
    inward = distance_to_center(start) - distance_to_center(end)

    yield signal(move, f"moves_{name}", f"The moving piece is a {name}.")
    if capture:
        yield signal(move, "makes_capture", "The move takes an opposing unit.")
    if check:
        yield from check_pressure(move, child, new & targets)
    if board.is_castling(move):
        yield signal(move, "castles", "The king and rook castle.")
    if new & targets & ~(child.kings | child.pawns):
        yield signal(move, "new_piece_attack", "The moving unit adds an attack on a non-pawn piece.")
    if inward:
        yield signal(move, "change_in_centrality", f"The move gains {inward} steps toward the center.", inward / 5)
    if piece in (chess.ROOK, chess.QUEEN) and not file & own & child.pawns:
        yield signal(move, "heavy_piece_on_file_without_own_pawn",
                     "The heavy piece reaches a file clear of friendly pawns.")
    if board.is_check() and chess.BB_SQUARES[end] & chess.BB_CORNERS:
        yield signal(move, "evade_check_in_corner", "The answer to check lands in a corner.")

    guards = child.attackers_mask(us, end)
    attackers = child.attackers_mask(them, end)
    if guards:
        yield signal(move, "destination_covered", "A friendly unit covers the destination.")
    if guards & child.pawns:
        yield signal(move, "destination_pawn_cover", "A friendly pawn covers the destination.")
    if attackers:
        yield signal(move, "destination_attacked", "The destination is under opposing control.")
    if piece != chess.PAWN and attackers & child.pawns:
        yield signal(move, "piece_under_pawn_attack", "The piece lands under pawn attack.")

    if safe_landing and quiet:
        if targets & new:
            yield signal(move, "quiet_new_pressure", "The quiet move adds pressure to a new target.")
        if friends & new:
            yield signal(move, "quiet_new_defense", "The quiet move covers a new friendly unit.")
        if not (targets | friends):
            yield signal(move, "quiet_without_contact", "The moved unit attacks no occupied square.")
        if board.is_attacked_by(them, start):
            yield signal(move, "quiet_leave_attacked_square", "The piece leaves an attacked square quietly.")
    if not (safe_landing and safe_elsewhere):
        yield signal(move, "allows_losing_exchange", "An immediate exchange can cost more than this move gains.")
        return

    if board.has_castling_rights(us):
        yield from development(board, move, child, piece, quiet)
    if piece == chess.KING:
        if not board.is_castling(move):
            yield from king_activity(board, move, child, friends, inward)
        return
    if any(child.is_attacked_by(them, s) for s in chess.scan_forward(friends & ~child.kings)):
        yield signal(move, "defends_under_attack", "The moved unit guards an attacked friendly unit.")
    if any(not child.is_attacked_by(them, s) for s in chess.scan_forward(targets & ~child.kings)):
        yield signal(move, "attacks_unguarded_unit", "The moved unit attacks a target with no defender.")

    rank = relative_rank(end, us)
    if piece == chess.PAWN:
        if (own & child.pawns & file).bit_count() > 1:
            yield signal(move, "pawn_on_doubled_file", "Two or more friendly pawns share the destination file.")
        if rank == 6:
            yield signal(move, "pawn_reaches_seventh", "The pawn reaches the rank before promotion.")
        if rank < 7 and child.piece_type_at(end + (8 if us else -8)):
            yield signal(move, "pawn_blocked_after_move", "The next forward square is occupied.")
        return

    reach = mobility(child, end, us) - mobility(board, start, us)
    if reach:
        yield signal(move, "change_in_piece_mobility",
                     f"Excluding friendly squares and enemy pawn control, mobility changes by {reach:+d}.",
                     reach / 10)
    king = child.king(them)
    if king is not None:
        closer = chess.square_distance(start, king) - chess.square_distance(end, king)
        if closer:
            yield signal(move, "approach_opposing_king",
                         f"The piece gains {closer} steps toward the opposing king.", closer / 6)
    if inward:
        yield signal(move, "piece_centralization", f"The piece gains {inward} steps toward the center.", inward / 4)
    if rank >= 5:
        yield signal(move, "piece_in_enemy_camp", "The piece reaches one of the opposing side's last three ranks.")
