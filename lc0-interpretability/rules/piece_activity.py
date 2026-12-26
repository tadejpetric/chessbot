"""Piece-specific move relations shared by openings, tactics and endings.

Describe a locally viable move by the jobs it takes on and gives up. All
squares are relative to the mover or an actual target. These features are
for comparing candidates, so only the policy readout consumes them.
"""

import chess

from .activity import relative_rank, signal
from .queries import CENTER, EDGE_FILES


def pawn_activity(board, move, child, attacks):
    us = board.turn
    start, end = move.from_square, move.to_square
    own = child.pieces_mask(chess.PAWN, us)
    enemy = child.occupied_co[not us]
    file = chess.BB_FILES[chess.square_file(end)]
    rank = relative_rank(end, us)
    if file & (chess.BB_FILE_D | chess.BB_FILE_E):
        yield signal(move, "pawn_on_central_file", "The pawn lands on a central file.")
    if file & EDGE_FILES:
        yield signal(move, "edge_pawn_move", "The pawn lands on a rook file.")
    if abs(start - end) == 16:
        yield signal(move, "two_square_pawn_advance", "The pawn uses its initial double step.")
    if rank >= 4:
        yield signal(move, "pawn_in_opposing_half", "The pawn reaches the opposing half of the board.")
    if own & chess.BB_RANKS[chess.square_rank(end)] & chess.BB_KING_ATTACKS[end]:
        yield signal(move, "pawns_abreast", "The pawn moves alongside another friendly pawn.")
    if chess.BB_SQUARES[end] & CENTER and rank == 3:
        duo = CENTER & chess.BB_RANKS[chess.square_rank(end)]
        if (own & duo == duo and not child.attackers_mask(not us, end) & child.pawns):
            yield signal(move, "form_center_duo_outside_pawn_attack",
                         "The pawn forms a broad center without landing under a pawn attack.")
    if attacks & CENTER:
        yield signal(move, "pawn_controls_center", "The pawn controls a central square.")
    if attacks & enemy & board.knights:
        yield signal(move, "pawn_attacks_knight", "The pawn attacks a knight.")
    if attacks & enemy & board.bishops:
        yield signal(move, "pawn_attacks_bishop", "The pawn attacks a bishop.")
    if board.attackers_mask(us, start) & board.kings and board.queens:
        yield signal(move, "shelter_pawn_moves_with_queens", "A pawn next to the king moves with queens in play.")
    if (chess.BB_SQUARES[start] & chess.BB_FILE_F and board.queens
            and board.has_kingside_castling_rights(us)):
        yield signal(move, "f_pawn_moves_before_short_castling", "The f-pawn moves while short castling rights remain.")
    if board.is_capture(move):
        source_file = chess.BB_FILES[chess.square_file(start)]
        if not source_file & own:
            yield signal(move, "pawn_capture_clears_own_file", "The pawn leaves its file clear of friendly pawns.")
        if abs(2 * chess.square_file(start) - 7) > abs(2 * chess.square_file(end) - 7):
            yield signal(move, "pawn_captures_inward", "A pawn captures toward the central files.")


def rook_activity(board, move, child, attacks):
    us = board.turn
    start, end = move.from_square, move.to_square
    file = chess.BB_FILES[chess.square_file(end)]
    rank = relative_rank(end, us)
    if not child.pawns & file:
        yield signal(move, "rook_occupies_open_file", "The rook reaches a file free of pawns.")
    if rank == 6:
        yield signal(move, "rook_reaches_seventh", "The rook reaches the seventh rank.")
    if chess.square_rank(start) == chess.square_rank(end):
        yield signal(move, "rook_shifts_along_rank", "The rook changes files.")
    friends = attacks & child.occupied_co[us] & file
    if friends & child.rooks:
        yield signal(move, "rooks_connected_on_file", "Two friendly rooks have an unobstructed line along the file.")
    if friends & child.queens:
        yield signal(move, "rook_and_queen_connected_on_file", "Rook and queen have an unobstructed line along the file.")


def piece_activity(board, move, child):
    if board.is_castling(move) or move.promotion:
        return
    us = board.turn
    start, end = move.from_square, move.to_square
    piece = board.piece_type_at(start)
    name = chess.piece_name(piece)
    old = board.attacks_mask(start)
    attacks = child.attacks_mask(end)
    own, enemy = child.occupied_co[us], child.occupied_co[not us]
    rank = relative_rank(end, us)
    progress = rank - relative_rank(start, us)
    if progress:
        yield signal(move, f"{name}_forward_progress", f"The {name} gains {progress} ranks.", progress / 4)
    if board.is_capture(move):
        taken = chess.PAWN if board.is_en_passant(move) else board.piece_type_at(end)
        victim = chess.piece_name(taken)
        yield signal(move, f"captures_{victim}", f"The capture removes an opposing {victim}.")
        if piece == taken:
            yield signal(move, "capture_like_piece", "The two pieces have the same type.")
    if piece == chess.PAWN:
        yield from pawn_activity(board, move, child, attacks)
    elif piece == chess.ROOK:
        yield from rook_activity(board, move, child, attacks)
    elif piece in (chess.BISHOP, chess.KNIGHT):
        if relative_rank(start, us) == 0 and rank:
            yield signal(move, f"{name}_leaves_home_rank", f"The {name} leaves its home rank.")
        if piece == chess.KNIGHT:
            if chess.BB_SQUARES[start] & EDGE_FILES:
                yield signal(move, "knight_leaves_rim", "The knight leaves the edge file.")
            if chess.BB_SQUARES[end] & EDGE_FILES:
                yield signal(move, "knight_goes_to_rim", "The knight lands on the edge file.")
            if chess.BB_SQUARES[end] & CENTER and not child.attackers_mask(not us, end) & child.pawns:
                yield signal(move, "central_knight_outside_pawn_attack", "No pawn currently attacks the central knight.")
    if board.is_attacked_by(not us, start):
        if board.attackers_mask(not us, start) & board.pawns:
            yield signal(move, "moves_under_pawn_attack", "An enemy pawn attacked the moving piece.")
        if not child.is_attacked_by(not us, end):
            yield signal(move, f"{name}_escapes_attack", f"The attacked {name} reaches an unattacked square.")

    # Separate the target's role from the role of the attacking piece.
    targets = attacks & ~old & enemy & ~child.kings
    guards = attacks & ~old & own & ~child.kings
    for kind in (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK, chess.QUEEN):
        role = chess.piece_name(kind)
        if targets & child.pieces_mask(kind, not us):
            yield signal(move, f"adds_attack_on_{role}", f"The moving piece adds pressure to a {role}.")
        if guards & child.pieces_mask(kind, us):
            yield signal(move, f"adds_defense_of_{role}", f"The moving piece adds cover to a {role}.")
    if targets:
        yield signal(move, f"{name}_adds_pressure", f"The {name} attacks a new target.")
    if guards:
        yield signal(move, f"{name}_adds_cover", f"The {name} defends a new target.")
    if targets.bit_count() >= 2:
        yield signal(move, "attacks_multiple_new_targets", "The mover attacks at least two new targets.")
    king = child.king(not us)
    if king is not None and (attacks & ~old & chess.BB_KING_ATTACKS[king]):
        yield signal(move, f"{name}_adds_king_pressure", f"The {name} gains control of a square beside the enemy king.")
    if rank and relative_rank(start, us) == 0 and not board.queens and piece == chess.KING:
        yield signal(move, "king_leaves_home_rank_after_queens", "The king mobilizes after the queens leave the board.")
