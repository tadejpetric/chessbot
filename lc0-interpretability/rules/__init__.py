"""Explicit rule registry. Order determines the displayed witness for equal proofs of one move."""

import chess

from . import defense, endgame, material, mates, opening, rook_bishop
from .core import When, evaluate


def has_heavy_piece(context):
    board = context.board
    return bool((board.rooks | board.queens) & board.occupied_co[board.turn])


def in_check(context):
    return context.board.is_check()


def can_fork_queen(context):
    board = context.board
    return bool(board.knights & board.occupied_co[board.turn] and
                board.queens & board.occupied_co[not board.turn])


RULES = (
    mates.immediate_mates,
    When(has_heavy_piece, (rook_bishop.matches, mates.sacrifices_for_mate, mates.quiet_mate_threats)),
    When(in_check, (defense.only_safe_evasion,)),
    When(can_fork_queen, (material.royal_knight_forks,)),
    material.captures_against_pinned_defenders,
    material.knight_covers_bishop_retreat,
    material.bishop_retreat_preserves_pawn_recaptures,
    material.unrecapturable_piece_capture,
    material.knight_capture_unblocks_rook_support,
    material.queen_adds_pressure_to_screened_bishop,
    material.queen_attacks_knight_and_its_edge_pawn,
    material.bishop_exchange_keeps_connected_flank_pawns,
    material.bishop_pins_knight_pressuring_center_to_rook,
    material.supported_knight_attacks_bishop_in_center,
    opening.supported_center_pawn_advance,
    opening.pawn_meets_opposing_center_pawn,
    opening.attacked_center_pawn_advances_against_knight,
    opening.knight_evades_pawn_to_own_center,
    opening.pawn_challenges_piece_in_own_center,
    opening.flank_pawn_contests_center,
    opening.flank_pawn_challenges_occupied_center,
    opening.pawn_reinforces_attacked_center,
    opening.bishop_develops_against_center_pressure,
    opening.castles_behind_pawn_shelter,
    opening.edge_pawn_covers_knight_entry,
    opening.bishop_develops_behind_flank_pawn,
    opening.supported_pawn_break_against_locked_center,
    opening.pawn_capture_forms_central_pair,
    opening.pawn_break_supported_by_bishop_and_queen,
    opening.rooks_on_central_files,
    opening.queen_retreats_from_contested_file,
    endgame.king_approaches_center_in_minor_piece_endgame,
)


def analyze(board, rules=RULES):
    return evaluate(board, rules)
