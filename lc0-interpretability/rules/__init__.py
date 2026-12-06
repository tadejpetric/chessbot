"""Explicit rule registry. Order determines the displayed witness for equal proofs of one move."""

import chess

from . import defense, endgame, flank, material, mates, opening, rook_bishop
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
    mates.pawn_backed_bishop_check_with_mate_branch,
    mates.rook_checks_forcing_king_back,
    When(in_check, (defense.only_safe_evasion, defense.king_evades_check_and_backs_queen_off_rook_file,
                    defense.evasion_leaves_queen_to_rook, defense.king_evades_rook_check_and_guards_minor_and_pawn)),
    defense.knight_evades_rook_and_attacks_other_rook,
    defense.bishop_evades_rook_under_queen_and_pawn_cover,
    defense.queen_evades_bishop_behind_contested_pawn,
    defense.queen_evades_pawn_and_keeps_knight_under_attack,
    defense.queen_leaves_rook_file_and_joins_knight_pressure,
    defense.king_steps_off_queen_file_to_guard_pawn,
    defense.queen_evades_bishop_and_pins_pawn_to_king,
    defense.rook_backed_knight_screens_queen_exchange,
    defense.rook_lifts_to_guard_pawn_attacked_by_knight,
    defense.rook_lifts_to_cover_knight_on_screened_file,
    defense.rook_retreats_from_bishop_along_contested_file,
    When(can_fork_queen, (material.royal_knight_forks,)),
    material.captures_against_pinned_defenders,
    material.knight_covers_bishop_retreat,
    material.bishop_retreat_preserves_pawn_recaptures,
    material.bishop_retreat_guards_knight_against_bishop,
    material.bishop_retreat_attacks_pawn_that_chased_it,
    material.bishop_attacks_queen_with_inner_pawn_support,
    material.unrecapturable_piece_capture,
    material.queen_trades_with_bishop_recapture,
    material.bishop_discovery_leaves_queen_en_prise,
    material.knight_check_invites_queen_onto_discovery_file,
    material.rook_trades_for_queen,
    material.king_takes_undefended_rook,
    material.bishop_takes_queen_without_leaving_bishop_hanging,
    material.knight_capture_unblocks_rook_support,
    material.flank_knight_threatens_undefended_pawn,
    material.knight_takes_pawn_with_tempo_against_rook,
    material.knight_blocks_pawn_and_covers_rook,
    material.knight_joins_rook_attack_on_bishop,
    material.queen_backs_knight_attacking_multiple_targets,
    material.knight_retreats_to_guard_two_pawns,
    material.knight_exchange_exploits_pawn_screen,
    material.knight_recaptures_without_opening_rook_line,
    material.knight_removes_pawn_defending_rook_target,
    material.knight_captures_knight_forking_rook,
    material.rook_capture_unmasks_attack_on_knight,
    material.rook_guards_pawn_and_attacks_its_opponent,
    material.bishop_takes_pawn_under_rook_cover,
    material.rook_trades_with_invader_on_edge_file,
    material.queen_adds_pressure_to_screened_bishop,
    material.queen_attacks_knight_and_its_edge_pawn,
    material.bishops_exchange_near_king_shelter,
    material.bishop_exchange_keeps_connected_flank_pawns,
    material.bishop_pins_knight_pressuring_center_to_rook,
    material.bishop_pins_knight_defending_attacked_pawn,
    material.attacked_bishop_takes_pinned_knight_with_check,
    material.queen_develops_against_pawn_and_corner_rook,
    material.knight_screens_queen_attack_under_pawn_cover,
    material.queen_switches_to_attack_shelter_and_guard_advanced_pawn,
    material.queen_pairs_with_rook_against_knight_and_guards_bishop,
    material.queen_backs_bishop_development_against_queen,
    material.bishop_retreats_under_queen_cover_to_guard_center,
    material.pawn_capture_opens_bishop_cover,
    material.shelter_pawn_captures_intruding_pawn_under_queen_cover,
    material.supported_knight_attacks_bishop_in_center,
    opening.supported_center_pawn_advance,
    opening.pawn_meets_opposing_center_pawn,
    opening.attacked_center_pawn_advances_against_knight,
    opening.knight_evades_pawn_to_own_center,
    opening.knight_develops_against_pawn_under_bishop_pressure,
    opening.knight_develops_to_contest_center_pawns,
    opening.pawn_advances_when_knight_defender_is_pinned,
    opening.knight_clears_castling_while_avoiding_advanced_pawn,
    opening.kingside_knight_develops_and_covers_center,
    opening.pawn_challenges_piece_in_own_center,
    opening.pawn_defends_knight_and_opens_bishop_diagonal,
    opening.pawn_chases_bishop_pinning_knight,
    opening.edge_pawn_challenges_bishop_pin_to_king,
    opening.pawn_capture_invites_adjacent_bishop_recapture,
    opening.flank_pawn_contests_center,
    opening.flank_pawn_challenges_occupied_center,
    opening.pawn_reinforces_attacked_center,
    opening.developing_knight_guards_attacked_knight,
    opening.bishop_develops_against_center_pressure,
    opening.bishop_pins_knight_guarding_contested_pawn,
    opening.flank_pawn_prepares_bishop,
    opening.pawn_exchanges_to_open_queen_file,
    opening.minor_piece_recaptures_in_center,
    opening.bishop_checks_to_induce_flank_pawn_block,
    opening.castles_behind_pawn_shelter,
    opening.edge_pawn_covers_knight_entry,
    opening.bishop_develops_behind_flank_pawn,
    opening.bishop_develops_on_flank_to_offer_exchange,
    opening.knight_develops_without_screening_queen_bishop,
    opening.king_steps_behind_pawn_to_open_rook_lane,
    opening.flank_pawn_captures_to_open_doubled_pawn_file,
    opening.supported_pawn_break_against_locked_center,
    opening.pawn_capture_forms_central_pair,
    opening.pawn_break_supported_by_bishop_and_queen,
    opening.rooks_on_central_files,
    opening.rook_attacks_queen_and_keeps_adjacent_rook,
    opening.rook_backs_attacked_pawn_on_contested_file,
    opening.king_side_rook_lines_up_behind_bishop,
    opening.bishop_steps_clear_of_two_rook_files,
    opening.queen_retreats_from_contested_file,
    endgame.king_approaches_center_in_minor_piece_endgame,
    flank.edge_pawn_advances_with_queen_recapture,
    flank.rook_backed_edge_pawn_challenges_flank_pawn,
    flank.rook_backed_edge_pawn_chases_queen_attacking_knight,
    flank.flank_pawn_escapes_pawn_and_attacks_minor,
    flank.knight_backed_edge_capture_opens_rook_file,
    flank.edge_pawn_thrust_with_bishop_countercheck,
    flank.edge_pawn_leaves_bishop_countercheck_target,
    flank.pawn_leaves_knight_attack_under_knight_cover,
    flank.pawn_prepares_rook_backed_break,
    flank.pawn_break_with_rook_and_pawn_support,
    flank.central_pawn_captures_to_open_knight_square,
    flank.edge_pawn_restricts_shelter_pawn,
    flank.shelter_edge_pawn_locks_opposing_pawn,
)


def analyze(board, rules=RULES):
    return evaluate(board, rules)
