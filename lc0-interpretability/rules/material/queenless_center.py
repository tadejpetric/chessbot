"""Pawn recaptures, a bishop block and the rook file alongside a central wedge."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import CENTER, EDGE_FILES, moves_by
from ..registry import rule


def queenless_with_rooks(context):
    return not context.board.queens and bool(context.board.rooks)


@rule(when=queenless_with_rooks)
def knights_and_shelter(context):
    board = context.board
    us = board.turn
    knights = board.pieces_mask(chess.KNIGHT, not us)
    if not knights:
        return
    for move in context.query(moves_by(chess.KING, from_mask=chess.BB_CORNERS, capture=False)):
        targets = chess.BB_KING_ATTACKS[move.to_square] & board.pieces_mask(chess.PAWN, us)
        for pawn in chess.scan_forward(targets & ~chess.BB_KING_ATTACKS[move.from_square]):
            if chess.popcount(board.attackers_mask(not us, pawn) & knights) > 1:
                yield Explanation(move, "king_leaves_corner_to_guard_pawn_against_two_knights",
                                  ("The king steps out of the corner to defend a pawn attacked by both knights.",),
                                  bindings=(("pawn", pawn),))
    for move in context.query(moves_by(chess.PAWN, from_mask=EDGE_FILES, capture=False)):
        end = move.to_square
        if abs(end - move.from_square) != 16:
            continue
        targets = chess.BB_PAWN_ATTACKS[us][end] & knights
        if targets and board.attackers_mask(us, end) & board.pawns and not context.captures_on_landing(move):
            yield Explanation(move, "supported_double_edge_push_chases_knight_without_queens",
                              ("A pawn supports the two-square edge push that chases the knight.",),
                              bindings=(("knight", chess.lsb(targets)),))


@rule(when=queenless_with_rooks)
def recapture_bishop_in_center(context):
    board = context.board
    us = board.turn
    for move in context.query(moves_by(chess.PAWN, target=chess.BISHOP, to_mask=CENTER)):
        end = move.to_square
        child = context.child(move)
        defenders = child.attackers_mask(us, end)
        if (not chess.BB_SQUARES[move.from_square] & CENTER and defenders & board.pawns & CENTER
                and defenders & board.rooks and not exchange_on(child, end)[0]):
            yield Explanation(move, "flank_pawn_takes_bishop_with_center_pawn_and_rook_support",
                              ("The flank pawn takes the bishop, keeping a central pawn and rook behind the new pawn.",),
                              lines=((move,),))


def doubled_rooks(board, us):
    for rook in board.pieces(chess.ROOK, us):
        file = chess.BB_FILES[chess.square_file(rook)]
        partners = board.attacks_mask(rook) & board.pieces_mask(chess.ROOK, us) & file
        for partner in chess.scan_forward(partners):
            if (rook > partner) == us:
                yield rook, partner


@rule(when=queenless_with_rooks)
def rook_switch_against_bishop(context):
    board = context.board
    us = board.turn
    for front, back in doubled_rooks(board, us):
        rank = chess.BB_RANKS[chess.square_rank(front)]
        for move in context.query(moves_by(chess.ROOK, capture=False)):
            end = move.to_square
            if move.from_square != front or not rank & chess.BB_SQUARES[end] or context.captures_on_landing(move):
                continue
            child = context.child(move)
            file = chess.BB_FILES[chess.square_file(end)]
            targets = child.attacks_mask(end) & board.pieces_mask(chess.BISHOP, not us) & file
            if targets and child.attacks_mask(back) & board.pieces_mask(chess.BISHOP, us):
                yield Explanation(move, "front_rook_switches_files_attacking_bishop_and_uncovering_bishop_guard",
                                  ("The front rook attacks a bishop and uncovers the rear rook's defense of its own bishop.",),
                                  bindings=(("target", chess.lsb(targets)), ("back_rook", back)))


@rule(when=queenless_with_rooks)
def bishop_diagonals_beside_wedge(context):
    board = context.board
    us = board.turn
    our_pawns = board.pieces_mask(chess.PAWN, us)
    enemy_pawns = board.pieces_mask(chess.PAWN, not us)
    for move in context.query(moves_by(chess.BISHOP, capture=False)):
        end = move.to_square
        child = context.child(move)
        attacks = child.attacks_mask(end)
        if exchange_on(child, end)[0]:
            continue
        if chess.BB_SQUARES[end] & CENTER and child.attackers_mask(us, end) & our_pawns:
            targets = attacks & enemy_pawns & (chess.BB_RANK_7 if us else chess.BB_RANK_2)
            if targets and chess.BB_SQUARES[end + (-8 if us else 8)] & enemy_pawns:
                yield Explanation(move, "bishop_attacks_home_pawn_from_pawn_guarded_center",
                                  ("A pawn covers the bishop's central entry with pressure on a home-rank pawn.",),
                                  bindings=(("pawn", chess.lsb(targets)),))
        if (attacks & enemy_pawns & EDGE_FILES and attacks & our_pawns & CENTER
                and child.attackers_mask(us, end) & board.rooks):
            yield Explanation(move, "rook_guarded_bishop_defends_center_and_targets_edge",
                              ("The bishop covers a central pawn and targets an edge pawn from a rook-guarded square.",),
                              bindings=(("pawn", chess.lsb(attacks & enemy_pawns & EDGE_FILES)),))
        if not child.attackers_mask(us, end) & our_pawns:
            continue
        for front, back in doubled_rooks(board, not us):
            file = chess.BB_FILES[chess.square_file(front)]
            if (chess.BB_SQUARES[end] & file and board.attacks_mask(front) & chess.BB_SQUARES[end]
                    and board.attacks_mask(front) & our_pawns & file):
                yield Explanation(move, "pawn_guarded_bishop_blocks_doubled_rooks",
                                  ("The bishop blocks doubled rooks before they reach a pawn. A pawn guards the bishop.",),
                                  bindings=(("front", front), ("back", back)))


@rule(when=queenless_with_rooks)
def knight_reinforces_wedge(context):
    board = context.board
    us = board.turn
    advanced = board.pieces_mask(chess.PAWN, us) & CENTER & (chess.BB_RANK_5 if us else chess.BB_RANK_4)
    if not advanced:
        return
    second_rank = chess.BB_RANK_2 if us else chess.BB_RANK_7
    for move in context.query(moves_by(chess.KNIGHT, capture=False)):
        end = move.to_square
        targets = chess.BB_KNIGHT_ATTACKS[end]
        if (targets & advanced and targets & board.pieces_mask(chess.ROOK, us) & second_rank
                and board.attackers_mask(us, end) & board.pawns and not exchange_on(context.child(move), end)[0]):
            yield Explanation(move, "knight_under_pawn_cover_guards_rook_and_advanced_center",
                              ("The knight protects a second-rank rook and advanced center pawn from a pawn-guarded square.",),
                              bindings=(("pawn", chess.lsb(targets & advanced)),))


@rule(when=queenless_with_rooks)
def flank_break_and_rook_fork(context):
    board = context.board
    us = board.turn
    for move in context.query(moves_by(chess.PAWN, capture=False)):
        end = move.to_square
        if abs(end - move.from_square) != 8 or chess.BB_SQUARES[end] & (chess.BB_FILE_D | chess.BB_FILE_E):
            continue
        targets = chess.BB_PAWN_ATTACKS[us][end] & board.pieces_mask(chess.PAWN, not us) & CENTER
        if not targets or not board.attackers_mask(us, end) & board.rooks:
            continue
        for take in context.captures_on_landing(move):
            if chess.BB_SQUARES[take.from_square] & targets:
                after = play(context.child(move), take)
                for rook in after.generate_legal_captures(from_mask=after.rooks, to_mask=chess.BB_SQUARES[end]):
                    yield Explanation(move, "rook_backed_flank_break_against_advanced_center_pawn",
                                      ("A flank pawn challenges the advanced center pawn with a rook ready to retake.",),
                                      lines=((move, take, rook),))
    for move in context.query(moves_by(chess.KNIGHT, target=chess.PAWN, to_mask=CENTER)):
        targets = chess.BB_KNIGHT_ATTACKS[move.to_square] & board.occupied_co[not us]
        if targets & board.bishops and targets & board.rooks and not exchange_on(context.child(move), move.to_square)[0]:
            yield Explanation(move, "knight_takes_center_pawn_forking_rook_and_bishop",
                              ("The knight takes a central pawn and forks a rook and bishop.",),
                              bindings=(("rook", chess.lsb(targets & board.rooks)),
                                        ("bishop", chess.lsb(targets & board.bishops))))


@rule(moves=moves_by(chess.KNIGHT, target=chess.BISHOP))
def knight_exchanges_blockader(context, moves):
    board = context.board
    if board.queens:
        return
    for front, back in doubled_rooks(board, board.turn):
        for move in moves:
            end = move.to_square
            if end not in board.attacks(front) or chess.square_file(end) != chess.square_file(front):
                continue
            for take in context.captures_on_landing(move):
                if board.piece_type_at(take.from_square) != chess.PAWN:
                    continue
                after = play(context.child(move), take)
                retake = chess.Move(front, end)
                if after.is_legal(retake) and not exchange_on(play(after, retake), end)[0]:
                    yield Explanation(move, "knight_takes_bishop_blocking_doubled_rooks_with_pawn_recovery",
                                      ("The knight removes the bishop blocking doubled rooks. The front rook can recover the pawn.",),
                                      lines=((move, take, retake),), bindings=(("rear", back),))
