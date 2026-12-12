"""Coordination in queen, rook and knight endings."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import CENTER, EDGE_FILES, in_check, moves_by
from ..registry import rule


def opposite_queens_no_bishops(context):
    board = context.board
    return (board.queens & board.occupied_co[chess.WHITE] and board.queens & board.occupied_co[chess.BLACK]
            and not board.bishops)


@rule(when=opposite_queens_no_bishops)
def queen_contacts_knight_and_pawns(context):
    board = context.board
    us = board.turn
    seventh = chess.BB_RANK_7 if us else chess.BB_RANK_2
    for move in context.query(moves_by(chess.QUEEN, capture=False, check=False)):
        end = move.to_square
        child = context.child(move)
        attacks = child.attacks_mask(end)
        enemy = attacks & board.occupied_co[not us]
        friendly = attacks & board.occupied_co[us]
        if not (enemy & board.knights or friendly & board.knights) or context.captures_on_landing(move):
            continue
        if (enemy & board.knights & EDGE_FILES and enemy & board.pawns & seventh
                and friendly & board.pawns & CENTER):
            yield Explanation(move, "queen_attacks_edge_knight_and_home_pawn_while_guarding_center",
                              ("The queen attacks a knight on the rim and a home pawn while defending a central pawn.",),
                              lines=((move,),))
        if (friendly & board.knights & seventh and chess.BB_SQUARES[end] & seventh
                and not chess.BB_SQUARES[move.from_square] & seventh
                and chess.popcount(enemy & board.pawns) >= 2):
            yield Explanation(move, "queen_joins_knight_on_seventh_attacking_two_pawns",
                              ("The queen guards its advanced knight and attacks two pawns from the seventh.",),
                              lines=((move,),))
        if (enemy & board.rooks and enemy & board.pawns & CENTER and chess.BB_SQUARES[end] & seventh
                and friendly & board.knights):
            yield Explanation(move, "queen_forks_rook_and_center_pawn_from_seventh_guarding_knight",
                              ("On the seventh the queen attacks a rook and a central pawn while keeping its knight safe.",),
                              lines=((move,),))


@rule(when=opposite_queens_no_bishops)
def knight_returns_under_queen_cover(context):
    board = context.board
    us = board.turn
    fourth = chess.BB_RANK_4 if us else chess.BB_RANK_5
    for move in context.query(moves_by(chess.KNIGHT, from_mask=EDGE_FILES, to_mask=fourth, capture=False)):
        end = move.to_square
        if board.attackers_mask(us, end) & board.queens:
            yield Explanation(move, "edge_knight_returns_to_fourth_under_queen_cover",
                              ("The knight comes off the rim with queen support on the fourth rank.",),
                              lines=((move,),))


@rule(when=opposite_queens_no_bishops)
def knight_checks_from_seventh(context):
    board = context.board
    us = board.turn
    seventh = chess.BB_RANK_7 if us else chess.BB_RANK_2
    if not board.pieces_mask(chess.KING, not us) & chess.BB_BACKRANKS:
        return
    for move in context.query(moves_by(chess.KNIGHT, to_mask=seventh, check=True)):
        child = context.child(move)
        replies = tuple(child.legal_moves)
        if replies and all(reply.from_square == board.king(not us) for reply in replies):
            yield Explanation(move, "knight_invades_seventh_forcing_king_move",
                              ("The knight checks from the seventh and only king moves are legal.",),
                              lines=tuple((move, reply) for reply in replies))


@rule(when=opposite_queens_no_bishops)
def rook_moves_behind_or_in_front_of_center(context):
    board = context.board
    us = board.turn
    home = chess.BB_RANK_1 if us else chess.BB_RANK_8
    seventh = chess.BB_RANK_7 if us else chess.BB_RANK_2
    for move in context.query(moves_by(chess.ROOK, capture=False)):
        end = move.to_square
        file = chess.BB_FILES[chess.square_file(end)]
        child = context.child(move)
        attacks = child.attacks_mask(end)
        if context.captures_on_landing(move):
            continue
        if (attacks & file & CENTER & board.pieces_mask(chess.PAWN, us)
                and board.pieces_mask(chess.KNIGHT, us) & file & seventh and chess.BB_SQUARES[end] & home):
            yield Explanation(move, "rook_backs_center_pawn_on_file_of_advanced_knight",
                              ("A rook lines up behind the central pawn on the same file as its advanced knight.",),
                              lines=((move,),))
        if (attacks & file & CENTER & board.pieces_mask(chess.PAWN, not us) and 8 <= end < 56
                and chess.BB_SQUARES[end + (8 if us else -8)] & board.pieces_mask(chess.PAWN, not us)
                and board.attackers_mask(us, end) & board.pawns):
            yield Explanation(move, "pawn_defended_rook_blocks_advanced_center_pawn",
                              ("The rook blockades a central pawn on a pawn-defended square.",),
                              lines=((move,),))
        if (chess.BB_SQUARES[end] & seventh and child.attackers_mask(us, end) & board.queens & seventh
                and attacks & seventh & board.pieces_mask(chess.PAWN, not us)):
            yield Explanation(move, "rook_joins_queen_on_seventh_attacking_pawn",
                              ("The rook joins the queen on the seventh with a lateral attack on a pawn.",),
                              lines=((move,),))


@rule(when=opposite_queens_no_bishops)
def rook_takes_queen_guarded_pawn(context):
    board = context.board
    us = board.turn
    for move in context.query(moves_by(chess.ROOK, to_mask=CENTER, target=chess.PAWN)):
        if not board.attackers_mask(us, move.to_square) & board.queens:
            continue
        for reply in context.captures_on_landing(move):
            if board.piece_type_at(reply.from_square) == chess.QUEEN:
                after = play(context.child(move), reply)
                for back in after.generate_legal_captures(from_mask=after.queens, to_mask=chess.BB_SQUARES[move.to_square]):
                    yield Explanation(move, "rook_takes_center_pawn_inviting_queen_for_rook",
                                      ("The central pawn falls. Recapturing the rook would lose the enemy queen.",),
                                      lines=((move, reply, back),))


@rule(when=opposite_queens_no_bishops)
def queen_checks_from_flank_or_center(context):
    board = context.board
    us = board.turn
    king = board.king(not us)
    for move in context.query(moves_by(chess.QUEEN, check=True)):
        end = move.to_square
        if context.captures_on_landing(move):
            continue
        if (chess.BB_SQUARES[end] & EDGE_FILES and chess.square_file(king) != chess.square_file(end)
                and chess.square_rank(king) != chess.square_rank(end)
                and context.child(move).attacks_mask(end) & board.pieces_mask(chess.PAWN, not us)):
            yield Explanation(move, "queen_checks_on_diagonal_from_edge_attacking_pawn",
                              ("The queen checks along a diagonal from the edge and attacks another pawn.",),
                              lines=((move,),))
        if (chess.BB_SQUARES[end] & CENTER and board.attackers_mask(us, end) & board.knights
                and context.child(move).attacks_mask(end) & board.pieces_mask(chess.ROOK, us)):
            yield Explanation(move, "knight_supported_queen_check_guarding_rook",
                              ("The knight backs a central queen check that keeps the rook guarded.",),
                              lines=((move,),))


@rule(when=in_check)
def king_stays_by_remaining_wing_pawns(context):
    board = context.board
    us = board.turn
    if not board.checkers_mask() & board.queens:
        return
    second = chess.BB_RANK_2 if us else chess.BB_RANK_7
    pawns = board.pieces_mask(chess.PAWN, us) & second
    for move in context.query(moves_by(chess.KING, capture=False, to_mask=second)):
        end = move.to_square
        nearby = chess.BB_KING_ATTACKS[end]
        if nearby & pawns and nearby & board.pieces_mask(chess.ROOK, us) & chess.BB_BACKRANKS:
            yield Explanation(move, "king_evades_queen_beside_pawn_and_back_rank_rook",
                              ("The king steps out of the queen check beside a home pawn and rook.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.PAWN, capture=False))
def pawn_vacates_king_flight(context, moves):
    board = context.board
    us = board.turn
    king = board.king(us)
    if not board.pieces_mask(chess.QUEEN, not us):
        return
    for move in moves:
        start, end = move.from_square, move.to_square
        if abs(end - start) != 16 or abs(king - start) != 1 or chess.square_rank(king) != chess.square_rank(start):
            continue
        defended = board.attackers_mask(us, end)
        if defended & board.queens and defended & board.knights:
            child = context.child(move)
            for queen in chess.scan_forward(board.pieces_mask(chess.QUEEN, not us)):
                if not board.attacks_mask(queen) & chess.BB_SQUARES[start]:
                    continue
                for check in child.generate_legal_moves(from_mask=chess.BB_SQUARES[queen]):
                    escape = chess.Move(king, start)
                    if child.gives_check(check) and play(child, check).is_legal(escape):
                        yield Explanation(move, "pawn_clears_king_escape_under_queen_and_knight_cover",
                                          ("The attacked pawn advances under queen and knight cover, freeing a flight square against a queen check.",),
                                          lines=((move, check, escape),))
                        break


@rule(moves=moves_by(chess.KNIGHT, from_mask=EDGE_FILES, to_mask=chess.BB_BACKRANKS, capture=False))
def knight_returns_to_king(context, moves):
    board = context.board
    us = board.turn
    king = board.king(us)
    if board.pieces_mask(chess.ROOK, us) or not board.pieces_mask(chess.QUEEN, not us):
        return
    for move in moves:
        landing = move.to_square
        if chess.square_distance(landing, king) != 1 or context.captures_on_landing(move):
            continue
        squares = chess.BB_KNIGHT_ATTACKS[landing] & chess.BB_KING_ATTACKS[king]
        for square in chess.scan_forward(squares):
            if board.attackers_mask(not us, square) & board.queens:
                yield Explanation(move, "edge_knight_returns_to_king_covering_queen_entry",
                                  ("The knight retreats beside its king to guard a nearby queen entry square.",),
                                  bindings=(("entry", square),))


@rule(moves=moves_by(chess.PAWN, capture=False))
def king_and_queen_support_pawn_challenge(context, moves):
    board = context.board
    us = board.turn
    if board.pieces_mask(chess.QUEEN, not us) or board.rooks:
        return
    for move in moves:
        end = move.to_square
        support = board.attackers_mask(us, end)
        if (support & board.queens and support & board.kings
                and chess.BB_PAWN_ATTACKS[us][end] & board.pieces_mask(chess.PAWN, not us)):
            yield Explanation(move, "king_and_queen_cover_pawn_challenge",
                              ("A pawn challenges an opposing pawn with both king and queen support.",),
                              lines=((move,),))
