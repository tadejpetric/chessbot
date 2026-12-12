"""A queen and rook attack a king with gaps in its pawn shelter."""

import chess

from ..core import Explanation
from ..geometry import play, replies_with_mates
from ..queries import CENTER, moves_by
from ..registry import rule


@rule(moves=moves_by(chess.KING, from_mask=chess.BB_BACKRANKS, capture=False))
def evade_queen_check_away_from_center(context, moves):
    board = context.board
    us = board.turn
    checker = board.queens & board.checkers_mask()
    targets = board.pieces_mask(chess.PAWN, us) & CENTER
    if not checker or not targets:
        return
    for move in moves:
        start, end = move.from_square, move.to_square
        if not chess.BB_SQUARES[end] & chess.BB_BACKRANKS:
            continue
        if min(chess.square_file(end), 7 - chess.square_file(end)) >= min(chess.square_file(start), 7 - chess.square_file(start)):
            continue
        child = context.child(move)
        for take in child.generate_legal_captures(from_mask=checker, to_mask=targets):
            if child.gives_check(take):
                continue
            for other in moves:
                alternative = context.child(other)
                if alternative.is_legal(take) and alternative.gives_check(take):
                    yield Explanation(move, "king_avoids_follow_up_queen_check_on_center_pawn",
                                      ("The king stays on the back rank so the queen cannot take a central pawn with check.",),
                                      lines=((move, take), (other, take)))
                    break


@rule(moves=moves_by(chess.QUEEN, target=chess.PAWN, check=True, to_mask=CENTER))
def queen_takes_center_pawn_with_check(context, moves):
    for move in moves:
        if not context.captures_on_landing(move):
            yield Explanation(move, "queen_takes_center_pawn_with_check",
                              ("The queen takes a central pawn with check and cannot be recaptured.",),
                              lines=((move,),))


def attacked_shelter(board, us):
    """An edge pawn attacked by an opposing queen beside our king."""
    edge = chess.BB_FILE_A | chess.BB_FILE_H
    shelter = board.pieces_mask(chess.PAWN, us) & edge & chess.BB_KING_ATTACKS[board.king(us)]
    for pawn in chess.scan_forward(shelter):
        for queen in chess.scan_forward(board.attackers_mask(not us, pawn) & board.queens):
            yield pawn, queen


@rule(moves=moves_by(chess.QUEEN, capture=False, check=False))
def queen_evades_to_attack_shelter(context, moves):
    board = context.board
    us = board.turn
    seventh = chess.BB_RANK_7 if us else chess.BB_RANK_2
    if not board.pieces_mask(chess.ROOK, us) & seventh:
        return
    for move in moves:
        if not board.attackers_mask(not us, move.from_square) & board.bishops or context.captures_on_landing(move):
            continue
        for pawn, queen in attacked_shelter(context.child(move), not us):
            if move.to_square == queen and chess.square_distance(queen, pawn) == 1:
                yield Explanation(move, "queen_evades_bishop_attacking_shelter_with_rook_on_seventh",
                                  ("A rook is on the seventh. The queen escapes a bishop and attacks a shelter pawn up close.",),
                                  bindings=(("pawn", pawn),))


@rule(moves=moves_by(chess.BISHOP, capture=False))
def bishop_blocks_shelter_break(context, moves):
    board = context.board
    us = board.turn
    for pawn, queen in attacked_shelter(board, us):
        for move in moves:
            end = move.to_square
            if not (chess.BB_PAWN_ATTACKS[us][pawn] & chess.BB_SQUARES[end]
                    and board.attacks_mask(queen) & chess.BB_SQUARES[end]):
                continue
            enemy = end + (8 if us else -8)
            if 0 <= enemy < 64 and board.pieces_mask(chess.PAWN, not us) & chess.BB_SQUARES[enemy]:
                yield Explanation(move, "bishop_blocks_break_against_queen_attacked_shelter",
                                  ("The bishop blocks a pawn advance and guards the shelter pawn attacked by the queen.",),
                                  bindings=(("shelter", pawn), ("queen", queen), ("blocked_pawn", enemy)))


@rule(moves=moves_by(chess.PAWN, capture=False, check=False))
def pawn_joins_queen_against_shelter(context, moves):
    board = context.board
    us = board.turn
    for pawn, queen in attacked_shelter(board, not us):
        for move in moves:
            if not chess.BB_PAWN_ATTACKS[us][move.to_square] & chess.BB_SQUARES[pawn]:
                continue
            child = context.child(move)
            passed = play(child, chess.Move.null())
            check = chess.Move(queen, pawn)
            if not passed.is_legal(check) or not passed.gives_check(check):
                continue
            checked = play(passed, check)
            evasions = tuple(checked.legal_moves)
            if (evasions and all(reply.from_square == board.king(not us)
                                 and chess.BB_SQUARES[reply.to_square] & chess.BB_BACKRANKS for reply in evasions)):
                yield Explanation(move, "pawn_backs_queen_check_forcing_king_to_back_rank",
                                  ("The pawn supports a checking queen capture that would drive the king to the back rank.",),
                                  bindings=(("pawn", move.to_square), ("queen", queen), ("target", pawn)),
                                  lines=((move,),))


@rule(moves=moves_by(chess.QUEEN, capture=False, check=False))
def queen_prepares_back_rank_check(context, moves):
    board = context.board
    us = board.turn
    rear = chess.BB_RANK_8 if us else chess.BB_RANK_1
    seventh = chess.BB_RANK_7 if us else chess.BB_RANK_2
    if not (board.pieces_mask(chess.ROOK, us) & seventh
            and board.pieces_mask(chess.KING, not us) & chess.BB_CORNERS):
        return
    for move in moves:
        end = move.to_square
        if not context.captures_on_landing(move) and context.child(move).attacks_mask(end) & rear:
            passed = play(context.child(move), chess.Move.null())
            for check in passed.generate_legal_moves(from_mask=chess.BB_SQUARES[end], to_mask=rear & chess.BB_FILES[chess.square_file(end)]):
                if passed.gives_check(check) and replies_with_mates(play(passed, check)):
                    yield Explanation(move, "queen_prepares_file_entry_with_mate_in_two_threat",
                                      (f"With a rook on the seventh, a pass allows a file entry by {passed.san(check)} and mate next move.",),
                                      bindings=(("queen", end), ("entry", check.to_square)),
                                      lines=((move,),))
