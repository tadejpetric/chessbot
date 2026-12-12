"""Attacks and counterplay when each side has a queen and a bishop."""

import chess

from .core import Explanation
from .geometry import exchange_on, play
from .queries import moves_by
from .registry import rule


def queen_and_bishop_each(context):
    board = context.board
    return (not board.rooks and not board.knights
            and all(board.pieces_mask(chess.BISHOP, color).bit_count() == 1
                    and board.pieces_mask(chess.QUEEN, color).bit_count() == 1
                    for color in chess.COLORS))


@rule(when=queen_and_bishop_each)
def queen_escapes_guarding_center_and_bishop(context):
    board = context.board
    us = board.turn
    home = chess.BB_RANK_1 if us else chess.BB_RANK_8
    for move in context.query(moves_by(chess.QUEEN, capture=False, to_mask=home)):
        start, end = move.from_square, move.to_square
        if not board.attackers_mask(not us, start) & board.bishops or context.captures_on_landing(move):
            continue
        targets = context.child(move).attacks_mask(end) & board.occupied_co[us]
        pawns = targets & board.pawns & chess.BB_FILES[chess.square_file(end)]
        if targets & board.bishops and pawns & (chess.BB_FILE_D | chess.BB_FILE_E):
            yield Explanation(move, "queen_escapes_bishop_backing_bishop_and_central_pawn_from_home_rank",
                              ("The queen escapes to the back rank, covering its bishop and"
                               " a central pawn on the same file.",), lines=((move,),))


@rule(when=queen_and_bishop_each)
def queen_and_bishop_approach_pawn_chain(context):
    board = context.board
    us = board.turn
    for move in context.query(moves_by(chess.QUEEN, capture=False)):
        end = move.to_square
        if context.captures_on_landing(move):
            continue
        child = context.child(move)
        targets = child.attacks_mask(end)
        bishops = targets & board.pieces_mask(chess.BISHOP, us) & chess.BB_DIAG_ATTACKS[end][0]
        if not bishops:
            continue
        pawns = targets & board.pieces_mask(chess.PAWN, not us)
        for pawn in chess.scan_forward(pawns):
            front = chess.BB_PAWN_ATTACKS[not us][pawn] & pawns
            if not (front and child.attackers_mask(us, pawn) & bishops) or child.is_check():
                continue
            gain, _ = exchange_on(play(child, chess.Move.null()), pawn)
            if gain > 0:
                yield Explanation(move, "queen_attacks_pawn_chain_joining_bishop_against_base",
                                  ("The queen attacks both ends of a pawn chain and joins the bishop"
                                   " against its base. After a pass a capture there would win material.",),
                                  bindings=(("base", pawn), ("head", chess.lsb(front)),
                                            ("bishop", chess.lsb(bishops))), lines=((move,),))
    for move in context.query(moves_by(chess.BISHOP, capture=False)):
        end = move.to_square
        child = context.child(move)
        guards = child.attackers_mask(us, end) & board.queens
        if not guards:
            continue
        for take in context.captures_on_landing(move):
            if board.piece_type_at(take.from_square) != chess.QUEEN:
                continue
            after = play(child, take)
            for back in after.generate_legal_captures(from_mask=guards, to_mask=chess.BB_SQUARES[end]):
                if exchange_on(play(after, back), end)[0]:
                    continue
                targets = child.attacks_mask(end) & board.pieces_mask(chess.PAWN, not us)
                if targets & chess.BB_KING_ATTACKS[board.king(not us)]:
                    yield Explanation(move, "queen_backed_bishop_pressures_pawn_next_to_king",
                                      ("The bishop attacks a pawn beside the king."
                                       " Taking the bishop with the queen would lose that queen.",),
                                      lines=((move, take, back),))
                if (chess.BB_SQUARES[end] & chess.BB_BACKRANKS
                        and child.attacks_mask(end) & guards and chess.square_distance(end, take.from_square) == 1):
                    yield Explanation(move, "bishop_enters_back_rank_beside_queen_with_diagonal_queen_cover",
                                      ("The bishop reaches the back rank beside the opposing queen,"
                                       " protected by its own queen on the diagonal.",),
                                      lines=((move, take, back),))


@rule(when=queen_and_bishop_each)
def bishop_approaches_shelter(context):
    board = context.board
    us = board.turn
    third = chess.BB_RANK_3 if us else chess.BB_RANK_6
    enemy = board.pieces_mask(chess.BISHOP, not us)
    for move in context.query(moves_by(chess.BISHOP, to_mask=third, capture=False)):
        end = move.to_square
        file = chess.BB_FILES[chess.square_file(end)]
        if not enemy & file or exchange_on(context.child(move), end)[0]:
            continue
        targets = context.child(move).attacks_mask(end) & board.pieces_mask(chess.PAWN, not us)
        if targets & chess.BB_FILE_G and chess.BB_KING_ATTACKS[end] & enemy:
            yield Explanation(move, "bishop_steps_in_front_of_advanced_bishop_attacking_g_pawn",
                              ("The bishop steps beside the opposing bishop where it can"
                               " target the opposing g-pawn.",), lines=((move,),))


@rule(when=queen_and_bishop_each)
def compete_for_h_file(context):
    board = context.board
    us = board.turn
    fourth, fifth = (chess.H4, chess.H5) if us else (chess.H5, chess.H4)
    third = chess.H3 if us else chess.H6
    push = chess.Move(third, fourth)
    if (board.piece_at(third) == chess.Piece(chess.PAWN, us) and board.is_legal(push)
            and board.attackers_mask(us, fifth) & board.bishops
            and board.attackers_mask(not us, fifth) & board.pawns
            and not board.piece_at(fifth) and not context.captures_on_landing(push)):
        yield Explanation(push, "h_pawn_prepares_bishop_supported_contact_with_g_pawn",
                          ("The h-pawn prepares to advance again against the g-pawn"
                           " with a bishop controlling the next square.",),
                          bindings=(("next", fifth),), lines=((push,),))
    second = chess.BB_RANK_2 if us else chess.BB_RANK_7
    check_square = chess.H5 if us else chess.H4
    for move in context.query(moves_by(chess.BISHOP, to_mask=second, capture=False)):
        end = move.to_square
        child = context.child(move)
        if not child.attackers_mask(us, end) & board.queens or context.captures_on_landing(move):
            continue
        if child.is_check():
            continue
        passed = play(child, chess.Move.null())
        check = chess.Move(end, check_square)
        if passed.is_legal(check) and not passed.is_capture(check) and passed.gives_check(check):
            yield Explanation(move, "bishop_returns_to_queen_cover_with_h_file_check_available",
                              ("The bishop retreats under queen cover."
                               " After a pass it could check from the h-file.",),
                              bindings=(("entry", check_square),), lines=((move,),))


@rule(when=queen_and_bishop_each)
def interrupt_queen_support_of_bishop(context):
    board = context.board
    us = board.turn
    if board.is_check():
        return
    pawns = board.pieces_mask(chess.PAWN, us) & chess.BB_KING_ATTACKS[board.king(us)]
    for pawn in chess.scan_forward(pawns):
        attackers = board.attackers_mask(not us, pawn)
        if not (attackers & board.queens and attackers & board.bishops):
            continue
        if not exchange_on(play(board, chess.Move.null()), pawn)[0]:
            continue
        queen = chess.lsb(attackers & board.queens)
        for move in context.query(moves_by(chess.BISHOP, capture=False)):
            end = move.to_square
            if not chess.between(queen, pawn) & chess.BB_SQUARES[end]:
                continue
            child = context.child(move)
            if exchange_on(child, end)[0] or exchange_on(child, pawn)[0]:
                continue
            take = chess.Move(chess.lsb(attackers & board.bishops), pawn)
            back = chess.Move(board.king(us), pawn)
            if not child.is_legal(take) or not play(child, take).is_legal(back):
                continue
            queen_take = chess.Move(queen, end)
            if not child.is_legal(queen_take):
                continue
            after = play(child, queen_take)
            for recapture in after.generate_legal_captures(from_mask=after.queens, to_mask=chess.BB_SQUARES[end]):
                yield Explanation(move, "bishop_cuts_queen_support_so_king_can_take_capturing_bishop",
                                  ("The bishop blocks the queen's line to a pawn beside the king."
                                   " The king can now recapture on that pawn, and the friendly queen"
                                   " covers the blocking bishop.",),
                                  lines=((move, take, back), (move, queen_take, recapture)))
