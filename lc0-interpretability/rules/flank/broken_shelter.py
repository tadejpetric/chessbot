"""When advancing or taking with a shelter pawn opens a route to the king."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import moves_by
from ..registry import rule


@rule(moves=moves_by(chess.PAWN, from_mask=chess.BB_G2 | chess.BB_G7, capture=False))
def g_pawn_covers_knight_entries(context, moves):
    board = context.board
    us = board.turn
    home, third = (chess.G1, chess.G3) if us else (chess.G8, chess.G6)
    if board.king(us) != home:
        return
    knights = board.pieces_mask(chess.KNIGHT, not us)
    for move in moves:
        start, end = move.from_square, move.to_square
        if end != third or context.captures_on_landing(move):
            continue
        bishops = board.attackers_mask(us, start) & board.bishops & chess.BB_BACKRANKS
        if not bishops:
            continue
        entries = chess.BB_PAWN_ATTACKS[us][end]
        for knight in chess.scan_forward(knights):
            if chess.BB_KNIGHT_ATTACKS[knight] & entries == entries:
                yield Explanation(move, "g_pawn_frees_bishop_and_covers_both_knight_entries",
                                  ("The pawn frees the square in front of the king for a bishop."
                                   " It controls both forward jumps of the opposing knight.",),
                                  bindings=(("bishop", chess.lsb(bishops)), ("knight", knight)), lines=((move,),))


@rule(moves=moves_by(chess.PAWN, target=chess.KNIGHT))
def take_knight_away_from_king_file(context, moves):
    board = context.board
    us = board.turn
    king = board.king(not us)
    file = chess.BB_FILES[chess.square_file(king)]
    if not board.pieces_mask(chess.QUEEN, us):
        return
    for move in moves:
        if not chess.BB_SQUARES[move.from_square] & file:
            continue
        child = context.child(move)
        for reply in context.captures_on_landing(move):
            if not chess.BB_SQUARES[reply.from_square] & file & child.pawns:
                continue
            after = play(child, reply)
            for check in after.generate_legal_moves(from_mask=after.queens, to_mask=file):
                if after.gives_check(check) and not any(play(after, check).generate_legal_captures(
                        to_mask=chess.BB_SQUARES[check.to_square])):
                    yield Explanation(move, "pawn_takes_knight_with_queen_check_if_shelter_pawn_recaptures",
                                      ("Taking the knight offers a pawn back. Recapturing with the king's pawn"
                                       " opens that file to a safe queen check.",),
                                      lines=((move, reply, check),))
                    break


@rule(moves=moves_by(chess.PAWN, target=chess.PAWN, to_mask=chess.BB_RANK_2 | chess.BB_RANK_7))
def pawn_threatens_promotion_by_capture(context, moves):
    board = context.board
    us = board.turn
    home = chess.BB_RANK_8 if us else chess.BB_RANK_1
    for move in moves:
        end = move.to_square
        targets = chess.BB_PAWN_ATTACKS[us][end] & home & board.occupied_co[not us] & ~board.kings
        if targets and chess.square_distance(end, board.king(not us)) == 1:
            yield Explanation(move, "pawn_takes_shelter_pawn_attacking_piece_on_promotion_rank",
                              ("The pawn takes beside the king and attacks a piece on its promotion rank.",),
                              bindings=(("target", chess.lsb(targets)),), lines=((move,),))


@rule(moves=moves_by(chess.BISHOP, target=chess.PAWN, to_mask=chess.BB_RANK_2 | chess.BB_RANK_7))
def bishop_removes_promotion_threat(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        start, end = move.from_square, move.to_square
        other = chess.Move(board.king(us), end)
        if (not chess.BB_SQUARES[start] & chess.BB_BACKRANKS or not board.is_legal(other)
                or context.captures_on_landing(move)):
            continue
        after = context.child(other)
        checks = [m for m in after.generate_legal_moves(from_mask=after.knights | after.queens) if after.gives_check(m)]
        if checks and not any(context.child(move).gives_check(m) for m in context.child(move).legal_moves):
            yield Explanation(move, "bishop_takes_promotion_threat_avoiding_checks_after_king_capture",
                              ("The bishop captures the pawn attacking it without allowing a check."
                               " The king could take too but would face immediate checks.",),
                              lines=((move,), *((other, check) for check in checks)))


@rule(moves=moves_by(chess.QUEEN, capture=False))
def queen_pins_shelter_bishop(context, moves):
    board = context.board
    us = board.turn
    king = board.king(not us)
    file = chess.BB_FILES[chess.square_file(king)]
    bishops = chess.BB_KING_ATTACKS[king] & file & board.pieces_mask(chess.BISHOP, not us)
    if not bishops:
        return
    for move in moves:
        end = move.to_square
        if not chess.BB_SQUARES[end] & file or context.captures_on_landing(move):
            continue
        if chess.between(end, king) & board.occupied == bishops:
            yield Explanation(move, "queen_pins_bishop_in_front_of_king_on_open_file",
                              ("The queen takes the king's file, pinning the bishop immediately in front of it.",),
                              bindings=(("bishop", chess.lsb(bishops)),), lines=((move,),))


@rule(moves=moves_by(chess.KING, capture=False, to_mask=chess.BB_BACKRANKS))
def unpin_bishop_away_from_edge(context, moves):
    board = context.board
    us = board.turn
    king = board.king(us)
    file = chess.BB_FILES[chess.square_file(king)]
    bishops = chess.BB_KING_ATTACKS[king] & file & board.pieces_mask(chess.BISHOP, us)
    for bishop in chess.scan_forward(bishops):
        if not (board.is_pinned(us, bishop) and board.attackers_mask(not us, bishop) & board.queens & file):
            continue
        for move in moves:
            end = move.to_square
            if (not chess.BB_SQUARES[end] & chess.BB_CORNERS and chess.square_distance(bishop, end) == 1
                    and not context.child(move).is_pinned(us, bishop)):
                yield Explanation(move, "king_unpins_bishop_keeping_contact_away_from_corner",
                                  ("The king steps toward the center, freeing the bishop and keeping it defended.",),
                                  bindings=(("bishop", bishop),), lines=((move,),))


@rule(moves=moves_by(chess.BISHOP, capture=False))
def shelter_bishop_escapes_mating_capture(context, moves):
    board = context.board
    us = board.turn
    if board.is_check():
        return
    for move in moves:
        start, end = move.from_square, move.to_square
        attackers = board.attackers_mask(not us, start)
        if not (attackers & board.queens and attackers & board.knights
                and chess.square_distance(board.king(us), start) == 1
                and board.attackers_mask(us, end) & board.pawns and not context.captures_on_landing(move)):
            continue
        rival = play(board, chess.Move.null())
        for take in rival.generate_legal_captures(from_mask=rival.queens, to_mask=chess.BB_SQUARES[start]):
            child = context.child(move)
            if (play(rival, take).is_checkmate() and child.is_legal(take) and not play(child, take).is_checkmate()
                    and child.attacks_mask(end) & chess.BB_SQUARES[start]):
                yield Explanation(move, "bishop_retreats_under_pawn_cover_preventing_queen_knight_mate",
                                  ("The queen could take the bishop with mate under knight cover."
                                   " The bishop retreats to a pawn-defended square and guards the mating square.",),
                                  bindings=(("mating_square", start),), lines=((move, take),))


@rule(moves=moves_by(chess.QUEEN, from_mask=chess.BB_BACKRANKS, to_mask=chess.BB_BACKRANKS, capture=False))
def queen_behind_center_pawn_covering_flank(context, moves):
    board = context.board
    us = board.turn
    king = board.king(us)
    if not chess.BB_KING_ATTACKS[king] & board.pieces_mask(chess.BISHOP, us):
        return
    pawns = board.pieces_mask(chess.PAWN, us) & (chess.BB_FILE_D | chess.BB_FILE_E)
    wing = (chess.BB_FILE_G | chess.BB_FILE_H) & (chess.BB_RANK_4 | chess.BB_RANK_5)
    for move in moves:
        start, end = move.from_square, move.to_square
        targets = context.child(move).attacks_mask(end)
        shared = targets & board.attacks_mask(start) & pawns & chess.BB_FILES[chess.square_file(end)]
        if (shared and targets & wing & chess.BB_FILE_G and targets & wing & chess.BB_FILE_H
                and not context.captures_on_landing(move)):
            yield Explanation(move, "queen_retains_central_pawn_cover_and_guards_kingside_diagonal",
                              ("The queen keeps a central pawn defended from behind"
                               " and gains a diagonal to both kingside files.",),
                              bindings=(("pawn", chess.lsb(shared)),), lines=((move,),))


@rule(moves=moves_by(chess.KING, from_mask=chess.BB_F1 | chess.BB_F8, to_mask=chess.BB_G2 | chess.BB_G7))
def king_leaves_file_of_queen_check(context, moves):
    board = context.board
    us = board.turn
    if board.is_check() or board.pieces_mask(chess.PAWN, us) & chess.BB_FILE_F:
        return
    for move in moves:
        if not (board.attackers_mask(us, move.to_square) & board.queens
                or board.pieces_mask(chess.KNIGHT, us) & chess.BB_KING_ATTACKS[move.to_square]):
            continue
        opponent = play(board, chess.Move.null())
        for check in opponent.generate_legal_moves(from_mask=opponent.queens, to_mask=chess.BB_FILE_F):
            if (opponent.gives_check(check) and opponent.attackers_mask(not us, check.to_square) & board.bishops
                    and not any(play(opponent, check).generate_legal_captures(to_mask=chess.BB_SQUARES[check.to_square]))
                    and context.child(move).is_legal(check) and not context.child(move).gives_check(check)):
                yield Explanation(move, "king_leaves_f_file_before_bishop_backed_queen_check",
                                  ("The king steps away before a bishop-backed queen check down the f-file.",),
                                  lines=((move, check),))


@rule(moves=moves_by(chess.BISHOP, target=chess.PAWN, to_mask=chess.BB_FILE_H))
def bishop_sacrifice_opens_file_to_king(context, moves):
    board = context.board
    us = board.turn
    king = board.king(not us)
    if not chess.BB_SQUARES[king] & chess.BB_FILE_G:
        return
    for move in moves:
        end = move.to_square
        if not chess.BB_PAWN_ATTACKS[not us][end] & chess.BB_SQUARES[move.from_square]:
            continue
        for take in context.captures_on_landing(move):
            if not chess.BB_SQUARES[take.from_square] & board.pawns & chess.BB_FILE_G:
                continue
            after = play(context.child(move), take)
            for check in after.generate_legal_moves(from_mask=after.rooks, to_mask=chess.BB_FILE_G):
                if (after.gives_check(check) and not any(play(after, check).generate_legal_captures(
                        to_mask=chess.BB_SQUARES[check.to_square]))):
                    yield Explanation(move, "chased_bishop_takes_h_pawn_opening_rook_check_after_recapture",
                                      ("The attacked bishop takes the h-pawn. Recapturing with the g-pawn"
                                       " would open the g-file for a rook check.",), lines=((move, take, check),))


@rule(moves=moves_by(chess.KING, to_mask=chess.BB_CORNERS, capture=False))
def step_off_rook_pin(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        start, end = move.from_square, move.to_square
        for pawn in chess.scan_forward(chess.BB_KING_ATTACKS[start] & chess.BB_KING_ATTACKS[end]
                                       & board.pieces_mask(chess.PAWN, us)):
            if (board.is_pinned(us, pawn) and board.attackers_mask(not us, pawn) & board.rooks
                    and not context.child(move).is_pinned(us, pawn)):
                yield Explanation(move, "king_enters_corner_freeing_shelter_pawn_from_rook_pin",
                                  ("The king enters the corner, freeing the shelter pawn from a rook pin"
                                   " while keeping it defended.",), bindings=(("pawn", pawn),), lines=((move,),))
