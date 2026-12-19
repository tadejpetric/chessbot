"""Interposition, deflection and queen trades when the rooks meet on the king's flank."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import moves_by
from ..registry import rule


def opposite_rooks(board, square):
    return board.attacks_mask(square) & board.pieces_mask(chess.ROOK, not board.color_at(square))


@rule(moves=moves_by(chess.QUEEN, capture=False, check=True))
def queen_check_and_second_target(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        child = context.child(move)
        if context.captures_on_landing(move) or not child.checkers_mask() & chess.BB_SQUARES[end]:
            continue
        targets = child.attacks_mask(end)
        bishops = targets & board.pieces_mask(chess.BISHOP, not us)
        if bishops and chess.BB_SQUARES[end] & chess.BB_BACKRANKS:
            yield Explanation(move, "queen_back_rank_check_attacks_bishop",
                              ("The queen checks along the back rank while attacking a bishop.",),
                              bindings=(("bishop", chess.lsb(bishops)),))
        for rook in chess.scan_forward(targets & board.pieces_mask(chess.ROOK, us)):
            if (opposite_rooks(child, rook) and not board.attacks_mask(move.from_square) & chess.BB_SQUARES[rook]
                    and chess.square_file(rook) != chess.square_file(end)):
                yield Explanation(move, "queen_checks_and_reinforces_rook_facing_rook",
                                  ("The queen gives check and adds a defender to a rook facing another rook.",),
                                  bindings=(("rook", rook),))


@rule(moves=moves_by(chess.ROOK, capture=False))
def oppose_rook_and_cover_shelter(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        if not chess.BB_KING_ATTACKS[board.king(us)] & chess.BB_SQUARES[end]:
            continue
        child = context.child(move)
        pawns = child.attacks_mask(end) & board.pieces_mask(chess.PAWN, us)
        attacked = [s for s in chess.scan_forward(pawns) if child.attackers_mask(not us, s) & board.queens]
        if len(attacked) >= 2 and opposite_rooks(child, end):
            yield Explanation(move, "rook_opposes_rook_and_guards_two_queen_targets",
                              ("The rook meets the invading rook beside its king and guards two pawns against the queen.",),
                              bindings=tuple(("pawn", s) for s in attacked))


@rule(moves=moves_by(chess.ROOK, capture=False, check=True, to_mask=chess.BB_BACKRANKS))
def rook_check_against_screened_rook(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        child = context.child(move)
        if context.captures_on_landing(move) or not child.checkers_mask() & chess.BB_SQUARES[end]:
            continue
        for rook in chess.scan_forward(board.pieces_mask(chess.ROOK, not us) & chess.BB_BACKRANKS):
            screen = chess.between(rook, end) & child.occupied
            if (chess.square_rank(rook) == chess.square_rank(end) and chess.popcount(screen) == 1
                    and screen & board.pieces_mask(chess.BISHOP, not us)):
                yield Explanation(move, "back_rank_rook_check_screened_from_corner_rook_by_bishop",
                                  ("A bishop blocks its own rook from taking the checking rook on the back rank.",),
                                  bindings=(("bishop", chess.lsb(screen)), ("rook", rook)))


@rule(moves=moves_by(chess.KNIGHT, capture=False, to_mask=chess.BB_BACKRANKS))
def knight_blocks_rook_check(context, moves):
    board = context.board
    us = board.turn
    if not board.checkers_mask() & board.rooks:
        return
    for move in moves:
        end = move.to_square
        rooks = board.attackers_mask(us, end) & board.rooks
        if not rooks or not chess.BB_KNIGHT_ATTACKS[end] & board.pieces_mask(chess.PAWN, us):
            continue
        for take in context.captures_on_landing(move):
            if not chess.BB_SQUARES[take.from_square] & board.checkers_mask():
                continue
            after = play(context.child(move), take)
            for back in after.generate_legal_captures(from_mask=rooks, to_mask=chess.BB_SQUARES[end]):
                yield Explanation(move, "knight_blocks_rook_check_with_rook_recapture",
                                  ("The knight blocks the check under rook cover and guards a pawn.",),
                                  lines=((move, take, back),))


@rule(moves=moves_by(chess.ROOK, target=chess.PAWN, from_mask=chess.BB_FILE_F, to_mask=chess.BB_FILE_F))
def rook_takes_below_rook(context, moves):
    board = context.board
    for move in moves:
        end = move.to_square
        for take in context.captures_on_landing(move):
            if board.piece_type_at(take.from_square) != chess.ROOK:
                continue
            after = play(context.child(move), take)
            for back in after.generate_legal_captures(from_mask=after.queens, to_mask=chess.BB_SQUARES[end]):
                if (chess.square_file(back.from_square) != chess.square_file(end)
                        and not any(play(after, back).generate_legal_captures(to_mask=chess.BB_SQUARES[end]))):
                    yield Explanation(move, "rook_takes_f_pawn_with_safe_diagonal_queen_recapture",
                                      ("After the rook takes the f-pawn, a rook exchange lets the queen recapture on the diagonal.",),
                                      lines=((move, take, back),))


@rule(moves=moves_by(chess.QUEEN, capture=False))
def queen_behind_rook_exchange(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        child = context.child(move)
        targets = child.attacks_mask(end)
        allies = targets & board.pieces_mask(chess.ROOK, us)
        for rook in chess.scan_forward(targets & board.pieces_mask(chess.ROOK, not us)):
            if not opposite_rooks(child, rook) & allies:
                continue
            for queen in child.pieces(chess.QUEEN, not us):
                if chess.between(end, queen) & child.occupied == chess.BB_SQUARES[rook]:
                    yield Explanation(move, "queen_pins_rook_to_queen_and_supports_rook_exchange",
                                      ("The queen attacks the rook in front of its queen while defending the opposing rook's exchange target.",),
                                      bindings=(("rook", rook), ("queen", queen)))


@rule(moves=moves_by(chess.QUEEN, capture=False))
def queen_trade_next_to_king(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        if not chess.BB_KING_ATTACKS[board.king(us)] & chess.BB_SQUARES[end]:
            continue
        for take in context.captures_on_landing(move):
            if board.piece_type_at(take.from_square) != chess.QUEEN:
                continue
            after = play(context.child(move), take)
            replies = tuple(after.generate_legal_captures(to_mask=chess.BB_SQUARES[end]))
            if not any(m.from_square == board.king(us) for m in replies):
                continue
            for back in replies:
                if board.piece_type_at(back.from_square) == chess.ROOK and board.is_check():
                    child = play(after, back)
                    for swap in child.generate_legal_captures(from_mask=child.rooks, to_mask=chess.BB_SQUARES[end]):
                        final = play(child, swap)
                        capture = chess.Move(board.king(us), end)
                        if final.is_legal(capture):
                            yield Explanation(move, "queen_blocks_check_offering_both_heavy_piece_trades",
                                              ("Blocking with the queen permits a queen trade, then a rook trade ending in a king capture.",),
                                              lines=((move, take, back, swap, capture),))
                if (board.piece_type_at(back.from_square) == chess.BISHOP and not board.rooks
                        and not board.is_check()):
                    yield Explanation(move, "offer_queen_trade_with_king_and_bishop_recaptures",
                                      ("The queen offers a trade beside the king with two legal recaptures.",),
                                      lines=tuple((move, take, m) for m in replies))


@rule(moves=moves_by(chess.KING, target=chess.QUEEN))
def king_completes_queen_trade_by_knight(context, moves):
    board = context.board
    us = board.turn
    if board.rooks:
        return
    for move in moves:
        child = context.child(move)
        knights = chess.BB_KING_ATTACKS[move.to_square] & board.pieces_mask(chess.KNIGHT, us)
        if knights and child.attacks_mask(move.to_square) & board.pieces_mask(chess.BISHOP, us):
            yield Explanation(move, "king_takes_queen_guarding_both_minors",
                              ("The king takes the queen and covers a bishop and a knight.",),
                              lines=((move,),))
