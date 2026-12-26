"""Drawing away a fianchetto bishop and using the opened diagonal."""

import chess

from ..core import Context, Explanation
from ..geometry import exchange_on, play
from ..queries import CENTER, in_check, moves_by
from ..registry import rule


def attacks_rook_through_vacated_square(context):
    board = context.board
    us = board.turn
    if not board.pieces_mask(chess.ROOK, not us) & chess.BB_BACKRANKS:
        return
    for move in context.query(moves_by(chess.BISHOP, to_mask=chess.BB_FILE_H, capture=False)):
        end = move.to_square
        if context.captures_on_landing(move):
            continue
        targets = context.child(move).attacks_mask(end) & board.pieces_mask(chess.ROOK, not us)
        for rook in chess.scan_forward(targets & chess.BB_BACKRANKS):
            through = chess.between(rook, end)
            if through.bit_count() == 1 and through & chess.BB_FILE_G & chess.BB_KING_ATTACKS[board.king(not us)]:
                yield move, rook, chess.lsb(through)


@rule()
def bishop_attacks_rook_through_fianchetto_square(context):
    for move, rook, square in attacks_rook_through_vacated_square(context):
        yield Explanation(move, "bishop_attacks_rook_through_vacant_fianchetto_square",
                          ("The bishop enters safely on the h-file and attacks the rook"
                           " through the vacant square beside the king.",),
                          bindings=(("rook", rook), ("entry", square)), lines=((move,),))


@rule(moves=moves_by(chess.KNIGHT, target=chess.KNIGHT, check=True))
def exchange_opens_rook_attack(context, moves):
    board = context.board
    us = board.turn
    if not board.pieces_mask(chess.BISHOP, us):
        return
    for move in moves:
        child = context.child(move)
        for take in context.captures_on_landing(move):
            if not chess.BB_SQUARES[take.from_square] & board.bishops & chess.BB_FILE_G:
                continue
            after = play(child, take)
            for attack, rook, square in attacks_rook_through_vacated_square(Context(after)):
                if square == take.from_square:
                    yield Explanation(move, "checking_knight_exchange_draws_bishop_from_diagonal_to_rook",
                                      ("The knight exchange gives check. A bishop recapture opens"
                                       " the diagonal for a bishop attack on the rook.",),
                                      bindings=(("rook", rook), ("entry", square)), lines=((move, take, attack),))


@rule(when=in_check)
def bishop_recaptures_to_spare_pawn_structure(context):
    board = context.board
    us = board.turn
    for move in context.query(moves_by(chess.BISHOP, target=chess.KNIGHT)):
        end = move.to_square
        if (not board.checkers_mask() & chess.BB_SQUARES[end]
                or context.captures_on_landing(move)):
            continue
        file = chess.BB_FILES[chess.square_file(end)]
        if not file & board.pieces_mask(chess.PAWN, us):
            continue
        for pawn in board.generate_legal_captures(from_mask=board.pawns, to_mask=chess.BB_SQUARES[end]):
            yield Explanation(move, "bishop_takes_checking_knight_avoiding_doubled_pawns",
                              ("The bishop removes the checking knight. A pawn capture"
                               " on the same square would double the pawns.",), lines=((move,), (pawn,)))


@rule(moves=moves_by(chess.QUEEN, from_mask=chess.BB_BACKRANKS, capture=False))
def queen_backs_advanced_bishop(context, moves):
    board = context.board
    us = board.turn
    advanced = board.pieces_mask(chess.BISHOP, us) & chess.BB_FILE_H & (chess.BB_RANK_6 if us else chess.BB_RANK_3)
    if not advanced:
        return
    for move in moves:
        end = move.to_square
        if abs(end - move.from_square) != 8 or context.captures_on_landing(move):
            continue
        for bishop in chess.scan_forward(context.child(move).attacks_mask(end) & advanced):
            if board.attacks_mask(bishop) & chess.BB_KING_ATTACKS[board.king(not us)] & chess.BB_FILE_G:
                yield Explanation(move, "queen_steps_up_backing_advanced_bishop_by_fianchetto_square",
                                  ("The queen steps off the back rank to support the advanced bishop"
                                   " along its route into the king's shelter.",),
                                  bindings=(("bishop", bishop),), lines=((move,),))


@rule(moves=moves_by(chess.KNIGHT, capture=False, to_mask=CENTER))
def knight_between_bishops(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        start, end = move.from_square, move.to_square
        if not board.attackers_mask(not us, start) & board.bishops or context.captures_on_landing(move):
            continue
        child = context.child(move)
        if not child.attackers_mask(us, end) & board.bishops:
            continue
        for push in child.generate_legal_moves(from_mask=child.pawns):
            if child.is_capture(push) or not chess.BB_PAWN_ATTACKS[not us][push.to_square] & chess.BB_SQUARES[end]:
                continue
            after = play(child, push)
            for jump in after.generate_legal_moves(from_mask=chess.BB_SQUARES[end], to_mask=~after.occupied):
                targets = chess.BB_KNIGHT_ATTACKS[jump.to_square] & after.pieces_mask(chess.BISHOP, not us)
                if targets and after.attackers_mask(us, jump.to_square) & after.pawns:
                    yield Explanation(move, "knight_evades_bishop_with_route_to_counterattack_after_pawn_push",
                                      ("The knight leaves the bishop attack for a bishop-guarded central square."
                                       " A pawn chase would allow a jump with pawn support attacking a bishop.",),
                                      bindings=(("target", chess.lsb(targets)),), lines=((move, push, jump),))


@rule(moves=moves_by(chess.BISHOP, capture=False, to_mask=chess.BB_CORNERS))
def bishop_retreats_past_contested_square(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        start, end = move.from_square, move.to_square
        if not board.attackers_mask(not us, start) & board.knights or context.captures_on_landing(move):
            continue
        path = chess.between(start, end) & chess.BB_KING_ATTACKS[board.king(us)]
        for square in chess.scan_forward(path):
            short = chess.Move(start, square)
            if not board.is_legal(short):
                continue
            child = context.child(short)
            for take in child.generate_legal_captures(from_mask=child.bishops, to_mask=chess.BB_SQUARES[square]):
                after = play(child, take)
                for back in after.generate_legal_captures(from_mask=after.kings, to_mask=chess.BB_SQUARES[square]):
                    yield Explanation(move, "bishop_evades_knight_into_corner_beyond_bishop_exchange",
                                      ("The bishop retreats all the way to the corner. Stopping beside"
                                       " the king would allow the other bishop to exchange there.",),
                                      bindings=(("contested", square),), lines=((move,), (short, take, back)))


@rule(moves=moves_by(chess.BISHOP, capture=False, from_mask=chess.BB_CORNERS))
def corner_bishop_attacks_knight(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        if not board.attackers_mask(us, end) & board.pawns or context.captures_on_landing(move):
            continue
        knights = context.child(move).attacks_mask(end) & board.pieces_mask(chess.KNIGHT, not us)
        for knight in chess.scan_forward(knights):
            if chess.BB_KNIGHT_ATTACKS[knight] & chess.BB_KING_ATTACKS[board.king(us)] & board.pieces_mask(chess.PAWN, us):
                yield Explanation(move, "corner_bishop_returns_under_pawn_cover_attacking_knight_near_king",
                                  ("The bishop returns from the corner under pawn cover, attacking"
                                   " a knight that threatens a pawn beside the king.",),
                                  bindings=(("knight", knight),), lines=((move,),))


@rule(moves=moves_by(chess.KNIGHT, capture=False, to_mask=CENTER))
def knight_returns_for_bishop_exchange(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        start, end = move.from_square, move.to_square
        bishops = board.attackers_mask(not us, start) & board.bishops & chess.BB_KNIGHT_ATTACKS[end]
        if not bishops:
            continue
        for take in context.captures_on_landing(move):
            if board.piece_type_at(take.from_square) != chess.BISHOP:
                continue
            after = play(context.child(move), take)
            for back in after.generate_legal_captures(from_mask=after.bishops & chess.BB_FILE_G,
                                                      to_mask=chess.BB_SQUARES[end]):
                if not any(play(after, back).generate_legal_captures(to_mask=chess.BB_SQUARES[end])):
                    yield Explanation(move, "knight_counterattacks_bishop_with_fianchetto_bishop_recapture",
                                      ("The knight attacks its pursuer. If the other bishop takes it,"
                                       " the fianchetto bishop can recapture safely in the center.",),
                                      lines=((move, take, back),))


def backed_challenges(board, bishop, queen):
    """Can this bishop invite an exchange at the edge of the king's shelter?"""
    them = not board.turn
    targets = board.pieces_mask(chess.BISHOP, them) & chess.BB_KING_ATTACKS[board.king(them)]
    if not targets:
        return
    edges = chess.BB_FILE_A | chess.BB_FILE_H
    for offer in board.generate_legal_moves(from_mask=chess.BB_SQUARES[bishop], to_mask=edges & ~board.occupied):
        end = offer.to_square
        if chess.between(queen, end) & board.occupied != chess.BB_SQUARES[bishop]:
            continue
        child = play(board, offer)
        for take in child.generate_legal_captures(from_mask=targets, to_mask=chess.BB_SQUARES[end]):
            after = play(child, take)
            back = chess.Move(queen, end)
            if after.is_legal(back) and not exchange_on(play(after, back), end)[0]:
                yield offer, take, back


@rule(moves=moves_by(chess.QUEEN, capture=False, check=False))
def align_behind_challenging_bishop(context, moves):
    board = context.board
    us = board.turn
    shelter = chess.BB_KING_ATTACKS[board.king(not us)]
    if not (board.pieces_mask(chess.BISHOP, not us) & shelter and board.pieces_mask(chess.BISHOP, us)):
        return
    for move in moves:
        end = move.to_square
        child = context.child(move)
        diagonal = child.attacks_mask(end) & chess.BB_DIAG_ATTACKS[end][0]
        for bishop in chess.scan_forward(diagonal & board.pieces_mask(chess.BISHOP, us)):
            if exchange_on(child, end)[0]:
                continue
            # This tests a threat. Keep the hypothetical pass out of the replay.
            ready = play(child, chess.Move.null())
            for offer, take, _ in backed_challenges(ready, bishop, end):
                yield Explanation(move, "queen_lines_up_for_bishop_exchange_beside_king",
                                  ("From behind the bishop the queen can retake on the edge"
                                   " if the opposing king's bishop accepts the exchange.",),
                                  lines=((move,),), bindings=(("bishop", bishop), ("entry", offer.to_square),
                                                              ("defender", take.from_square)))


@rule(moves=moves_by(chess.BISHOP, capture=False, to_mask=chess.BB_FILE_A | chess.BB_FILE_H))
def offer_exchange_under_queen_cover(context, moves):
    board = context.board
    us = board.turn
    for bishop in {move.from_square for move in moves}:
        for queen in chess.scan_forward(board.attackers_mask(us, bishop) & board.queens):
            for line in backed_challenges(board, bishop, queen):
                yield Explanation(line[0], "bishop_challenges_king_defender_with_safe_queen_recapture",
                                  ("The bishop challenges the king's defender. A bishop capture"
                                   " lets the queen enter on the same diagonal.",), lines=(line,))


@rule(moves=moves_by(chess.PAWN, capture=False))
def guard_entry_on_battery_diagonal(context, moves):
    board = context.board
    us = board.turn
    if not board.pieces_mask(chess.BISHOP, us) & chess.BB_KING_ATTACKS[board.king(us)]:
        return
    for bishop in board.pieces(chess.BISHOP, not us):
        for queen in chess.scan_forward(board.attackers_mask(not us, bishop) & board.queens):
            entries = board.attacks_mask(bishop) & ~board.occupied & chess.BB_DIAG_ATTACKS[queen][0]
            for move in moves:
                guarded = chess.BB_PAWN_ATTACKS[us][move.to_square] & entries
                if not guarded:
                    continue
                child = context.child(move)
                if not next(backed_challenges(child, bishop, queen), None):
                    continue
                for jump in child.generate_legal_moves(from_mask=child.knights, to_mask=guarded):
                    back = chess.Move(move.to_square, jump.to_square)
                    if play(child, jump).is_legal(back):
                        yield Explanation(move, "pawn_covers_knight_entry_on_queen_bishop_diagonal",
                                          ("The queen backs a bishop challenge beside the king."
                                           " The pawn can take a knight joining that diagonal.",),
                                          lines=((move, jump, back),))
