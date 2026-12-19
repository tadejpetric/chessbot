"""Access to third-rank pawns from the c-file or a neighboring open file."""

import chess

from ..core import Context, Explanation
from ..geometry import exchange_on, play
from ..queries import moves_by
from ..registry import rule


def invade_from_c_file(context):
    board = context.board
    us = board.turn
    third = chess.BB_RANK_6 if us else chess.BB_RANK_3
    pawns = board.pieces_mask(chess.PAWN, not us) & third
    if not pawns & chess.BB_FILE_E:
        return
    target = chess.lsb(pawns & chess.BB_FILE_E)
    if board.attackers_mask(not us, target) & board.pawns:
        return
    for move in context.query(moves_by(chess.ROOK, from_mask=chess.BB_FILE_C, to_mask=third, capture=False)):
        end = move.to_square
        child = context.child(move)
        targets = child.attacks_mask(end) & third & pawns
        if not targets & chess.BB_FILE_E or exchange_on(child, end)[0]:
            continue
        lines = []
        for take in context.captures_on_landing(move):
            after = play(child, take)
            for back in after.generate_legal_captures(to_mask=chess.BB_SQUARES[end]):
                if not exchange_on(play(after, back), end)[0]:
                    lines.append((move, take, back))
                    break
            else:
                break
        else:
            yield move, chess.lsb(targets & chess.BB_FILE_E), tuple(lines) or ((move,),)


@rule(moves=moves_by(chess.ROOK, from_mask=chess.BB_FILE_C, capture=False))
def attack_pawn_from_c_file(context, moves):
    for move, pawn, lines in invade_from_c_file(context):
        yield Explanation(move, "rook_enters_third_rank_from_c_file_attacking_e_pawn",
                          ("The rook enters safely on the c-file. No pawn guards the e-pawn against the attack from the side.",),
                          bindings=(("pawn", pawn),), lines=lines)


@rule(moves=moves_by(chess.ROOK, target=chess.ROOK, to_mask=chess.BB_BACKRANKS))
def exchange_rooks_before_invasion(context, moves):
    board = context.board
    us = board.turn
    third = chess.BB_RANK_6 if us else chess.BB_RANK_3
    if not board.pieces_mask(chess.ROOK, us) & chess.BB_FILE_C:
        return
    for move in moves:
        if not chess.BB_SQUARES[move.from_square] & third or exchange_on(context.child(move), move.to_square)[0] > 5:
            continue
        takes = context.captures_on_landing(move)
        if len(takes) != 1 or board.piece_type_at(takes[0].from_square) != chess.KING:
            continue
        after = play(context.child(move), takes[0])
        for _, pawn, lines in invade_from_c_file(Context(after)):
            yield Explanation(move, "rook_exchange_draws_king_back_before_other_rook_invades_third",
                              ("Only the king can retake on the back rank. The other rook"
                               " can then enter the third rank and attack the e-pawn.",),
                              bindings=(("pawn", pawn),), lines=tuple((move, takes[0], *line) for line in lines))


@rule(moves=moves_by(chess.ROOK, from_mask=chess.BB_FILE_C & chess.BB_BACKRANKS,
                     to_mask=chess.BB_FILE_A, capture=False))
def route_to_third_via_open_a_file(context, moves):
    board = context.board
    us = board.turn
    c, a = (chess.C6, chess.A6) if us else (chess.C3, chess.A3)
    for move in moves:
        direct = chess.Move(move.from_square, c)
        if (not board.is_legal(direct) or board.is_capture(direct)
                or not board.attackers_mask(not us, c) & board.queens or not exchange_on(context.child(direct), c)[0]):
            continue
        child = context.child(move)
        if (child.attacks_mask(move.to_square) & chess.BB_SQUARES[a] and not child.is_attacked_by(not us, a)
                and not context.captures_on_landing(move)):
            yield Explanation(move, "rook_switches_to_a_file_around_queen_control_of_third_rank_entry",
                              ("The queen prevents a safe invasion on the c-file."
                               " The rook switches to the open a-file with an unguarded entry on the same rank.",),
                              bindings=(("blocked", c), ("entry", a)), lines=((move,),))


@rule(moves=moves_by(chess.ROOK, from_mask=chess.BB_BACKRANKS & chess.BB_FILE_B,
                     to_mask=chess.BB_FILE_C, capture=False))
def contest_c_file_preserving_bishop_guard(context, moves):
    board = context.board
    us = board.turn
    home = chess.BB_RANK_1 if us else chess.BB_RANK_8
    for move in moves:
        end = move.to_square
        for take in context.captures_on_landing(move):
            if board.piece_type_at(take.from_square) != chess.ROOK:
                continue
            after = play(context.child(move), take)
            for back in after.generate_legal_captures(from_mask=after.rooks & home, to_mask=chess.BB_SQUARES[end]):
                for bishop in chess.scan_forward(board.attacks_mask(back.from_square) & board.pieces_mask(chess.BISHOP, us)):
                    if board.attackers_mask(not us, bishop) & board.rooks:
                        yield Explanation(move, "b_file_rook_contests_open_c_file_while_other_rook_guards_bishop",
                                          ("The nearer rook contests the c-file, keeping its partner behind"
                                           " a bishop under rook attack. The second rook can also recapture.",),
                                          bindings=(("bishop", bishop),), lines=((move, take, back),))


@rule(moves=moves_by(chess.QUEEN, target=chess.PAWN))
def queen_capture_with_bishop_behind(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        for take in context.captures_on_landing(move):
            if board.piece_type_at(take.from_square) != chess.QUEEN:
                continue
            after = play(context.child(move), take)
            for back in after.generate_legal_captures(from_mask=after.bishops, to_mask=chess.BB_SQUARES[end]):
                if (chess.between(back.from_square, end) & chess.BB_SQUARES[move.from_square]
                        and not exchange_on(play(after, back), end)[0] and not exchange_on(context.child(move), end)[0]):
                    yield Explanation(move, "queen_wins_pawn_with_bishop_behind_on_same_diagonal",
                                      ("The queen takes a pawn on its bishop's diagonal."
                                       " A queen exchange leaves the bishop able to recapture safely.",),
                                      lines=((move, take, back),))


@rule(moves=moves_by(chess.QUEEN, target=chess.PAWN))
def queen_offers_trade_with_bishop_tempo(context, moves):
    board = context.board
    us = board.turn
    seventh = chess.BB_RANK_7 if us else chess.BB_RANK_2
    for move in moves:
        end = move.to_square
        if not seventh & chess.BB_SQUARES[end] or exchange_on(context.child(move), end)[0]:
            continue
        for take in context.captures_on_landing(move):
            if board.piece_type_at(take.from_square) != chess.QUEEN:
                continue
            after = play(context.child(move), take)
            for back in after.generate_legal_captures(from_mask=after.bishops, to_mask=chess.BB_SQUARES[end]):
                final = play(after, back)
                targets = final.attacks_mask(end) & board.pieces_mask(chess.ROOK, not us)
                if targets and not exchange_on(final, end)[0]:
                    yield Explanation(move, "queen_takes_on_seventh_with_bishop_recapture_attacking_rook",
                                      ("The queen takes a pawn on the seventh. Trading queens would let the bishop attack a rook.",),
                                      lines=((move, take, back),), bindings=(("rook", chess.lsb(targets)),))


@rule(moves=moves_by(chess.QUEEN, target=chess.PAWN))
def queen_avoids_bishop_recapture(context, moves):
    board = context.board
    us = board.turn
    bishops = board.pieces_mask(chess.BISHOP, not us)
    if chess.popcount(bishops) < 2:
        return
    for move in moves:
        start, end = move.from_square, move.to_square
        child = context.child(move)
        targets = child.attacks_mask(end) & bishops
        if chess.popcount(targets) < 2 or exchange_on(child, end)[0]:
            continue
        for trade in board.generate_legal_captures(from_mask=chess.BB_SQUARES[start], to_mask=board.queens):
            after = play(board, trade)
            for back in after.generate_legal_captures(from_mask=targets, to_mask=chess.BB_SQUARES[trade.to_square]):
                if not exchange_on(play(after, back), trade.to_square)[0]:
                    yield Explanation(move, "queen_takes_pawn_attacking_two_bishops_instead_of_trading",
                                      ("The queen takes a pawn attacking both bishops. One could recapture in the alternative queen trade.",),
                                      lines=((move,), (trade, back)), bindings=(("defender", back.from_square),))


@rule(moves=moves_by(chess.BISHOP, from_mask=chess.BB_BACKRANKS, capture=False))
def bishop_defends_queen_target(context, moves):
    board = context.board
    us = board.turn
    queens = board.pieces_mask(chess.QUEEN, not us)
    if not queens:
        return
    for move in moves:
        end = move.to_square
        child = context.child(move)
        targets = child.attacks_mask(end)
        rooks = targets & board.pieces_mask(chess.ROOK, us) & ~chess.BB_BACKRANKS
        if not rooks or context.captures_on_landing(move):
            continue
        for pawn in chess.scan_forward(targets & board.pieces_mask(chess.PAWN, us)):
            if not board.attackers_mask(us, pawn) & board.queens:
                continue
            file = chess.BB_FILES[chess.square_file(pawn)]
            for queen in chess.scan_forward(board.attackers_mask(not us, pawn) & queens & file):
                if not board.attackers_mask(not us, queen) & board.rooks & file:
                    continue
                take = chess.Move(queen, pawn)
                back = chess.Move(end, pawn)
                if child.is_legal(take) and play(child, take).is_legal(back):
                    yield Explanation(move, "bishop_develops_to_back_rook_and_guard_pawn_against_heavy_pieces",
                                      ("The bishop supports the advanced rook and can take over from its queen in defending a pawn against queen and rook.",),
                                      lines=((move, take, back),))
