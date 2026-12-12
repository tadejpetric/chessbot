"""Attacks and defensive duties on the long diagonal of a queen and bishop."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import EDGE_FILES, moves_by
from ..registry import rule


@rule(moves=moves_by(chess.BISHOP, capture=False))
def bishop_faces_two_knights(context, moves):
    board = context.board
    us = board.turn
    knights = board.pieces_mask(chess.KNIGHT, not us)
    if not (knights & chess.BB_BACKRANKS and knights & ~chess.BB_BACKRANKS):
        return
    for move in moves:
        end = move.to_square
        if context.captures_on_landing(move):
            continue
        for knight in chess.scan_forward(context.child(move).attacks_mask(end) & knights):
            if board.is_attacked_by(not us, knight):
                continue
            for other in chess.scan_forward(knights & chess.BB_BACKRANKS):
                if chess.between(end, other) & context.child(move).occupied == chess.BB_SQUARES[knight]:
                    yield Explanation(move, "bishop_attacks_loose_knight_in_front_of_other_knight",
                                      ("The bishop attacks an undefended knight with a second knight"
                                       " farther down the diagonal.",),
                                      bindings=(("target", knight), ("behind", other)), lines=((move,),))


@rule(moves=moves_by(chess.ROOK, capture=False, from_mask=chess.BB_CORNERS, to_mask=chess.BB_BACKRANKS))
def rook_defends_loose_knight_from_behind(context, moves):
    board = context.board
    us = board.turn
    knights = board.pieces_mask(chess.KNIGHT, us) & ~chess.BB_BACKRANKS
    for move in moves:
        end = move.to_square
        file = chess.BB_FILES[chess.square_file(end)]
        child = context.child(move)
        for knight in chess.scan_forward(child.attacks_mask(end) & file & knights):
            if board.is_attacked_by(us, knight) or context.captures_on_landing(move):
                continue
            for take in child.generate_legal_captures(from_mask=child.bishops, to_mask=chess.BB_SQUARES[knight]):
                after = play(child, take)
                back = chess.Move(end, knight)
                if after.is_legal(back) and not any(play(after, back).generate_legal_captures(to_mask=chess.BB_SQUARES[knight])):
                    yield Explanation(move, "corner_rook_guards_loose_knight_against_bishop",
                                      ("The rook guards the loose knight from behind. If the bishop takes,"
                                       " the rook can take back safely.",), lines=((move, take, back),))


@rule(moves=moves_by(chess.BISHOP, capture=False, to_mask=EDGE_FILES))
def bishop_switches_to_rook(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        start, end = move.from_square, move.to_square
        if context.captures_on_landing(move):
            continue
        child = context.child(move)
        for knight in chess.scan_forward(board.attacks_mask(start) & board.pieces_mask(chess.KNIGHT, not us)):
            defenders = board.attackers_mask(not us, knight)
            if (defenders.bit_count() == 1 and defenders & board.rooks & child.attacks_mask(end)
                    and defenders & chess.BB_BACKRANKS):
                yield Explanation(move, "bishop_switches_attack_from_knight_to_defending_rook",
                                  ("The bishop moves to the edge to attack the back-rank rook"
                                   " that justifies leaving the knight on its square.",),
                                  bindings=(("knight", knight), ("rook", chess.lsb(defenders))), lines=((move,),))


@rule(moves=moves_by(chess.BISHOP, target=chess.KNIGHT))
def bishop_takes_under_queen_cover(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        child = context.child(move)
        queens = child.attackers_mask(us, end) & board.queens & chess.BB_DIAG_ATTACKS[end][0]
        if not queens:
            continue
        rook_lines = []
        for back in context.captures_on_landing(move):
            if child.piece_type_at(back.from_square) != chess.ROOK:
                continue
            after = play(child, back)
            for take in after.generate_legal_captures(from_mask=queens, to_mask=chess.BB_SQUARES[end]):
                rook_lines.append((move, back, take))
        if not rook_lines:
            continue
        if exchange_on(child, end)[0] == 0:
            yield Explanation(move, "bishop_wins_knight_with_queen_answer_to_rook_recapture",
                              ("The bishop takes a knight. The queen behind it can capture a recapturing rook."
                               " The opponent gains nothing by continuing captures on this square.",),
                              lines=tuple(rook_lines))
        elif chess.BB_SQUARES[end] & chess.BB_BACKRANKS and len({line[1] for line in rook_lines}) == 2:
            yield Explanation(move, "queen_backed_bishop_exchanges_for_knight_between_rooks",
                              ("The bishop takes a back-rank knight between two rooks."
                               " Both rooks can recapture where the queen is also trained.",), lines=tuple(rook_lines))


@rule(moves=moves_by(chess.BISHOP, capture=False))
def preserve_knight_defense_by_moving_attacked_bishop(context, moves):
    board = context.board
    us = board.turn
    own_knights = board.pieces_mask(chess.KNIGHT, us)
    their_knights = board.pieces_mask(chess.KNIGHT, not us)
    if not (own_knights and their_knights and board.pieces_mask(chess.BISHOP, us).bit_count() >= 2):
        return
    for move in moves:
        start, end = move.from_square, move.to_square
        attackers = board.attackers_mask(not us, start) & their_knights
        if not attackers or exchange_on(context.child(move), end)[0]:
            continue
        child = context.child(move)
        for other in board.generate_legal_captures(from_mask=board.bishops, to_mask=attackers):
            if other.from_square == start:
                continue
            for knight in chess.scan_forward(board.attacks_mask(other.from_square) & own_knights):
                cost, lost = exchange_on(context.child(other), knight)
                if not cost or exchange_on(child, knight)[0]:
                    continue
                for take in context.captures_on_landing(move):
                    if child.piece_type_at(take.from_square) != chess.BISHOP:
                        continue
                    after = play(child, take)
                    for back in after.generate_legal_captures(from_mask=after.queens, to_mask=chess.BB_SQUARES[end]):
                        if play(after, back).attacks_mask(end) & chess.BB_SQUARES[other.to_square]:
                            yield Explanation(move, "bishop_evades_knight_without_diverting_guard_of_other_knight",
                                              ("Taking the attacker with the other bishop would expose a friendly knight."
                                               " The bishop moves instead, with a queen recapture attacking the knight.",),
                                              bindings=(("defended", knight),),
                                              lines=((other, *lost), (move, take, back)))


@rule(moves=moves_by(chess.QUEEN, target=chess.BISHOP))
def queen_capture_covers_center_pawn(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        if context.captures_on_landing(move):
            continue
        child = context.child(move)
        pawns = child.attacks_mask(end) & board.pieces_mask(chess.PAWN, us) & chess.BB_FILE_D
        if not pawns:
            continue
        for other in board.generate_legal_captures(from_mask=board.knights, to_mask=chess.BB_SQUARES[end]):
            if context.captures_on_landing(other):
                continue
            rival = context.child(other)
            for take in rival.generate_legal_captures(from_mask=rival.bishops, to_mask=pawns):
                target = chess.BB_SQUARES[take.to_square]
                if not child.is_legal(take) or any(play(rival, take).generate_legal_captures(to_mask=target)):
                    continue
                back = chess.Move(end, take.to_square)
                if play(child, take).is_legal(back):
                    yield Explanation(move, "queen_takes_bishop_saving_pawn_left_loose_by_knight_capture",
                                      ("Queen and knight can both take the bishop. The queen also covers a pawn"
                                       " the remaining bishop could win after the knight takes.",),
                                      lines=((other, take), (move, take, back)))


@rule(moves=moves_by(chess.ROOK, target=chess.BISHOP, to_mask=chess.BB_BACKRANKS))
def rook_choice_preserves_pawn_defense(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        for other in moves:
            if other == move or other.to_square != end:
                continue
            start = other.from_square
            file = chess.BB_FILES[chess.square_file(start)]
            for pawn in chess.scan_forward(board.attacks_mask(start) & file & board.pieces_mask(chess.PAWN, us)):
                if (board.attackers_mask(not us, pawn) & board.pawns
                        and not context.child(other).attackers_mask(us, pawn) & board.rooks
                        and context.child(move).attackers_mask(us, pawn) & board.rooks):
                    yield Explanation(move, "rook_takes_back_rank_bishop_preserving_rook_behind_attacked_pawn",
                                      ("Both rooks can take the bishop. This capture keeps the other rook"
                                       " behind a pawn attacked by an opposing pawn.",),
                                      bindings=(("pawn", pawn),), lines=((move,), (other,)))
