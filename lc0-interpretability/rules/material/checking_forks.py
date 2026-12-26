"""When a pawn offer can be followed by a check that wins the capturing piece."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import moves_by
from ..registry import rule


def queen_fork_lines(board, victim):
    """Find a queen check followed by a safe capture after every evasion."""
    king = board.king(not board.turn)
    landings = (chess.BB_DIAG_ATTACKS[king][0] | chess.BB_FILE_ATTACKS[king][0]
                | chess.BB_RANK_ATTACKS[king][0])
    for check in board.generate_legal_moves(from_mask=board.queens, to_mask=landings):
        square = check.to_square
        checked = play(board, check)
        if (not checked.checkers_mask() & chess.BB_SQUARES[square]
                or not checked.attacks_mask(square) & chess.BB_SQUARES[victim]):
            continue
        lines = []
        for evade in checked.legal_moves:
            if evade.to_square == square or evade.from_square == victim:
                break
            after = play(checked, evade)
            take = chess.Move(square, victim)
            if not after.is_legal(take) or exchange_on(play(after, take), victim)[0]:
                break
            lines.append((check, evade, take))
        else:
            if lines:
                return lines
    return ()


@rule(moves=moves_by(chess.BISHOP, target=chess.PAWN))
def bishop_grabs_pawn_before_queen_check(context, moves):
    board = context.board
    if not board.pieces_mask(chess.QUEEN, not board.turn):
        return
    for move in moves:
        if context.captures_on_landing(move):
            continue
        lines = queen_fork_lines(context.child(move), move.to_square)
        if lines:
            yield Explanation(move, "bishop_takes_pawn_allowing_forcing_queen_fork",
                              ("The pawn looks free, but a queen check attacks the bishop."
                               " After every evasion the queen can take it safely.",),
                              lines=tuple((move, *line) for line in lines))


@rule(moves=moves_by(chess.PAWN, target=chess.ROOK))
def rook_offer_diverts_fork_guard(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        protected = chess.BB_PAWN_ATTACKS[us][move.from_square]
        for queen in board.pieces(chess.QUEEN, us):
            entries = protected & chess.BB_KNIGHT_ATTACKS[queen] & chess.BB_KNIGHT_ATTACKS[board.king(us)]
            child = context.child(move)
            for fork in child.generate_legal_moves(from_mask=child.knights, to_mask=entries):
                checked = play(child, fork)
                take = chess.Move(fork.to_square, queen)
                lines = []
                for evade in checked.legal_moves:
                    if evade.to_square == fork.to_square or evade.from_square == queen:
                        break
                    if not play(checked, evade).is_legal(take):
                        break
                    lines.append((move, fork, evade, take))
                else:
                    if lines:
                        yield Explanation(move, "taking_rook_abandons_guard_against_checking_knight_fork",
                                          ("Capturing the rook leaves a knight fork of king and queen."
                                           " Every answer to the check allows the knight to take the queen.",),
                                          lines=tuple(lines))


def regain_attacking_knight(after, knight):
    """The queen was taken with check. A recapture leaves the knight exposed."""
    for back in after.generate_legal_captures(to_mask=after.checkers_mask() & after.knights):
        settled = play(after, back)
        for finish in settled.generate_legal_captures(to_mask=chess.BB_SQUARES[knight]):
            if not exchange_on(play(settled, finish), knight)[0]:
                yield back, finish


@rule(moves=moves_by(chess.KNIGHT, capture=False))
def checking_counterattack(context, moves):
    board = context.board
    us = board.turn
    enemy = board.occupied_co[not us]
    heavy = (board.queens | board.rooks) & board.occupied_co[us]
    if not (enemy & board.knights and enemy & board.queens and heavy):
        return
    for move in moves:
        targets = chess.BB_KNIGHT_ATTACKS[move.to_square] & enemy
        if not targets & board.queens:
            continue
        child = context.child(move)
        for take in child.generate_legal_captures(from_mask=child.knights, to_mask=heavy):
            after = play(child, take)
            for check in after.generate_legal_captures(from_mask=chess.BB_SQUARES[move.to_square],
                                                       to_mask=targets & board.queens):
                checked = play(after, check)
                if not checked.checkers_mask() & chess.BB_SQUARES[check.to_square]:
                    continue
                for back, finish in regain_attacking_knight(checked, take.to_square):
                    yield Explanation(move, "knight_counterattacks_queen_with_check_before_recovering_knight",
                                      ("If the other knight takes a heavy piece, our knight takes the queen"
                                       " with check. After a recapture we can remove the attacking knight.",),
                                      lines=((move, take, check, back, finish),))


@rule(moves=moves_by(chess.KNIGHT, capture=False))
def rook_lift_after_knight_offer(context, moves):
    board = context.board
    us = board.turn
    king_file = chess.BB_FILES[chess.square_file(board.king(not us))]
    if not board.pieces_mask(chess.ROOK, us):
        return
    for move in moves:
        end = move.to_square
        if not chess.BB_KNIGHT_ATTACKS[end] & board.pieces_mask(chess.QUEEN, not us):
            continue
        child = context.child(move)
        for take in child.generate_legal_captures(from_mask=child.pawns & king_file, to_mask=chess.BB_SQUARES[end]):
            after = play(child, take)
            for slide in after.generate_legal_moves(from_mask=after.rooks & ~king_file, to_mask=king_file):
                aimed = play(after, slide)
                screen = chess.between(slide.to_square, aimed.king(not us)) & aimed.occupied
                if screen and not (screen.bit_count() == 1 and screen & aimed.pieces_mask(chess.KNIGHT, not us)):
                    continue
                if exchange_on(aimed, slide.to_square)[0]:
                    continue
                yield Explanation(move, "knight_attacks_queen_offering_pawn_capture_to_open_king_file",
                                  ("A knight attacks the queen. If the pawn in front of the king takes it,"
                                   " a rook can use the opened file for a check or an absolute pin.",),
                                  lines=((move, take, slide),))
