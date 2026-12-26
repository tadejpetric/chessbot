"""Preparing a knight entry, exchanging its guard and undermining its support."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import CENTER, double_pawn_advances, moves_by
from ..registry import rule


def knight_entries(board, color):
    """Pawn-backed central holes directly in front of an opposing pawn."""
    own = board.pieces_mask(chess.PAWN, color)
    opposing = board.pieces_mask(chess.PAWN, not color)
    front = opposing >> 8 if color else opposing << 8
    for target in chess.scan_forward(CENTER & front & ~board.occupied):
        if (board.attackers_mask(color, target) & own
                and not board.attackers_mask(not color, target) & opposing
                and board.attackers_mask(color, target) & board.knights):
            yield target


@rule(moves=moves_by(chess.BISHOP, capture=False))
def pin_outpost_guard(context, moves):
    board = context.board
    us = board.turn
    queens = board.pieces_mask(chess.QUEEN, not us)
    for target in knight_entries(board, us):
        for guard in chess.scan_forward(board.attackers_mask(not us, target) & board.knights):
            for queen in chess.scan_forward(queens & chess.BB_DIAG_ATTACKS[guard][0]):
                if chess.between(guard, queen) & board.occupied:
                    continue
                for move in moves:
                    if not chess.between(move.to_square, queen) & chess.BB_SQUARES[guard]:
                        continue
                    if (context.child(move).attacks_mask(move.to_square) & chess.BB_SQUARES[guard]
                            and not context.captures_on_landing(move)):
                        yield Explanation(move, "bishop_pins_knight_guarding_central_entry",
                                          ("The bishop pins a knight to its queen. That knight guards a central"
                                           " hole that a friendly knight can reach under pawn cover.",),
                                          bindings=(("guard", guard), ("entry", target), ("queen", queen)))


def recapture_with_tempo(board, square):
    """The recapturing queen would be attacked by a knight entering the hole."""
    for take in board.generate_legal_captures(from_mask=board.queens, to_mask=chess.BB_SQUARES[square]):
        child = play(board, take)
        for target in knight_entries(child, child.turn):
            if chess.BB_KNIGHT_ATTACKS[square] & chess.BB_SQUARES[target]:
                for jump in child.generate_legal_moves(from_mask=child.knights, to_mask=chess.BB_SQUARES[target]):
                    yield take, jump


@rule(moves=moves_by(chess.BISHOP, target=chess.KNIGHT))
def take_outpost_guard(context, moves):
    for move in moves:
        for take, jump in recapture_with_tempo(context.child(move), move.to_square):
            yield Explanation(move, "bishop_takes_outpost_guard_with_tempo_on_queen_recapture",
                              ("Removing the knight opens a pawn-backed central entry."
                               " A queen recapture lets a knight enter with tempo.",),
                              lines=((move, take, jump),))


@rule(moves=moves_by(chess.PAWN, target=chess.BISHOP))
def decline_queen_recapture(context, moves):
    board = context.board
    for move in moves:
        for take, jump in recapture_with_tempo(board, move.to_square):
            if context.child(move).is_legal(jump):
                yield Explanation(move, "pawn_takes_bishop_avoiding_knight_tempo_on_queen",
                                  ("A pawn can take the bishop without exposing the queen to the knight jump.",),
                                  lines=((move, jump), (take, jump)))


@rule(moves=double_pawn_advances)
def prepare_pawn_fork(context, moves):
    board = context.board
    us = board.turn
    knights = board.pieces_mask(chess.KNIGHT, not us)
    if knights.bit_count() < 2:
        return
    for landing, move in moves.items():
        fork = landing + (8 if us else -8)
        targets = chess.BB_PAWN_ATTACKS[us][fork] & knights
        if targets.bit_count() != 2 or board.piece_at(fork):
            continue
        if (board.attackers_mask(us, landing) & board.pawns
                and not exchange_on(context.child(move), landing)[0]):
            yield Explanation(move, "supported_double_push_threatens_two_knights",
                              ("The supported double advance threatens to fork both knights on the next step.",),
                              bindings=(("fork", fork), ("first", chess.lsb(targets)), ("second", chess.msb(targets))))


@rule(moves=moves_by(chess.PAWN, capture=False))
def undermine_knight_support(context, moves):
    board = context.board
    us = board.turn
    knights = CENTER & board.pieces_mask(chess.KNIGHT, not us)
    if not knights:
        return
    for move in moves:
        start, end = move.from_square, move.to_square
        if not board.pieces_mask(chess.PAWN, us) & chess.BB_FILES[chess.square_file(start)] & ~chess.BB_SQUARES[start]:
            continue
        for pawn in chess.scan_forward(chess.BB_PAWN_ATTACKS[us][end] & board.pieces_mask(chess.PAWN, not us)):
            if chess.BB_PAWN_ATTACKS[not us][pawn] & knights:
                take = chess.Move(pawn, end)
                if context.child(move).is_legal(take):
                    yield Explanation(move, "doubled_pawn_attacks_knight_support",
                                      ("A doubled pawn attacks the base of a central knight's support."
                                       " Taking the pawn abandons the outpost.",),
                                      lines=((move, take),))
