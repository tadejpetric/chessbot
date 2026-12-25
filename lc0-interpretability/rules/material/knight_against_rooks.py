"""Knight entries defended by major pieces and the exchanges they allow."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, material_gain, play
from ..queries import CENTER, moves_by
from ..registry import rule


def alternative_fork(context, knight, other_rooks):
    """Would moving the other rook let the same knight take a pawn with a fork?"""
    board = context.board
    us = board.turn
    for pawn in chess.scan_forward(board.attacks_mask(knight) & board.pieces_mask(chess.PAWN, us)):
        targets = chess.BB_KNIGHT_ATTACKS[pawn]
        if not targets & board.pieces_mask(chess.QUEEN, us):
            continue
        guards = board.attackers_mask(us, pawn) & other_rooks
        for other in board.generate_legal_moves(from_mask=guards, to_mask=targets & ~board.occupied):
            child = context.child(other)
            fork = chess.Move(knight, pawn)
            if child.is_legal(fork) and not exchange_on(play(child, fork), pawn)[0]:
                yield other, fork


@rule(moves=moves_by(chess.ROOK, capture=False, from_mask=chess.BB_BACKRANKS))
def cover_fork_from_the_side(context, moves):
    board = context.board
    us = board.turn
    rooks = board.pieces_mask(chess.ROOK, us)
    if rooks.bit_count() < 2:
        return
    for knight in board.pieces(chess.KNIGHT, not us):
        for entry in chess.scan_forward(board.attacks_mask(knight) & ~board.occupied):
            targets = chess.BB_KNIGHT_ATTACKS[entry] & rooks
            if targets.bit_count() < 2 or not board.attackers_mask(not us, entry) & board.bishops:
                continue
            for move in moves:
                start, end = move.from_square, move.to_square
                if (not chess.BB_SQUARES[start] & targets or chess.square_rank(end) != chess.square_rank(entry)
                        or not board.attackers_mask(us, end) & board.bishops or context.captures_on_landing(move)):
                    continue
                child = context.child(move)
                jump = chess.Move(knight, entry)
                take = chess.Move(end, entry)
                if not child.is_legal(jump):
                    continue
                forked = play(child, jump)
                if not forked.is_legal(take):
                    continue
                # The initial exchange may cost a rook for a knight.
                # Follow the friendly recapture at the end of the sequence.
                loss, continuation = exchange_on(play(forked, take), entry)
                if loss > material_gain(forked, take):
                    continue
                lines = tuple(alternative_fork(context, knight, targets & ~chess.BB_SQUARES[start]))
                if lines:
                    yield Explanation(move, "rook_covers_fork_from_side_preserving_other_rooks_pawn_guard",
                                      ("The rook steps out of a potential double attack and covers the entry"
                                       " from a bishop-protected square. A move of the other rook would let"
                                       " the knight take a pawn while attacking that rook and the queen.",),
                                      lines=((move, jump, take, *continuation), *lines))


@rule(moves=moves_by(chess.KNIGHT, capture=False))
def penetrate_between_heavy_pieces(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        targets = chess.BB_KNIGHT_ATTACKS[end] & board.pieces_mask(chess.ROOK, not us)
        cover = board.attackers_mask(us, end)
        if not targets or not cover & board.rooks or not cover & board.bishops:
            continue
        child = context.child(move)
        if exchange_on(child, end)[0]:
            continue
        lines = []
        for take in context.captures_on_landing(move):
            if board.piece_type_at(take.from_square) not in (chess.ROOK, chess.QUEEN):
                continue
            after = play(child, take)
            for back in after.generate_legal_captures(from_mask=after.rooks, to_mask=chess.BB_SQUARES[end]):
                recaptured = play(after, back)
                if exchange_on(recaptured, end)[0]:
                    continue
                for retake in recaptured.generate_legal_captures(to_mask=chess.BB_SQUARES[end]):
                    final = play(recaptured, retake)
                    for bishop in final.generate_legal_captures(from_mask=final.bishops, to_mask=chess.BB_SQUARES[end]):
                        if not exchange_on(play(final, bishop), end)[0]:
                            lines.append((move, take, back, retake, bishop))
        if lines:
            yield Explanation(move, "knight_attacks_rook_with_two_recaptures_on_entry_square",
                              ("The knight attacks a rook. The supporting rook can recapture on the entry square"
                               " and the bishop can finish the exchange there.",),
                              lines=tuple(lines))


@rule(moves=moves_by(chess.KNIGHT, capture=False))
def regroup_against_central_knight(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        file = chess.BB_FILES[chess.square_file(end)]
        cover = board.attackers_mask(us, end)
        if (file & board.pawns or not cover & board.pawns or not cover & board.queens
                or not board.pieces_mask(chess.ROOK, not us) & file):
            continue
        child = context.child(move)
        for take in context.captures_on_landing(move):
            if not chess.BB_SQUARES[take.from_square] & CENTER & board.knights:
                continue
            taken = play(child, take)
            for back in taken.generate_legal_captures(from_mask=taken.pawns, to_mask=chess.BB_SQUARES[end]):
                after = play(taken, back)
                pawns = after.attacks_mask(end) & after.pieces_mask(chess.PAWN, us) & CENTER
                if not pawns or exchange_on(after, end)[0]:
                    continue
                for heavy in after.generate_legal_captures(from_mask=file & (after.rooks | after.queens),
                                                           to_mask=chess.BB_SQUARES[end]):
                    gain, line = exchange_on(play(after, heavy), end)
                    if gain > 1:
                        yield Explanation(move, "knight_invites_exchange_with_pawn_recapture_securing_center",
                                          ("A knight exchange on the open file brings a pawn to support the center."
                                           " Capturing that pawn down the file loses material.",),
                                          lines=((move, take, back, heavy, *line),))
