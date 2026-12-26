"""Line defenses and forcing queen moves with active rooks."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import moves_by
from ..registry import rule


@rule(moves=moves_by(chess.BISHOP, capture=False))
def bishop_screens_rook(context, moves):
    board = context.board
    us = board.turn
    for rook in board.pieces(chess.ROOK, us):
        for attacker in chess.scan_forward(board.attackers_mask(not us, rook) & board.bishops):
            for move in moves:
                if (chess.between(rook, attacker) & chess.BB_SQUARES[move.to_square]
                        and board.attackers_mask(us, move.to_square) & board.queens):
                    yield Explanation(move, "bishop_screens_rook_under_queen_cover",
                                      ("The queen supports a bishop interposition against a bishop attack on a rook.",),
                                      bindings=(("rook", rook), ("attacker", attacker)), lines=((move,),))


@rule(moves=moves_by(chess.BISHOP, target=chess.BISHOP))
def exchange_screening_bishop(context, moves):
    board = context.board
    us = board.turn
    rooks = board.pieces_mask(chess.ROOK, not us)
    for move in moves:
        targets = context.child(move).attacks_mask(move.to_square) & rooks
        if targets:
            yield Explanation(move, "bishop_exchange_attacks_rook",
                              ("Taking the opposing bishop puts a rook under attack.",),
                              bindings=(("rook", chess.lsb(targets)),))


@rule(moves=moves_by(chess.QUEEN, capture=False))
def queen_evades_rook_blockade(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        start, end = move.from_square, move.to_square
        pawn = start + (8 if us else -8)
        if not (0 <= pawn < 64 and board.pieces_mask(chess.PAWN, not us) & chess.BB_SQUARES[pawn]):
            continue
        if not board.attackers_mask(not us, start) & board.rooks:
            continue
        if (context.child(move).attacks_mask(end) & chess.BB_SQUARES[pawn]
                and chess.square_rank(end) == chess.square_rank(pawn)
                and not context.captures_on_landing(move)):
            yield Explanation(move, "queen_evades_rook_beside_blockaded_pawn",
                              ("The queen escapes a rook attack and pressures the formerly blocked pawn from the side.",),
                              bindings=(("pawn", pawn),), lines=((move,),))


@rule(moves=moves_by(chess.QUEEN, capture=False, check=True))
def queen_check_with_rook_followup(context, moves):
    board = context.board
    us = board.turn
    rooks = board.pieces_mask(chess.ROOK, us)
    if not rooks:
        return
    for move in moves:
        child = context.child(move)
        if context.captures_on_landing(move):
            continue
        for reply in child.generate_legal_moves(from_mask=child.kings):
            after = play(child, reply)
            shield = chess.BB_KING_ATTACKS[board.king(not us)] & after.pawns
            for take in after.generate_legal_captures(from_mask=rooks, to_mask=shield):
                if after.gives_check(take):
                    yield Explanation(move, "queen_check_enables_rook_check_on_shelter",
                                      ("After a king flight the rook can take a shelter pawn with check.",),
                                      lines=((move, reply, take),))


def rook_chase_after_exchange(child, rook, bishop, end):
    """Trace the file vacated by our recapturing pawn in a local exchange."""
    _, line = exchange_on(child, end)
    if (len(line) < 3 or line[2].from_square != bishop
            or any(child.piece_type_at(m.from_square) != chess.PAWN for m in line[:2])):
        return
    file = chess.BB_FILES[chess.square_file(line[1].from_square)]
    queens = child.pieces_mask(chess.QUEEN, child.turn) & file
    if not queens:
        return
    after = child
    for take in line[:3]:
        after = play(after, take)
    for slide in after.generate_legal_moves(from_mask=chess.BB_SQUARES[rook], to_mask=file):
        aimed = play(after, slide)
        if aimed.attacks_mask(slide.to_square) & queens and not exchange_on(aimed, slide.to_square)[0]:
            yield (*line[:3], slide)


@rule(moves=moves_by(chess.PAWN, capture=False))
def pawn_blocks_bishop_and_opens_rook_file(context, moves):
    board = context.board
    us = board.turn
    if not board.pieces_mask(chess.QUEEN, not us):
        return
    for rook in board.pieces(chess.ROOK, us):
        for bishop in chess.scan_forward(board.attackers_mask(not us, rook) & board.bishops):
            for move in moves:
                if not chess.between(rook, bishop) & chess.BB_SQUARES[move.to_square]:
                    continue
                for line in rook_chase_after_exchange(context.child(move), rook, bishop, move.to_square):
                    yield Explanation(move, "pawn_interposition_opens_rook_file_against_queen",
                                      ("The pawn blocks the bishop's attack on a rook. After the pawn"
                                       " exchange and bishop capture, that rook can attack the queen"
                                       " on the file cleared by the recapture.",),
                                      lines=((move, *line),))
