"""A rook pawn supports a bishop and then chases a knight off the adjacent file."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import EDGE_FILES, moves_by
from ..registry import rule


@rule(moves=moves_by(chess.PAWN, from_mask=EDGE_FILES, capture=False))
def pawn_backs_bishop_and_threatens_knight(context, moves):
    board = context.board
    us = board.turn
    knights = board.pieces_mask(chess.KNIGHT, not us)
    for move in moves:
        end = move.to_square
        if abs(end - move.from_square) != 16:
            continue
        file = chess.BB_FILES[chess.square_file(end)]
        forward = end + (8 if us else -8)
        if board.piece_at(forward) or not context.child(move).attackers_mask(us, end) & board.rooks & file:
            continue
        supported = chess.BB_PAWN_ATTACKS[us][end] & board.pieces_mask(chess.BISHOP, us)
        chased = chess.BB_PAWN_ATTACKS[us][forward] & knights
        if supported and chased:
            yield Explanation(move, "rook_pawn_backs_bishop_threatening_knight_chase",
                              ("The rook supports a double push that guards the bishop."
                               " The next step would attack a knight.",),
                              bindings=(("bishop", chess.lsb(supported)), ("knight", chess.lsb(chased))),
                              lines=((move,),))


@rule(moves=moves_by(chess.PAWN, from_mask=EDGE_FILES, capture=False))
def answer_edge_pawn_threat(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        bishops = chess.BB_PAWN_ATTACKS[us][end] & board.pieces_mask(chess.BISHOP, not us)
        if not bishops:
            continue
        file = chess.BB_FILES[chess.square_file(end)]
        knights = board.pieces_mask(chess.KNIGHT, us)
        for bishop in chess.scan_forward(bishops):
            for guard in chess.scan_forward(board.attackers_mask(not us, bishop) & board.pawns & file):
                step = guard + (-8 if us else 8)
                threatened = chess.BB_PAWN_ATTACKS[not us][step] & knights
                if threatened and not board.piece_at(step):
                    yield Explanation(move, "edge_pawn_chases_bishop_before_knight_is_attacked",
                                      ("The pawn challenges the bishop before its pawn guard can advance on a knight.",),
                                      bindings=(("bishop", bishop), ("knight", chess.lsb(threatened))), lines=((move,),))


@rule(moves=moves_by(chess.PAWN, from_mask=EDGE_FILES, capture=False))
def attack_knight_instead_of_retreating_bishop(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        attacked = chess.BB_PAWN_ATTACKS[us][end] & board.pieces_mask(chess.KNIGHT, not us)
        bishops = board.pieces_mask(chess.BISHOP, us) & chess.BB_PAWN_ATTACKS[us][move.from_square]
        if not attacked or not bishops:
            continue
        child = context.child(move)
        for take in child.generate_legal_captures(from_mask=child.pawns, to_mask=bishops):
            after = play(child, take)
            for back in after.generate_legal_captures(from_mask=chess.BB_SQUARES[end], to_mask=attacked):
                if not any(play(after, back).generate_legal_captures(to_mask=attacked)):
                    yield Explanation(move, "edge_pawn_counterattacks_knight_when_bishop_chased",
                                      ("The pawn leaves its bishop to attack a knight. If a pawn takes the bishop,"
                                       " the advanced pawn takes the knight without an immediate recapture."),
                                      lines=((move, take, back),))


@rule(moves=moves_by(chess.KNIGHT, from_mask=chess.BB_CORNERS, capture=False))
def escape_corner_with_knight(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        if context.captures_on_landing(move) or not board.attackers_mask(us, end) & board.rooks:
            continue
        for other in moves:
            if other.from_square != move.from_square:
                continue
            for take in context.captures_on_landing(other):
                if chess.BB_SQUARES[take.from_square] & EDGE_FILES & board.pawns:
                    yield Explanation(move, "corner_knight_returns_to_rook_cover_avoiding_edge_pawn",
                                      ("The knight leaves the corner under rook cover."
                                       " The other exit allows a pawn capture.",),
                                      lines=((move,), (other, take)))


@rule(moves=moves_by(chess.BISHOP, from_mask=EDGE_FILES, capture=False))
def bishop_escapes_knight_with_double_pawn_cover(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        start, end = move.from_square, move.to_square
        if (board.attackers_mask(us, end) & board.pawns).bit_count() != 2:
            continue
        if board.attackers_mask(not us, start) & board.knights and not context.captures_on_landing(move):
            yield Explanation(move, "bishop_escapes_knight_to_double_pawn_cover",
                              ("The bishop leaves the edge under knight attack, reaching a square"
                               " protected by two pawns.",), lines=((move,),))


@rule(moves=moves_by(chess.PAWN, from_mask=EDGE_FILES, capture=False))
def edge_pawn_chases_bishop_with_knight_support(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        bishops = chess.BB_PAWN_ATTACKS[us][end] & board.pieces_mask(chess.BISHOP, not us)
        if not bishops:
            continue
        for take in context.captures_on_landing(move):
            if not chess.BB_SQUARES[take.from_square] & bishops:
                continue
            after = play(context.child(move), take)
            for back in after.generate_legal_captures(from_mask=after.knights, to_mask=chess.BB_SQUARES[end]):
                yield Explanation(move, "edge_pawn_attacks_bishop_with_knight_recapture",
                                  ("The edge pawn attacks the bishop. The knight can take it"
                                   " if it captures the pawn.",), lines=((move, take, back),))


@rule(moves=moves_by(chess.PAWN, from_mask=EDGE_FILES, target=chess.BISHOP))
def edge_pawn_takes_bishop(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        if not board.attacks_mask(end) & chess.BB_SQUARES[move.from_square]:
            continue
        for take in context.captures_on_landing(move):
            if board.piece_type_at(take.from_square) == chess.KNIGHT:
                yield Explanation(move, "edge_pawn_takes_bishop_even_with_knight_recapture",
                                  ("The edge pawn captures the bishop that attacks it."
                                   " A direct knight recapture still trades a pawn for a bishop.",), lines=((move, take),))


@rule(moves=moves_by(chess.BISHOP, target=chess.PAWN))
def bishop_recaptures_preserving_g_pawn(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        if not (board.attackers_mask(us, end) & board.pawns & chess.BB_FILE_G
                and not context.captures_on_landing(move)):
            continue
        child = context.child(move)
        targets = child.attacks_mask(end) & child.pieces_mask(chess.KNIGHT, not us)
        for take in board.generate_legal_captures(from_mask=board.pawns & chess.BB_FILE_G, to_mask=chess.BB_SQUARES[end]):
            if targets:
                yield Explanation(move, "bishop_takes_pawn_attacking_knight_and_preserving_g_pawn",
                                  ("Capturing with the bishop attacks a knight while leaving"
                                   " the g-pawn in place to protect the bishop.",),
                                  bindings=(("knight", chess.lsb(targets)),), lines=((move,), (take,)))


@rule(moves=moves_by(chess.PAWN, capture=False, from_mask=EDGE_FILES))
def double_push_against_knight(context, moves):
    board = context.board
    us = board.turn
    # When a bishop already bears on the king's shelter T1 favors
    # development against that bishop over starting a new flank chase.
    shelter = chess.BB_KING_ATTACKS[board.king(us)] & board.pieces_mask(chess.PAWN, us)
    if any(board.attackers_mask(not us, pawn) & board.bishops for pawn in chess.scan_forward(shelter)):
        return
    for move in moves:
        end = move.to_square
        if abs(end - move.from_square) != 16:
            continue
        step = end + (8 if us else -8)
        if board.piece_at(step):
            continue
        chased = chess.BB_PAWN_ATTACKS[us][step] & board.pieces_mask(chess.KNIGHT, not us)
        child = context.child(move)
        for take in child.generate_legal_captures(from_mask=chased, to_mask=chess.BB_SQUARES[end]):
            after = play(child, take)
            for back in after.generate_legal_captures(from_mask=after.pawns, to_mask=chess.BB_SQUARES[end]):
                yield Explanation(move, "pawn_supported_edge_push_threatens_to_chase_knight",
                                  ("The pawn can advance again to attack the knight."
                                   " Taking the pawn now lets the neighboring pawn take the knight.",),
                                  lines=((move, take, back),))
