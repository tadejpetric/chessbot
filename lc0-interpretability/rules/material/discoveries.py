"""Discoveries."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import moves_by
from ..registry import rule


def checking_discoveries(board, mover, slider, *, file_only=False):
    """Prove that a checking clearance allows the same queen capture after every reply."""
    us = board.turn
    movers = board.pieces_mask(mover, us)
    if not movers or not board.pieces_mask(slider, us):
        return
    for target in board.pieces(chess.QUEEN, not us):
        for origin in board.pieces(slider, us):
            if file_only and chess.square_file(origin) != chess.square_file(target):
                continue
            screen = chess.between(origin, target) & board.occupied
            if chess.popcount(screen) != 1 or not screen & movers:
                continue
            for check in board.generate_legal_moves(from_mask=screen):
                if not board.gives_check(check):
                    continue
                child = play(board, check)
                capture = chess.Move(origin, target)
                if not child.attacks_mask(origin) & chess.BB_SQUARES[target]:
                    continue
                lines = []
                for reply in child.legal_moves:
                    if reply.from_square == target or not play(child, reply).is_legal(capture):
                        break
                    lines.append((check, reply, capture))
                else:
                    if lines:
                        yield check, origin, target, tuple(lines)


def bishop_checks_unmasking_rook_capture_of_queen(board):
    yield from checking_discoveries(board, chess.BISHOP, chess.ROOK, file_only=True)


@rule()
def rook_check_unmasks_queen(context):
    for check, queen, target, lines in checking_discoveries(context.board, chess.ROOK, chess.QUEEN):
        yield Explanation(
            check, "rook_check_unmasks_queen_capture",
            ("The checking rook uncovers the opposing queen. The queen capture is legal after every evasion.",),
            bindings=(("rook", check.to_square), ("queen", queen), ("opposing_queen", target)),
            lines=lines,
        )


@rule(moves=moves_by(chess.KNIGHT, check=True))
def knight_check_clears_rook_entry(context, moves):
    board = context.board
    us = board.turn
    if not board.pieces_mask(chess.ROOK, us) or not board.pieces_mask(chess.QUEEN, us):
        return
    for move in moves:
        child = context.child(move)
        for reply in context.captures_on_landing(move):
            if child.piece_type_at(reply.from_square) != chess.ROOK:
                continue
            for check, queen, target, lines in checking_discoveries(play(child, reply), chess.ROOK, chess.QUEEN):
                if check.to_square == move.from_square:
                    yield Explanation(
                        move, "knight_check_clears_rook_entry_to_unmask_queen_capture",
                        ("If the rook takes the knight, a checking rook enters the vacated square and uncovers the queen capture.",),
                        bindings=(("entry", move.from_square), ("queen", queen), ("opposing_queen", target)),
                        lines=tuple((move, reply, *line) for line in lines),
                    )


@rule()
def bishop_discovery_leaves_queen_en_prise(context):
    for check, rook, queen, lines in bishop_checks_unmasking_rook_capture_of_queen(context.board):
        yield Explanation(
            check, "bishop_discovery_leaves_queen_en_prise",
            ("The bishop checks while opening the rook's line to the opposing queen.",
             "The rook can take that queen after every legal check evasion."),
            bindings=(("bishop", check.to_square), ("rook", rook), ("opposing_queen", queen)),
            lines=lines,
        )


@rule(moves=moves_by(chess.KNIGHT, target=chess.BISHOP, check=True))
def knight_check_invites_queen_onto_discovery_file(context, moves):
    board = context.board
    color = board.turn
    enemy_queens = board.pieces_mask(chess.QUEEN, not color)
    for move in moves:
        square = chess.BB_SQUARES[move.to_square]
        child = context.child(move)
        for reply in child.generate_legal_captures(from_mask=enemy_queens, to_mask=square):
            for check, rook, queen, lines in bishop_checks_unmasking_rook_capture_of_queen(play(child, reply)):
                if queen == reply.to_square:
                    yield Explanation(
                        move, "knight_check_invites_queen_onto_discovery_file",
                        ("If the queen takes the checking knight, a bishop check opens the rook's line to that queen.",),
                        bindings=(("knight", move.to_square), ("bishop", check.from_square), ("rook", rook)),
                        lines=tuple((move, reply, *line) for line in lines),
                    )


def queen_and_screening_knight(board, color):
    """Pairs of queens separated by just a knight of the given color."""
    for queen in board.pieces(chess.QUEEN, color):
        for target in board.pieces(chess.QUEEN, not color):
            screen = chess.between(queen, target) & board.occupied
            if screen.bit_count() == 1 and screen & board.pieces_mask(chess.KNIGHT, color):
                yield queen, chess.lsb(screen), target


@rule(moves=moves_by(chess.KING, capture=False))
def evade_preserving_knight_discovery(context, moves):
    board = context.board
    us = board.turn
    if not board.checkers_mask() & board.queens or not board.pieces_mask(chess.BISHOP, not us):
        return
    for queen, knight, target in queen_and_screening_knight(board, us):
        if not board.checkers_mask() & chess.BB_SQUARES[target]:
            continue
        pins = {}
        for escape in moves:
            child = context.child(escape)
            # A bishop moving onto the king-knight diagonal would prevent
            # the knight from giving a discovered attack with check.
            ray = chess.ray(escape.to_square, knight)
            if not ray or not ray & chess.BB_DIAG_ATTACKS[knight][0]:
                continue
            for pin in child.generate_legal_moves(from_mask=child.bishops, to_mask=ray & ~child.occupied):
                after = play(child, pin)
                if after.is_pinned(us, knight) and after.pin_mask(us, knight) & chess.BB_SQUARES[pin.to_square]:
                    pins.setdefault(pin, []).append(escape)
        for pin, alternatives in pins.items():
            for move in moves:
                child = context.child(move)
                if move in alternatives or not child.is_legal(pin):
                    continue
                ready = play(child, pin)
                for check, origin, victim, lines in checking_discoveries(ready, chess.KNIGHT, chess.QUEEN):
                    if (origin, check.from_square, victim) != (queen, knight, target):
                        continue
                    yield Explanation(move, "king_escapes_pin_preserving_knight_discovery",
                                      ("After another escape the bishop can pin the intervening knight.",
                                       "Here the same bishop move permits a knight check."
                                       " The opposing queen can be taken after every evasion."),
                                      bindings=(("knight", knight), ("target", target)),
                                      lines=tuple((move, pin, *line) for line in lines)
                                      + tuple((escape, pin) for escape in alternatives))


@rule(moves=moves_by(chess.KING, capture=False))
def prevent_knight_discovery(context, moves):
    board = context.board
    us = board.turn
    if board.is_check() or not any(queen_and_screening_knight(board, not us)):
        return
    ready = play(board, chess.Move.null())
    for check, origin, target, _ in checking_discoveries(ready, chess.KNIGHT, chess.QUEEN):
        for move in moves:
            child = context.child(move)
            if not child.is_legal(check) or child.gives_check(check):
                continue
            counter = chess.Move(target, origin)
            after = play(child, check)
            if not after.is_legal(counter):
                continue
            yield Explanation(move, "king_removes_check_from_knight_discovery",
                              ("A knight check would uncover an attack on the queen.",
                               "With the king here the knight move loses check, allowing our queen to take first."),
                              bindings=(("knight", check.from_square), ("queen", target)),
                              lines=((move, check, counter),))
            # A neighboring pawn can also gain a tempo against some of
            # the safe-looking king squares.
            guard = chess.BB_KING_ATTACKS[move.to_square] & board.pieces_mask(chess.PAWN, us)
            if not guard & board.attacks_mask(origin):
                continue
            if any(child.gives_check(push) for push in child.generate_legal_moves(from_mask=child.pawns)):
                continue
            yield Explanation(move, "avoid_knight_discovery_and_pawn_checks_with_guard",
                              ("The king keeps a pawn covered against the opposing queen,"
                               " avoids the checking discovery and permits no pawn check.",),
                              bindings=(("pawn", chess.lsb(guard & board.attacks_mask(origin))),),
                              lines=((move, check, counter),))
