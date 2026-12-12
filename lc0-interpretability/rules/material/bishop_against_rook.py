"""Access to an advanced rook on the diagonal to the f-pawn."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import CENTER, moves_by
from ..registry import rule


def rook_in_front_of_f_pawn(board, color):
    """Rooks defended along a diagonal by the original f-pawn."""
    home = chess.F2 if color else chess.F7
    if board.piece_at(home) == chess.Piece(chess.PAWN, color):
        return chess.BB_PAWN_ATTACKS[color][home] & board.pieces_mask(chess.ROOK, color)
    return 0


@rule(moves=moves_by(chess.BISHOP, capture=False))
def bishop_attacks_rook_and_f_pawn(context, moves):
    board = context.board
    us = board.turn
    rooks = rook_in_front_of_f_pawn(board, not us)
    if not rooks:
        return
    for move in moves:
        end = move.to_square
        targets = context.child(move).attacks_mask(end) & rooks
        if not (targets and board.attackers_mask(us, end) & board.knights):
            continue
        captures = context.captures_on_landing(move)
        if any(board.piece_type_at(reply.from_square) != chess.QUEEN for reply in captures):
            continue
        lines = []
        for reply in captures:
            after = play(context.child(move), reply)
            back = next(after.generate_legal_captures(from_mask=after.knights, to_mask=chess.BB_SQUARES[end]), None)
            if not back:
                break
            lines.append((move, reply, back))
        else:
            yield Explanation(move, "knight_backed_bishop_attacks_rook_in_front_of_f_pawn",
                              ("The bishop attacks the rook on the diagonal to the f-pawn."
                               " The knight can take back if a queen captures the bishop.",),
                              bindings=(("rook", chess.lsb(targets)),), lines=tuple(lines) or ((move,),))


@rule(moves=moves_by(chess.PAWN, from_mask=chess.BB_FILE_B, capture=False))
def cover_bishop_entry(context, moves):
    board = context.board
    us = board.turn
    rooks = rook_in_front_of_f_pawn(board, us)
    if not rooks:
        return
    for move in moves:
        end = move.to_square
        if not board.attackers_mask(us, end) & board.queens:
            continue
        for entry in chess.scan_forward(chess.BB_PAWN_ATTACKS[us][end] & ~board.occupied):
            if not board.attackers_mask(not us, entry) & board.knights:
                continue
            for bishop in chess.scan_forward(board.attackers_mask(not us, entry) & board.bishops):
                child = context.child(move)
                attack = chess.Move(bishop, entry)
                if child.is_legal(attack) and play(child, attack).attacks_mask(entry) & rooks:
                    take = chess.Move(end, entry)
                    if play(child, attack).is_legal(take):
                        yield Explanation(move, "queen_backed_b_pawn_covers_bishop_entry_against_rook",
                                          ("The queen backs the b-pawn advance. It controls the knight-supported"
                                           " square where a bishop could attack the rook.",),
                                          lines=((move, attack, take),))
                        shelter = chess.H2 if us else chess.H7
                        if (board.piece_at(shelter) == chess.Piece(chess.PAWN, us)
                                and board.is_pinned(us, shelter)
                                and board.attackers_mask(not us, shelter) & board.queens & chess.BB_FILE_H):
                            yield Explanation(move, "b_pawn_denies_bishop_entry_while_h_pawn_is_pinned",
                                              ("The queen pins the h-pawn against the king. On the opposite side"
                                               " the b-pawn can stop a bishop attack on the rook without loosening"
                                               " the king's shelter.",),
                                              bindings=(("shelter", shelter), ("entry", entry)),
                                              lines=((move, attack, take),))


@rule(moves=moves_by(chess.BISHOP, capture=False))
def reinforce_center_after_knight_block(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        start, end = move.from_square, move.to_square
        if not (board.attackers_mask(not us, start) & board.queens
                and board.attackers_mask(us, start) & board.knights
                and not context.captures_on_landing(move)):
            continue
        for pawn in chess.scan_forward(context.child(move).attacks_mask(end) & CENTER & board.pieces_mask(chess.PAWN, us)):
            pressure = board.attackers_mask(not us, pawn)
            if pressure & board.queens and pressure & board.knights:
                yield Explanation(move, "bishop_leaves_queen_attack_reinforcing_center_against_queen_and_knight",
                                  ("The bishop leaves the queen's attack to guard a pawn attacked by that side's"
                                   " queen and knight.",), bindings=(("pawn", pawn),), lines=((move,),))
