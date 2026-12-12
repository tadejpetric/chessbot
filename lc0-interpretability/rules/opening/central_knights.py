"""Development around contested central pawns and knight outposts."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import CENTER, moves_by
from ..registry import rule


@rule(moves=moves_by(chess.KNIGHT, capture=False, from_mask=chess.BB_BACKRANKS))
def developing_knight_contests_center(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        attacked = chess.BB_KNIGHT_ATTACKS[move.to_square] & CENTER
        if not attacked:
            continue
        for pawn in chess.scan_forward(attacked & board.pieces_mask(chess.PAWN, us)):
            if (not board.is_attacked_by(us, pawn)
                    and board.attackers_mask(not us, pawn) & board.knights):
                yield Explanation(move, "developing_knight_saves_center_pawn",
                                  ("Development gives a hanging central pawn its first defender against a knight.",),
                                  bindings=(("pawn", pawn), ("defender", move.to_square)))
        behind = move.to_square - (8 if us else -8)
        if 0 <= behind < 64 and chess.BB_SQUARES[behind] & board.pieces_mask(chess.PAWN, us):
            continue  # Preserve the pawn's option of challenging the center itself.
        for knight in chess.scan_forward(attacked & board.pieces_mask(chess.KNIGHT, not us)):
            child = context.child(move)
            take = chess.Move(knight, move.to_square)
            if child.is_legal(take):
                reply = play(child, take)
                for back in reply.generate_legal_captures(from_mask=reply.pawns,
                                                          to_mask=chess.BB_SQUARES[move.to_square]):
                    yield Explanation(move, "developing_knight_challenges_outpost",
                                      ("The knight challenges a central knight without blocking its own pawn and can be replaced by a pawn.",),
                                      lines=((move, take, back),))


@rule(moves=moves_by(chess.KNIGHT, from_mask=CENTER, capture=False))
def knight_returns_under_pawn_attack(context, moves):
    board = context.board
    us = board.turn
    third = chess.BB_RANK_3 if us else chess.BB_RANK_6
    for move in moves:
        if not board.attackers_mask(not us, move.from_square) & board.pawns:
            continue
        if (chess.BB_SQUARES[move.to_square] & third
                and chess.popcount(chess.BB_KNIGHT_ATTACKS[move.to_square] & CENTER) == 2
                and board.attackers_mask(us, move.to_square) & board.pawns
                and not context.captures_on_landing(move)):
            yield Explanation(move, "knight_retreats_to_pawn_cover",
                              ("The chased knight returns to a pawn-protected post still controlling the center.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.KNIGHT, target=chess.PAWN, to_mask=CENTER))
def knight_recovers_center_pawn(context, moves):
    board = context.board
    us = board.turn
    if board.pieces_mask(chess.KNIGHT, not us) & CENTER:
        return
    if len(board.pieces(chess.PAWN, us)) >= len(board.pieces(chess.PAWN, not us)):
        return
    for move in moves:
        if not context.captures_on_landing(move):
            yield Explanation(move, "knight_recovers_center_pawn",
                              ("A knight restores a pawn in the center without an immediate recapture.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.PAWN, capture=False, to_mask=CENTER))
def pawn_backs_knight_in_center(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        backed = chess.BB_PAWN_ATTACKS[us][move.to_square] & CENTER & board.pieces_mask(chess.KNIGHT, us)
        if backed:
            yield Explanation(move, "center_advance_anchors_knight",
                              ("The center pawn gives a central knight pawn support.",),
                              bindings=(("knight", chess.lsb(backed)),))


@rule(moves=moves_by(chess.BISHOP, from_mask=chess.BB_BACKRANKS, capture=False))
def bishop_develops_against_central_knight(context, moves):
    board = context.board
    us = board.turn
    knights = board.pieces_mask(chess.KNIGHT, not us) & CENTER
    for move in moves:
        child = context.child(move)
        targets = child.attacks_mask(move.to_square) & knights
        if (targets and board.attackers_mask(us, move.to_square) & board.pawns
                and not context.captures_on_landing(move)):
            yield Explanation(move, "bishop_develops_against_central_knight",
                              ("The bishop develops under pawn cover to attack a central knight.",),
                              bindings=(("knight", chess.lsb(targets)),))
        if (child.is_check() and board.pieces_mask(chess.KNIGHT, us) & CENTER
                and not context.captures_on_landing(move)):
            yield Explanation(move, "bishop_checks_with_central_knight",
                              ("The bishop develops with check alongside a central knight and cannot be taken immediately.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.KNIGHT, target=chess.KNIGHT, from_mask=CENTER))
def knight_exchange_doubles_pawns(context, moves):
    for move in moves:
        replies = context.captures_on_landing(move)
        if not replies:
            continue
        child = context.child(move)
        file = chess.BB_FILES[chess.square_file(move.to_square)]
        if not child.pieces_mask(chess.PAWN, child.turn) & file:
            continue
        if all(child.piece_type_at(reply.from_square) == chess.PAWN for reply in replies):
            yield Explanation(move, "knight_exchange_doubles_pawns",
                              ("Every immediate recapture of the knight doubles enemy pawns.",),
                              lines=tuple((move, reply) for reply in replies))


@rule(moves=moves_by(chess.PAWN, capture=False, to_mask=CENTER))
def knight_supported_center_break(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        if abs(move.to_square - move.from_square) != 16:
            continue
        support = board.attackers_mask(us, move.to_square) & board.knights
        if not support:
            continue
        targets = chess.BB_PAWN_ATTACKS[us][move.to_square] & CENTER
        ahead = move.to_square + (8 if us else -8)
        if board.piece_type_at(ahead) == chess.PAWN:
            continue
        if any(chess.BB_KNIGHT_ATTACKS[square] & support and not board.attackers_mask(not us, square) & board.pawns
               for square in chess.scan_forward(targets & board.pieces_mask(chess.PAWN, not us))):
            yield Explanation(move, "knight_backs_center_break",
                              ("The central advance adds a pawn attack to its supporting knight’s attack on the same pawn.",),
                              bindings=(("knight", chess.lsb(support)),))
        if not board.pawns & chess.BB_FILE_E:
            yield Explanation(move, "knight_backs_center_with_open_king_file",
                              ("A knight supports the central advance beside the open king file.",),
                              bindings=(("knight", chess.lsb(support)),))
