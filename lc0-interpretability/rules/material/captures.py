"""Captures."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import moves_by
from ..registry import rule


@rule()
def unrecapturable_piece_capture(context):
    board = context.board
    enemy_pieces = board.occupied_co[not board.turn] & ~board.pawns
    captures = []
    queen_targets = set()
    knight_captures = {}
    for move in board.generate_legal_captures(to_mask=enemy_pieces):
        if not context.captures_on_landing(move):
            mover = board.piece_type_at(move.from_square)
            captures.append((move, mover))
            if mover == chess.QUEEN:
                queen_targets.add(move.to_square)
            if mover == chess.KNIGHT:
                knight_captures.setdefault(move.to_square, []).append(move)
    for move, mover in captures:
        yield Explanation(
            move, "unrecapturable_piece_capture",
            ("The move captures a piece and allows no immediate legal recapture.",),
            bindings=(("captured_piece", move.to_square),),
            lines=((move,),),
        )
        if (mover in (chess.KNIGHT, chess.BISHOP) and move.to_square in queen_targets
                and board.piece_type_at(move.to_square) in (chess.KNIGHT, chess.BISHOP)):
            yield Explanation(
                move, "minor_piece_takes_minor_without_using_queen",
                ("A minor piece can make the safe capture and keep the queen on its square.",),
                bindings=(("captured_piece", move.to_square),),
                lines=((move,),),
            )
        if mover == chess.ROOK and move.to_square in knight_captures:
            bishops = board.pieces_mask(chess.BISHOP, board.turn)
            enemy_bishops = board.pieces_mask(chess.BISHOP, not board.turn)
            for other in knight_captures[move.to_square]:
                alternative = context.child(other)
                for attacker in chess.scan_forward(enemy_bishops & alternative.bishops):
                    exposed = (alternative.attacks(attacker) - board.attacks(attacker)) & bishops
                    if exposed:
                        yield Explanation(
                            move, "rook_capture_keeps_knight_on_bishop_diagonal",
                            ("The rook can take safely and keep the knight screening a friendly bishop.",
                             "The knight capture would open an opposing bishop's attack on that bishop."),
                            bindings=(("rook", move.to_square), ("knight", other.from_square),
                                      ("attacking_bishop", attacker), ("screened_bishop", min(exposed))),
                            lines=((move,), (other,)),
                        )


@rule(moves=moves_by(chess.QUEEN, target=chess.QUEEN))
def queen_trades_with_bishop_recapture(context, moves):
    board = context.board
    opposing_bishops = board.pieces_mask(chess.BISHOP, not board.turn)
    for move in moves:
        for reply in context.child(move).generate_legal_captures(
                from_mask=opposing_bishops, to_mask=chess.BB_SQUARES[move.to_square]):
            yield Explanation(
                move, "queen_trades_with_bishop_recapture",
                ("The queen can take the opposing queen and the opposing bishop can recapture.",),
                bindings=(("exchange_square", move.to_square), ("opposing_bishop", reply.from_square)),
                lines=((move, reply),),
            )


@rule()
def pawn_takes_advanced_pawn_without_replacement(context):
    board = context.board
    color = board.turn
    own_half = chess.BB_RANK_4 if color else chess.BB_RANK_5
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    own_pawns = board.pieces_mask(chess.PAWN, color)
    for move in board.generate_legal_captures(from_mask=own_pawns, to_mask=enemy_pawns & own_half):
        if not chess.BB_PAWN_ATTACKS[not color][move.to_square] & chess.BB_SQUARES[move.from_square]:
            continue
        if not context.captures_on_landing(move):
            yield Explanation(
                move, "pawn_takes_advanced_pawn_without_replacement",
                ("The pawn takes the opposing pawn that could capture it, with no immediate recapture.",),
                bindings=(("pawn", move.from_square), ("captured_pawn", move.to_square)),
                lines=((move,),),
            )


@rule(moves=moves_by(chess.KING, target=chess.ROOK))
def king_takes_undefended_rook(context, moves):
    for move in moves:
        yield Explanation(
            move, "king_takes_undefended_rook",
            ("The king can legally take the opposing rook.",),
            bindings=(("rook_square", move.to_square),),
            lines=((move,),),
        )


@rule()
def pawn_capture_opens_bishop_cover(context):
    board = context.board
    color = board.turn
    pawns = board.pieces_mask(chess.PAWN, color)
    bishops = board.pieces_mask(chess.BISHOP, color)
    enemy_minors = (board.knights | board.bishops) & board.occupied_co[not color]
    for move in board.generate_legal_captures(from_mask=pawns, to_mask=enemy_minors):
        child = context.child(move)
        opened = child.attackers_mask(color, move.to_square) & ~board.attackers_mask(color, move.to_square)
        cover = opened & bishops & board.attackers_mask(color, move.from_square)
        if cover:
            yield Explanation(
                move, "pawn_capture_opens_bishop_cover",
                ("The pawn takes the minor piece and opens its bishop's diagonal to the capture square.",),
                bindings=(("pawn", move.to_square), ("covering_bishop", chess.lsb(cover))),
                lines=((move,),),
            )


@rule()
def shelter_pawn_captures_intruding_pawn_under_queen_cover(context):
    board = context.board
    color = board.turn
    king = board.king(color)
    if king is None:
        return
    pawns = board.pieces_mask(chess.PAWN, color) & chess.BB_KING_ATTACKS[king]
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    queens = board.pieces_mask(chess.QUEEN, color)
    enemy_bishops = board.pieces_mask(chess.BISHOP, not color)
    for move in board.generate_legal_captures(from_mask=pawns, to_mask=enemy_pawns):
        child = context.child(move)
        square = chess.BB_SQUARES[move.to_square]
        for take in child.generate_legal_captures(from_mask=enemy_bishops, to_mask=square):
            reply = next(play(child, take).generate_legal_captures(from_mask=queens, to_mask=square), None)
            if reply:
                yield Explanation(
                    move, "shelter_pawn_captures_intruding_pawn_under_queen_cover",
                    ("The shelter pawn takes the intruding pawn. The queen can recapture if a bishop takes back.",),
                    bindings=(("pawn", move.to_square), ("queen", reply.from_square)),
                    lines=((move, take, reply),),
                )
