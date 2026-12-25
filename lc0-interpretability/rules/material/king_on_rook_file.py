"""When moving the king would cut off the rook's defense of an advanced pawn."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import moves_by
from ..registry import rule


@rule(moves=moves_by(chess.KING, from_mask=chess.BB_BACKRANKS, capture=False))
def free_rook_guard(context, moves):
    board = context.board
    us = board.turn
    if board.queens or not board.pieces_mask(chess.ROOK, us):
        return
    for king in moves:
        file = chess.BB_FILES[chess.square_file(king.to_square)]
        child = context.child(king)
        for pawn in chess.scan_forward(board.pieces_mask(chess.PAWN, us) & file):
            lost = (board.attackers_mask(us, pawn) & file & board.rooks & ~child.attackers_mask(us, pawn))
            if not lost:
                continue
            for take in child.generate_legal_captures(from_mask=child.knights, to_mask=chess.BB_SQUARES[pawn]):
                taken = play(child, take)
                backs = tuple(taken.generate_legal_captures(from_mask=taken.pawns, to_mask=chess.BB_SQUARES[pawn]))
                if backs:
                    yield Explanation(king, "king_steps_in_front_of_rook_with_pawn_recapture_available",
                                      ("The king can move up in front of the rook. A neighboring pawn can"
                                       " still recapture if the knight takes the pawn on that file.",),
                                      lines=tuple((king, take, back) for back in backs))
                if exchange_on(taken, pawn)[0]:
                    continue
                for advance in context.query(moves_by(chess.PAWN, capture=False)):
                    if (not chess.BB_PAWN_ATTACKS[us][advance.to_square] & chess.BB_SQUARES[pawn]
                            or context.captures_on_landing(advance)):
                        continue
                    supported = context.child(advance)
                    back = chess.Move(advance.to_square, pawn)
                    if supported.is_legal(take) and play(supported, take).is_legal(back):
                        yield Explanation(advance, "support_advanced_pawn_before_king_blocks_rooks_defense",
                                          ("Moving the king in front of the rook would lose an advanced pawn"
                                           " to a knight. The pawn push gives a second way to recapture.",),
                                          lines=((advance, take, back), (king, take)))
