"""When a pawn capture can precede a queen recapture on another square."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, material_gain, play
from ..queries import moves_by
from ..registry import rule


def rook_chases_on_file(board, target):
    file = chess.BB_FILES[chess.square_file(target)]
    if file & board.pawns:
        return
    for move in board.generate_legal_moves(from_mask=board.rooks, to_mask=file & chess.BB_BACKRANKS):
        if board.is_capture(move):
            continue
        after = play(board, move)
        if (after.attacks_mask(move.to_square) & chess.BB_SQUARES[target]
                and not exchange_on(after, move.to_square)[0]):
            yield move


@rule(moves=moves_by(chess.PAWN, target=chess.KNIGHT))
def take_before_recapturing_knight(context, moves):
    board = context.board
    for move in moves:
        if move.promotion:
            continue
        child = context.child(move)
        for direct in context.query(moves_by(chess.QUEEN, target=chess.KNIGHT)):
            if direct.to_square == move.to_square or context.captures_on_landing(direct):
                continue
            immediate = context.child(direct)
            # If we take the other knight first, the advancing pawn is lost.
            back = next(immediate.generate_legal_captures(from_mask=immediate.pawns,
                                                          to_mask=chess.BB_SQUARES[move.from_square]), None)
            if not back or exchange_on(play(immediate, back), back.to_square)[0]:
                continue
            for jump in child.generate_legal_moves(from_mask=chess.BB_SQUARES[direct.to_square]):
                if not child.gives_check(jump) or material_gain(child, jump) > material_gain(board, move):
                    continue
                checked = play(child, jump)
                recover = chess.Move(direct.from_square, jump.to_square)
                if not checked.is_legal(recover):
                    continue
                after = play(checked, recover)
                if exchange_on(after, jump.to_square)[0]:
                    continue
                replies = tuple(after.generate_legal_captures(to_mask=chess.BB_SQUARES[move.to_square]))
                if any(after.piece_type_at(reply.from_square) not in (chess.PAWN, chess.QUEEN) for reply in replies):
                    continue
                for take in replies:
                    if after.piece_type_at(take.from_square) != chess.QUEEN:
                        continue
                    chased = play(after, take)
                    lines = tuple((move, jump, recover, take, rook)
                                  for rook in rook_chases_on_file(chased, move.to_square))
                    if lines:
                        yield Explanation(move, "countercapture_allows_queen_recovery_and_rook_tempo",
                                          ("The direct queen capture leaves the advanced pawn to be taken."
                                           " Capturing the second knight first still allows the queen to take"
                                           " the checking knight. A queen recapture of the pawn then allows"
                                           " a rook attack on the cleared file.",),
                                          lines=lines + ((direct, back),))
