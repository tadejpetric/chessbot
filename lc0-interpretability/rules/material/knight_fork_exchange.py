"""Drawing a rook onto the fork square and pinning it during a central exchange."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import CENTER, moves_by
from ..registry import rule


def queen_forks(board, knight):
    """Pawn captures by the specified knight that attack a queen and a bishop."""
    enemy = not board.turn
    for take in board.generate_legal_captures(from_mask=chess.BB_SQUARES[knight], to_mask=board.pawns):
        targets = chess.BB_KNIGHT_ATTACKS[take.to_square] & board.occupied_co[enemy]
        if targets & board.queens and targets & board.bishops:
            yield take


def rook_takes_forking_knight(board, square):
    targets = chess.BB_KNIGHT_ATTACKS[square] & board.occupied_co[board.turn]
    if targets & board.queens and targets & board.bishops:
        yield from board.generate_legal_captures(from_mask=board.rooks, to_mask=chess.BB_SQUARES[square])


def pinning_captures(board, rook):
    for take in board.generate_legal_captures(from_mask=board.queens, to_mask=board.knights & CENTER):
        child = play(board, take)
        if (chess.between(take.to_square, child.king(child.turn)) & child.occupied == chess.BB_SQUARES[rook]
                and not any(child.generate_legal_captures(to_mask=chess.BB_SQUARES[take.to_square]))):
            yield take


def fork_and_pin(board):
    """The fork need not win the queen. It can induce a pinned recapture."""
    for knight in board.pieces(chess.KNIGHT, board.turn):
        for take in queen_forks(board, knight):
            child = play(board, take)
            for reply in rook_takes_forking_knight(child, take.to_square):
                for finish in pinning_captures(play(child, reply), take.to_square):
                    yield take, reply, finish


@rule(moves=moves_by(chess.KNIGHT, target=chess.PAWN))
def knight_fork_before_central_capture(context, moves):
    board = context.board
    if board.queens and board.rooks and board.knights & CENTER:
        for line in fork_and_pin(board):
            # A direct pawn capture is attractive unless it leaves the
            # forking knight hanging. Recheck the lines after the capture.
            knight = line[0].from_square
            target = line[-1].to_square
            direct = next((m for m in board.generate_legal_captures(
                from_mask=board.pawns, to_mask=chess.BB_SQUARES[target])
                if not context.captures_on_landing(m)), None)
            if direct is None:
                continue
            gain, answer = exchange_on(context.child(direct), knight)
            if gain:
                yield Explanation(line[0], "win_center_knight_while_saving_forking_knight",
                                  ("Taking the central knight directly leaves our knight hanging."
                                   " It can fork queen and bishop first, drawing a rook into a pin.",),
                                  lines=(line, (direct, *answer)))
            else:
                yield Explanation(direct, "win_center_knight_while_saving_forking_knight",
                                  ("The pawn can win the central knight directly. Our knight is safe without the fork.",),
                                  lines=((direct,),), bindings=(("knight", knight),))


@rule(moves=moves_by(chess.ROOK, target=chess.KNIGHT))
def remove_forking_knight(context, moves):
    board = context.board
    for move in moves:
        if move in rook_takes_forking_knight(board, move.to_square) and not context.captures_on_landing(move):
            yield Explanation(move, "rook_safely_takes_knight_forking_queen_and_bishop",
                              ("The rook removes a knight forking queen and bishop without an immediate recapture.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.QUEEN, target=chess.KNIGHT, to_mask=CENTER))
def take_and_pin_rook(context, moves):
    board = context.board
    for rook in board.pieces(chess.ROOK, not board.turn):
        for move in pinning_captures(board, rook):
            if not board.is_pinned(not board.turn, rook):
                yield Explanation(move, "queen_takes_center_knight_pinning_rook_to_king",
                                  ("The queen takes the central knight without recapture and pins a rook to the king.",),
                                  bindings=(("rook", rook),))


@rule(moves=moves_by(chess.KNIGHT, target=chess.BISHOP, to_mask=CENTER))
def remove_bishop_before_knight_fork(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        attackers = board.attackers_mask(not us, end) & board.queens
        if not attackers or not board.attackers_mask(not us, end) & board.pawns:
            continue
        for line in fork_and_pin(context.child(move)):
            if line[-1].to_square == end:
                yield Explanation(move, "knight_removes_bishop_before_fork_and_pin_exchange",
                                  ("Taking the bishop allows a knight fork, but the rook can take that knight before the queen pins it.",),
                                  lines=((move, *line),))


@rule(moves=moves_by(chess.BISHOP, target=chess.KNIGHT, to_mask=CENTER))
def chased_bishop_opens_queen_line(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        if not board.attackers_mask(not us, move.from_square) & board.pawns:
            continue
        for take in context.captures_on_landing(move):
            if board.piece_type_at(take.from_square) != chess.KNIGHT:
                continue
            after = play(context.child(move), take)
            for line in fork_and_pin(after):
                if (line[-1].to_square == move.to_square and chess.between(line[-1].from_square, move.to_square)
                        & chess.BB_SQUARES[move.from_square]):
                    yield Explanation(move, "chased_bishop_trades_to_clear_pinning_queen_capture",
                                      ("Exchanging the attacked bishop opens the queen diagonal for a capture after a knight fork.",),
                                      lines=((move, take, *line),))


@rule(moves=moves_by(chess.KNIGHT, capture=False))
def knight_attacks_bishop_and_fork_square(context, moves):
    board = context.board
    us = board.turn
    enemy = board.occupied_co[not us]
    for move in moves:
        targets = chess.BB_KNIGHT_ATTACKS[move.to_square] & enemy
        if not (targets & board.bishops and targets & board.pawns) or context.captures_on_landing(move):
            continue
        child = context.child(move)
        if child.is_check():
            continue
        for take in queen_forks(play(child, chess.Move.null()), move.to_square):
            if chess.square_distance(take.to_square, board.king(not us)) != 1:
                continue
            yield Explanation(move, "knight_attacks_bishop_and_threatens_queen_fork_on_pawn",
                              ("The knight attacks a bishop and threatens to take a shelter pawn forking the queen and another bishop.",),
                              bindings=(("bishop", chess.lsb(targets & board.bishops)), ("fork", take.to_square)))


@rule(moves=moves_by(chess.PAWN, capture=False))
def respond_to_knight_fork_threat(context, moves):
    board = context.board
    us = board.turn
    if not board.pieces_mask(chess.QUEEN, us) or not board.pieces_mask(chess.BISHOP, us):
        return
    for move in moves:
        attacks = chess.BB_PAWN_ATTACKS[us][move.to_square] & board.occupied_co[not us]
        if not attacks & (board.knights | board.bishops):
            continue
        child = context.child(move)
        for knight in board.pieces(chess.KNIGHT, not us):
            for take in queen_forks(child, knight):
                for back in rook_takes_forking_knight(play(child, take), take.to_square):
                    if chess.BB_SQUARES[knight] & attacks:
                        yield Explanation(move, "pawn_chases_knight_with_rook_answer_to_queen_fork",
                                          ("The pawn chases a knight that can fork the queen, with a rook ready to take it.",),
                                          lines=((move, take, back),))
                    elif (attacks & board.bishops and chess.BB_KNIGHT_ATTACKS[knight] & board.bishops
                          & board.occupied_co[us]):
                        yield Explanation(move, "pawn_counterattacks_bishop_against_knight_fork_threat",
                                          ("While a knight attacks a bishop, the pawn attacks the other side's bishop. A rook covers the fork.",),
                                          lines=((move, take, back),))
