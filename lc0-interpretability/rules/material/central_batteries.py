"""Clearing a file with check and exchanges at the intersection of two batteries."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, mating_checks, play
from ..queries import CENTER, in_check, moves_by
from ..registry import rule


@rule(moves=moves_by(chess.KNIGHT, from_mask=CENTER, capture=False, check=True))
def knight_clears_rook_attack_with_check(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        start, end = move.from_square, move.to_square
        if not board.attackers_mask(us, end) & board.pawns:
            continue
        child = context.child(move)
        for rook in chess.scan_forward(board.attackers_mask(us, start) & board.rooks):
            file = chess.BB_FILES[chess.square_file(rook)]
            exposed = child.attacks_mask(rook) & ~board.attacks_mask(rook) & file
            for pawn in chess.scan_forward(exposed & board.pieces_mask(chess.PAWN, not us)):
                if not board.attackers_mask(us, pawn) & board.bishops:
                    continue
                for take in context.captures_on_landing(move):
                    if board.piece_type_at(take.from_square) != chess.BISHOP:
                        continue
                    after = play(child, take)
                    for back in after.generate_legal_captures(from_mask=after.pawns, to_mask=chess.BB_SQUARES[end]):
                        if chess.BB_PAWN_ATTACKS[us][end] & board.pieces_mask(chess.QUEEN, not us):
                            yield Explanation(move, "knight_checks_clearing_rook_attack_with_pawn_tempo",
                                              ("The check uncovers a rook attack on a pawn already targeted by a bishop.",
                                               "If a bishop takes the knight, the pawn recapture attacks the queen."),
                                              bindings=(("rook", rook), ("pawn", pawn)), lines=((move, take, back),))


@rule(when=in_check)
def bishop_takes_knight_before_heavy_pieces(context):
    board = context.board
    for move in context.query(moves_by(chess.BISHOP, target=chess.KNIGHT)):
        end = move.to_square
        if not board.checkers_mask() & chess.BB_SQUARES[end]:
            continue
        replies = tuple(board.generate_legal_captures(from_mask=board.queens | board.rooks, to_mask=chess.BB_SQUARES[end]))
        if replies:
            for back in context.captures_on_landing(move):
                if board.piece_type_at(back.from_square) == chess.PAWN:
                    yield Explanation(move, "bishop_takes_checking_knight_on_pawn_guarded_square",
                                      ("The bishop takes the checking knight on a pawn-guarded square,"
                                       " keeping the heavy pieces out of the exchange."),
                                      lines=((move, back), *((other,) for other in replies)))


@rule(moves=moves_by(chess.PAWN, target=chess.BISHOP))
def pawn_takes_bishop_with_queen_tempo(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        queens = chess.BB_PAWN_ATTACKS[us][move.to_square] & board.pieces_mask(chess.QUEEN, not us)
        if queens:
            yield Explanation(move, "pawn_takes_bishop_attacking_queen",
                              ("The pawn takes the bishop and attacks the queen.",),
                              bindings=(("queen", chess.lsb(queens)),), lines=((move,),))


@rule(moves=moves_by(chess.BISHOP, target=chess.PAWN, to_mask=CENTER))
def bishop_takes_pawn_under_rook_cover(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        rooks = board.pieces_mask(chess.ROOK, us) & chess.BB_FILES[chess.square_file(end)]
        if (chess.popcount(rooks) >= 2 and board.attackers_mask(us, end) & rooks
                and context.child(move).attacks_mask(end) & board.pieces_mask(chess.QUEEN, not us)):
            for reply in context.captures_on_landing(move):
                if board.piece_type_at(reply.from_square) != chess.ROOK:
                    continue
                after = play(context.child(move), reply)
                for back in after.generate_legal_captures(from_mask=rooks, to_mask=chess.BB_SQUARES[end]):
                    yield Explanation(move, "bishop_takes_pawn_attacking_queen_with_doubled_rooks",
                                      ("The bishop takes with tempo on the queen. A rook exchange on that square"
                                       " can be answered by the front rook of the doubled pair."),
                                      lines=((move, reply, back),))


@rule(moves=moves_by(chess.ROOK, target=chess.ROOK, to_mask=CENTER))
def contest_rooks_with_queen_and_bishop(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        cover = board.attackers_mask(us, end)
        if cover & board.queens and cover & board.bishops:
            yield Explanation(move, "rook_takes_central_rook_under_bishop_and_queen_cover",
                              ("The rook takes on a square guarded by both bishop and queen.",),
                              lines=((move,),))
        for queen in chess.scan_forward(cover & board.queens):
            if board.attackers_mask(not us, end) & board.bishops and board.attackers_mask(not us, end) & board.queens:
                yield Explanation(move, "queen_backed_rook_trades_against_bishop_and_queen",
                                  ("A rook exchange on the central file keeps the queen out of the opposing battery.",),
                                  bindings=(("queen", queen),), lines=((move,),))


@rule(moves=moves_by(chess.ROOK, check=True))
def checking_rook_unmasks_bishop_on_queen(context, moves):
    board = context.board
    us = board.turn
    queens = board.pieces_mask(chess.QUEEN, not us)
    if not queens:
        return
    for move in moves:
        child = context.child(move)
        for bishop in chess.scan_forward(board.attackers_mask(us, move.from_square) & board.bishops):
            revealed = child.attacks_mask(bishop) & ~board.attacks_mask(bishop) & queens
            for queen in chess.scan_forward(revealed):
                take = chess.Move(bishop, queen)
                lines = []
                for reply in child.legal_moves:
                    after = play(child, reply)
                    if after.piece_type_at(queen) != chess.QUEEN or not after.is_legal(take):
                        continue
                    lines.append((move, reply, take))
                    mate = next(mating_checks(play(after, take)), None)
                    if mate:
                        yield Explanation(None, "taking_revealed_queen_can_allow_mate",
                                          ("After this defense, following through on the queen attack permits immediate mate.",),
                                          lines=((move, reply, take, mate),))
                if lines:
                    yield Explanation(move, "rook_check_uncovers_bishop_attack_on_queen",
                                      ("The rook checks and uncovers a bishop attack on the queen.",),
                                      bindings=(("bishop", bishop), ("queen", queen)), lines=tuple(lines))


@rule(moves=moves_by(chess.PAWN, from_mask=chess.BB_FILE_H, capture=False))
def pawn_makes_flight_under_queen_cover(context, moves):
    board = context.board
    us = board.turn
    king = board.king(us)
    if not board.queens or not chess.BB_SQUARES[king] & chess.BB_BACKRANKS:
        return
    if any(board.generate_legal_moves(from_mask=chess.BB_SQUARES[king], to_mask=~chess.BB_BACKRANKS)):
        return  # The king already has an exit from the back rank.
    for move in moves:
        if chess.square_distance(king, move.from_square) != 1:
            continue
        child = context.child(move)
        if child.is_attacked_by(not us, move.from_square):
            continue
        for take in context.captures_on_landing(move):
            if board.piece_type_at(take.from_square) != chess.QUEEN:
                continue
            after = play(child, take)
            for back in after.generate_legal_captures(from_mask=after.queens, to_mask=chess.BB_SQUARES[move.to_square]):
                yield Explanation(move, "h_pawn_creates_flight_with_queen_answer_to_capture",
                                  ("The pawn makes a flight square for the king. If the opposing queen takes,"
                                   " the friendly queen can recapture."),
                                  lines=((move, take, back),))


@rule(moves=moves_by(chess.QUEEN, target=chess.QUEEN))
def queen_exchange_in_front_of_rook(context, moves):
    board = context.board
    for move in moves:
        for back in context.captures_on_landing(move):
            if board.piece_type_at(back.from_square) == chess.ROOK and chess.BB_SQUARES[back.from_square] & CENTER:
                yield Explanation(move, "trade_queens_with_central_rook_recapture",
                                  ("The queen trade draws the opposing rook out of the center.",),
                                  lines=((move, back),))


def queen_trade_vacates_rook_file(board, check, pawn):
    """The queen checks on the rook's line to a pawn defended by a queen."""
    us = board.turn
    file = chess.BB_FILES[chess.square_file(pawn)]
    rooks = board.attackers_mask(us, pawn) & board.rooks & file
    guards = board.attackers_mask(not us, pawn) & board.queens
    if not rooks or not guards or not chess.between(chess.lsb(rooks), pawn) & chess.BB_SQUARES[check.to_square]:
        return
    checked = play(board, check)
    if not checked.attacks_mask(check.to_square) & chess.BB_SQUARES[pawn]:
        return
    for block in checked.generate_legal_moves(from_mask=guards, to_mask=~checked.occupied):
        after = play(checked, block)
        trade = chess.Move(check.to_square, block.to_square)
        if not after.is_legal(trade) or not after.gives_check(trade):
            continue
        traded = play(after, trade)
        for back in traded.generate_legal_captures(from_mask=traded.kings, to_mask=chess.BB_SQUARES[trade.to_square]):
            ready = play(traded, back)
            for take in ready.generate_legal_captures(from_mask=rooks, to_mask=chess.BB_SQUARES[pawn]):
                if not exchange_on(play(ready, take), pawn)[0]:
                    yield check, block, trade, back, take


@rule(moves=moves_by(chess.QUEEN, capture=False, check=True))
def check_in_front_of_rook(context, moves):
    board = context.board
    for check in moves:
        end = check.to_square
        file = chess.BB_FILES[chess.square_file(end)]
        pawns = context.child(check).attacks_mask(end) & file & board.pieces_mask(chess.PAWN, not board.turn)
        for pawn in chess.scan_forward(pawns):
            for line in queen_trade_vacates_rook_file(board, check, pawn):
                yield Explanation(check, "queen_check_allows_rook_to_recover_pawn_after_queen_trade",
                                  ("The queen checks on the file where the rook attacks a pawn."
                                   " A block by the defending queen lets us swap queens and take the pawn.",),
                                  lines=(line,))


@rule(moves=moves_by(chess.PAWN, capture=False, from_mask=CENTER))
def push_before_queen_check(context, moves):
    board = context.board
    us = board.turn
    if not board.pieces_mask(chess.ROOK, us) or not board.pieces_mask(chess.QUEEN, not us):
        return
    for move in moves:
        start, end = move.from_square, move.to_square
        support = board.attackers_mask(us, start)
        if not (support & board.queens and support & board.rooks):
            continue
        for take in context.captures_on_landing(move):
            if board.piece_type_at(take.from_square) != chess.PAWN:
                continue
            after = play(context.child(move), take)
            for check in after.generate_legal_moves(from_mask=after.queens, to_mask=chess.BB_SQUARES[start]):
                if after.gives_check(check):
                    for line in queen_trade_vacates_rook_file(after, check, end):
                        yield Explanation(move, "center_push_frees_queen_check_with_rook_recovery",
                                          ("The push frees the checking square. After a pawn capture"
                                           " a queen check and trade can leave the rook to recover the pawn.",),
                                          lines=((move, take, *line),))
