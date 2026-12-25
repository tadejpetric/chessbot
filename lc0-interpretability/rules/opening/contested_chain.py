"""Development during a central pawn exchange."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import CENTER, moves_by
from ..registry import rule


@rule(moves=moves_by(chess.KNIGHT, capture=False))
def knight_supplies_recapture(context, moves):
    board = context.board
    us = board.turn
    center = board.pieces_mask(chess.PAWN, us) & CENTER
    if not center or board.is_check():
        return
    for move in moves:
        start, end = move.from_square, move.to_square
        targets = center & chess.BB_KNIGHT_ATTACKS[end] & ~chess.BB_KNIGHT_ATTACKS[start]
        if not targets or not board.attackers_mask(not us, start) & board.bishops:
            continue
        child = context.child(move)
        if exchange_on(child, end)[0]:
            continue
        rival = play(board, chess.Move.null())
        for take in child.generate_legal_captures(from_mask=board.pawns, to_mask=targets):
            pawn = take.to_square
            if not rival.is_legal(take) or not exchange_on(rival, pawn)[0] or exchange_on(child, pawn)[0]:
                continue
            after = play(child, take)
            back = chess.Move(end, pawn)
            if not after.is_legal(back):
                continue
            loss, line = exchange_on(play(after, back), pawn)
            if not loss:
                yield Explanation(move, "knight_leaves_bishop_attack_to_save_center_pawn",
                                  ("The knight leaves the bishop's attack and supplies a recapture"
                                   " that prevents the loss of a central pawn.",),
                                  lines=((move, take, back, *line),))


@rule(moves=moves_by(chess.PAWN, target=chess.PAWN, to_mask=CENTER))
def recapture_opens_king_file(context, moves):
    board = context.board
    us = board.turn
    king = board.king(us)
    if king is None:
        return
    file = chess.BB_FILES[chess.square_file(king)]
    heavy = board.occupied_co[not us] & (board.queens | board.rooks) & file
    if not heavy:
        return
    for move in moves:
        if not chess.BB_SQUARES[move.from_square] & file:
            continue
        for reply in context.captures_on_landing(move):
            if not chess.BB_SQUARES[reply.from_square] & file & board.pawns:
                continue
            after = play(context.child(move), reply)
            checkers = after.checkers_mask() & heavy
            if not checkers:
                continue
            checker = chess.lsb(checkers)
            yield Explanation(move, "pawn_exchange_allows_discovered_file_check",
                              ("Both pawns leave the king's file. The pawn recapture uncovers a check.",),
                              bindings=(("checker", checker),), lines=((move, reply),))
            screen = chess.between(king, checker) & ~board.occupied
            for develop in context.query(moves_by(chess.BISHOP, from_mask=chess.BB_BACKRANKS, capture=False)):
                if not chess.BB_SQUARES[develop.to_square] & screen or context.captures_on_landing(develop):
                    continue
                yield Explanation(develop, "develop_bishop_to_screen_discovered_recapture_check",
                                  ("The bishop develops onto the king's file. An immediate pawn exchange"
                                   " instead allows the opponent to open that file with check.",),
                                  lines=((develop,), (move, reply)))


@rule(moves=moves_by(chess.BISHOP, from_mask=chess.BB_BACKRANKS, capture=False))
def bishop_meets_pawn_chase(context, moves):
    board = context.board
    us = board.turn
    pawns = board.pieces_mask(chess.PAWN, not us) & CENTER
    knights = board.pieces_mask(chess.KNIGHT, us)
    if not pawns or not knights or not board.has_kingside_castling_rights(us):
        return
    for move in moves:
        child = context.child(move)
        end = move.to_square
        guards = child.attackers_mask(us, end) & board.queens
        if not guards or context.captures_on_landing(move):
            continue
        for push in child.generate_legal_moves(from_mask=pawns, to_mask=CENTER & child.attacks_mask(end)):
            square = push.to_square
            if child.is_capture(push) or not chess.BB_PAWN_ATTACKS[not us][square] & knights:
                continue
            after = play(child, push)
            take = chess.Move(end, square)
            if not after.is_legal(take):
                continue
            taken = play(after, take)
            support = taken.attackers_mask(us, square) & guards
            if support and not exchange_on(taken, square)[0]:
                yield Explanation(move, "develop_bishop_with_queen_behind_to_meet_knight_chase",
                                  ("The bishop develops in front of the queen. If the center pawn pushes"
                                   " against the knight, the bishop can take with queen support.",),
                                  bindings=(("queen", chess.lsb(support)),), lines=((move, push, take),))


@rule(moves=moves_by(chess.PAWN, target=chess.PAWN, to_mask=chess.BB_FILE_E))
def recapture_before_castling(context, moves):
    board = context.board
    us = board.turn
    if not any(board.is_kingside_castling(m) for m in board.generate_castling_moves()):
        return
    home = chess.BB_RANK_2 if us else chess.BB_RANK_7
    for move in moves:
        if not chess.BB_SQUARES[move.from_square] & home & chess.BB_FILE_D:
            continue
        shield = next((m for m in moves if m.to_square == move.to_square
                       and chess.BB_SQUARES[m.from_square] & home & chess.BB_FILE_F), None)
        if not shield or exchange_on(context.child(move), move.to_square)[0]:
            continue
        if not board.pieces_mask(chess.PAWN, not us) & chess.BB_FILE_E & CENTER:
            continue
        yield Explanation(move, "d_pawn_recaptures_keeping_f_pawn_for_castling",
                          ("Either pawn can take the advanced e-file pawn. In the face of another"
                           " central e-pawn the d-pawn capture preserves the f-pawn for short castling.",),
                          lines=((move,), (shield,)))
