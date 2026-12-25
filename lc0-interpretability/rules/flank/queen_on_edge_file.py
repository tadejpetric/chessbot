"""Pressure along a rook file and the intersecting queen diagonal."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import EDGE_FILES, moves_by
from ..registry import rule


@rule(moves=moves_by(chess.QUEEN, to_mask=EDGE_FILES, capture=False))
def attack_loose_pawn(context, moves):
    board = context.board
    us = board.turn
    pawns = board.pieces_mask(chess.PAWN, not us) & EDGE_FILES
    if not pawns:
        return
    for move in moves:
        end = move.to_square
        file = chess.BB_FILES[chess.square_file(end)]
        child = context.child(move)
        targets = pawns & child.attacks_mask(end) & file & ~board.attacks_mask(move.from_square)
        if not targets or context.captures_on_landing(move):
            continue
        for pawn in chess.scan_forward(targets):
            if not child.is_attacked_by(not us, pawn):
                yield Explanation(move, "queen_attacks_undefended_pawn_along_edge_file",
                                  ("The queen safely moves onto the file of an undefended edge pawn.",),
                                  bindings=(("pawn", pawn),), lines=((move,),))


def heavy_pieces_tied_to_pawns(board, rook):
    """Sole defenders of enemy pawns attacked by the rook."""
    tied = set()
    for pawn in chess.scan_forward(board.attacks_mask(rook) & board.pieces_mask(chess.PAWN, not board.turn)):
        guards = board.attackers_mask(not board.turn, pawn)
        if guards.bit_count() == 1 and guards & (board.rooks | board.queens):
            tied.add(chess.lsb(guards))
    return tied


def cut_off_queen(context, push, queen, defend):
    """Check both capturing an interposing knight and defending with the rook."""
    board = context.board
    us = board.turn
    child = context.child(push)
    end = push.to_square
    guards = child.attackers_mask(us, end) & board.queens
    for guard in chess.scan_forward(guards):
        between = chess.between(guard, end)
        for jump in child.generate_legal_moves(from_mask=board.knights, to_mask=between):
            if not child.attackers_mask(not us, jump.to_square) & board.pawns:
                continue
            after = play(child, jump)
            if not after.is_attacked_by(not us, end) or after.is_attacked_by(us, end) or not after.is_legal(defend):
                continue
            defended = play(after, defend)
            for take in after.generate_legal_captures(from_mask=board.bishops, to_mask=chess.BB_SQUARES[jump.to_square]):
                # If we defend instead, can the knight chase this bishop
                # and attack a second target from a pawn-supported post?
                forks = chess.BB_KNIGHT_ATTACKS[take.from_square] & ~defended.occupied
                jumps = defended.generate_legal_moves(from_mask=chess.BB_SQUARES[jump.to_square], to_mask=forks)
                onward = next((m for m in jumps
                               if defended.attackers_mask(not us, m.to_square) & board.pawns
                               and chess.BB_KNIGHT_ATTACKS[m.to_square] & defended.pieces_mask(chess.PAWN, us)), None)
                if not onward:
                    continue
                taken = play(after, take)
                for back in taken.generate_legal_captures(from_mask=board.pawns, to_mask=chess.BB_SQUARES[jump.to_square]):
                    if play(taken, back).checkers_mask() & chess.BB_SQUARES[queen]:
                        yield (push, jump, take, back), (push, jump, defend, onward)


@rule(moves=moves_by(chess.ROOK, to_mask=EDGE_FILES, capture=False))
def defend_before_pushing(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        file = chess.BB_FILES[chess.square_file(move.to_square)]
        guarded = context.child(move).attacks_mask(move.to_square) & file & board.pieces_mask(chess.PAWN, us)
        for pawn in chess.scan_forward(guarded):
            queens = board.attackers_mask(not us, pawn) & file & board.queens
            if (not queens or exchange_on(context.child(move), pawn)[0]
                    or heavy_pieces_tied_to_pawns(board, move.from_square)):
                continue
            for push in board.generate_legal_moves(from_mask=chess.BB_SQUARES[pawn], to_mask=file):
                for lines in cut_off_queen(context, push, chess.lsb(queens), move):
                    yield Explanation(move, "rook_guards_edge_pawn_before_knight_cuts_queen_defense",
                                      ("The rook guards the attacked pawn. Advancing first lets a knight"
                                       " cut off the queen and threaten a fork. Exchanging that knight"
                                       " allows a discovered check.",), lines=((move,), *lines))


@rule(moves=moves_by(chess.ROOK, to_mask=EDGE_FILES & chess.BB_BACKRANKS, capture=False))
def support_queen_before_capture(context, moves):
    board = context.board
    us = board.turn
    pawns = board.pieces_mask(chess.PAWN, not us) & EDGE_FILES
    if not pawns:
        return
    for move in moves:
        file = chess.BB_FILES[chess.square_file(move.to_square)]
        queens = context.child(move).attacks_mask(move.to_square) & file & board.pieces_mask(chess.QUEEN, us)
        for take in board.generate_legal_captures(from_mask=queens, to_mask=pawns & file):
            queen = take.from_square
            child = context.child(take)
            lost = board.attacks_mask(queen) & board.pieces_mask(chess.PAWN, us) & ~child.attacks_mask(take.to_square)
            for pawn in chess.scan_forward(lost):
                gain, line = exchange_on(child, pawn)
                if (gain and child.piece_type_at(line[0].from_square) == chess.ROOK
                        and not exchange_on(context.child(move), pawn)[0]):
                    yield Explanation(move, "rook_backs_edge_queen_keeping_pawn_guard_against_rook",
                                      ("The rook supports the queen on the edge file. Taking the pawn"
                                       " directly would let a rook win a pawn the queen guards.",),
                                      lines=((move,), (take, *line)))


@rule(moves=moves_by(chess.PAWN, from_mask=EDGE_FILES, capture=False))
def make_king_exit_on_queen_diagonal(context, moves):
    board = context.board
    us = board.turn
    king = board.king(us)
    if king is None or not chess.BB_SQUARES[king] & chess.BB_BACKRANKS:
        return
    for queen in board.pieces(chess.QUEEN, not us):
        screen = chess.between(queen, king) & board.occupied
        if (screen.bit_count() != 1 or not screen & board.pieces_mask(chess.PAWN, not us)
                or abs(chess.square_file(queen) - chess.square_file(king)) !=
                abs(chess.square_rank(queen) - chess.square_rank(king))):
            continue
        if not any(queen in heavy_pieces_tied_to_pawns(board, rook) for rook in board.pieces(chess.ROOK, us)):
            continue
        # A knight can invite a capture on a square where the reply by
        # the screening pawn would uncover the queen.
        posts = board.attacks_mask(chess.lsb(screen)) & ~board.occupied
        if not any(board.attackers_mask(not us, post) & board.knights
                   and board.attackers_mask(us, post) & board.bishops for post in chess.scan_forward(posts)):
            continue
        for move in moves:
            start = move.from_square
            if abs(move.to_square - start) != 8 or chess.square_distance(king, start) != 1:
                continue
            ready = play(context.child(move), chess.Move.null())
            if ready.is_legal(chess.Move(king, start)) and not context.captures_on_landing(move):
                yield Explanation(move, "short_edge_push_creates_exit_from_screened_queen_diagonal",
                                  ("A short pawn move makes an exit from the queen's screened diagonal"
                                   " while the rook maintains pressure on a pawn the queen guards.",),
                                  bindings=(("queen", queen), ("screen", chess.lsb(screen))), lines=((move,),))
