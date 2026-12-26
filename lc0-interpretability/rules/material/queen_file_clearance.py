"""Alignments on a queen file and lines uncovered by minor pieces."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import CENTER, moves_by
from ..registry import rule


@rule(moves=moves_by(chess.KNIGHT, from_mask=chess.BB_BACKRANKS, capture=False))
def develop_against_queen_chase(context, moves):
    board = context.board
    us = board.turn
    # A knight can attack the queen, then return to the center to
    # screen off her pressure on a pawn. Develop to contest that post.
    for queen in board.pieces(chess.QUEEN, us):
        file = chess.BB_FILES[chess.square_file(queen)]
        threats = board.attacks_mask(queen) & file & board.pieces_mask(chess.KNIGHT, not us)
        for move in moves:
            posts = chess.BB_KNIGHT_ATTACKS[move.to_square] & CENTER & ~board.occupied
            if not threats or not posts or exchange_on(context.child(move), move.to_square)[0]:
                continue
            child = context.child(move)
            for chase in child.generate_legal_moves(from_mask=threats, to_mask=chess.BB_KNIGHT_ATTACKS[queen]):
                attacked = play(child, chase)
                jumps = chess.BB_KNIGHT_ATTACKS[chase.to_square] & posts
                if not jumps or exchange_on(attacked, chase.to_square)[0]:
                    continue
                for retreat in attacked.generate_legal_moves(from_mask=chess.BB_SQUARES[queen]):
                    ready = play(attacked, retreat)
                    pawn = ready.attacks_mask(retreat.to_square) & ready.pieces_mask(chess.PAWN, not us)
                    if not pawn or exchange_on(ready, retreat.to_square)[0]:
                        continue
                    for block in ready.generate_legal_moves(from_mask=chess.BB_SQUARES[chase.to_square], to_mask=jumps):
                        after = play(ready, block)
                        take = chess.Move(move.to_square, block.to_square)
                        if after.attacks_mask(retreat.to_square) & pawn != pawn and after.is_legal(take):
                            yield Explanation(move, "develop_knight_to_take_chaser_on_return_to_center",
                                              ("After a knight chases the queen she can target a pawn."
                                               " The developing knight can take the chaser if it blocks that line.",),
                                              lines=((move, chase, retreat, block, take),))


@rule(moves=moves_by(chess.ROOK, to_mask=chess.BB_BACKRANKS, capture=False))
def contest_opposing_queen_file(context, moves):
    board = context.board
    us = board.turn
    for queen in board.pieces(chess.QUEEN, not us):
        file = chess.BB_FILES[chess.square_file(queen)]
        pawns = board.attacks_mask(queen) & board.pieces_mask(chess.PAWN, us) & file
        for move in moves:
            if not file & chess.BB_SQUARES[move.to_square] or not pawns:
                continue
            child = context.child(move)
            if not child.attacks_mask(move.to_square) & pawns:
                continue
            ready = play(child, chess.Move.null())
            for push in ready.generate_legal_moves(from_mask=pawns):
                if abs(push.from_square - push.to_square) != 16:
                    continue
                after = play(ready, push)
                if (after.attacks_mask(push.to_square) & CENTER & board.pieces_mask(chess.PAWN, not us)
                        and after.attacks_mask(move.to_square) & chess.BB_SQUARES[push.to_square]):
                    yield Explanation(move, "rook_backs_double_push_against_center_on_opposing_queen_file",
                                      ("The rook guards the pawn facing the queen and will still guard it"
                                       " after a double push against the center.",),
                                      bindings=(("pawn", push.from_square), ("queen", queen)), lines=((move,),))


@rule(moves=moves_by(chess.KNIGHT, capture=False))
def knight_joins_queen_and_frees_rook(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        rooks = board.attackers_mask(us, move.from_square) & board.rooks & chess.BB_FILES[chess.square_file(move.from_square)]
        guarded = chess.BB_KNIGHT_ATTACKS[end] & board.pieces_mask(chess.PAWN, us)
        if not rooks or not guarded:
            continue
        child = context.child(move)
        for pawn in chess.scan_forward(guarded):
            file = chess.BB_FILES[chess.square_file(pawn)]
            if (board.attackers_mask(us, pawn) & file & board.queens
                    and board.attackers_mask(not us, pawn) & file & board.queens
                    and not exchange_on(child, end)[0]):
                yield Explanation(move, "knight_guards_pawn_between_queens_clearing_rook_file",
                                  ("The knight helps guard the pawn between opposing queens"
                                   " and steps off its rook's file.",),
                                  bindings=(("pawn", pawn), ("rook", chess.lsb(rooks))), lines=((move,),))


@rule(moves=moves_by(chess.KNIGHT, capture=False, to_mask=CENTER))
def knight_uncovers_bishop_trade(context, moves):
    board = context.board
    us = board.turn
    king = board.king(us)
    if king is None:
        return
    for move in moves:
        if not board.attackers_mask(us, move.to_square) & board.pawns:
            continue
        child = context.child(move)
        for take in child.generate_legal_captures(from_mask=child.bishops, to_mask=child.bishops):
            if chess.between(take.from_square, take.to_square) & board.occupied != chess.BB_SQUARES[move.from_square]:
                continue
            back = chess.Move(king, take.to_square)
            if play(child, take).is_legal(back) and not exchange_on(child, move.to_square)[0]:
                yield Explanation(move, "knight_takes_pawn_supported_center_uncovering_bishop_trade",
                                  ("A pawn covers the knight in the center. Vacating the diagonal"
                                   " lets the bishops trade with a king recapture.",), lines=((move, take, back),))


@rule(moves=moves_by(chess.KNIGHT, capture=True))
def knight_instead_of_exposing_queen(context, moves):
    board = context.board
    for move in moves:
        end = move.to_square
        if not board.rooks or not board.pieces_mask(chess.QUEEN, not board.turn):
            continue
        for alt in board.generate_legal_captures(from_mask=board.queens, to_mask=chess.BB_SQUARES[end]):
            child = context.child(alt)
            for check in child.generate_legal_moves(from_mask=child.queens):
                if not child.gives_check(check):
                    continue
                after = play(child, check)
                newly = after.attackers_mask(child.turn, end) & child.rooks & ~child.attackers_mask(child.turn, end)
                if newly and not exchange_on(after, check.to_square)[0]:
                    yield Explanation(move, "knight_capture_avoids_queen_check_unmasking_rook",
                                      ("Taking with the queen lets the opposing queen check"
                                       " and uncover a rook attack on the capturing queen.",),
                                      bindings=(("rook", chess.lsb(newly)),), lines=((move,), (alt, check)))


@rule(moves=moves_by(chess.KNIGHT, capture=False, to_mask=CENTER))
def knight_blocks_rook_and_targets_queen_screen(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        file = chess.BB_FILES[chess.square_file(end)]
        if (not board.attackers_mask(not us, end) & board.rooks & file
                or not board.attackers_mask(us, end) & board.pawns
                or exchange_on(context.child(move), end)[0]):
            continue
        targets = chess.BB_KNIGHT_ATTACKS[end] & board.pieces_mask(chess.PAWN, not us)
        for pawn in chess.scan_forward(targets):
            if not board.attackers_mask(not us, pawn) & board.queens:
                continue
            for guard in chess.scan_forward(board.attacks_mask(pawn) & board.pieces_mask(chess.KNIGHT, not us)):
                if context.child(move).attackers_mask(us, guard) & board.queens:
                    yield Explanation(move, "knight_blocks_rook_targeting_guard_of_queen_attacked_knight",
                                      ("Under pawn cover the knight steps onto the opposing rook's file."
                                       " It attacks the pawn shielding a knight from a queen capture.",),
                                      bindings=(("pawn", pawn), ("knight", guard)), lines=((move,),))
