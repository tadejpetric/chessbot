"""Contesting a file occupied by a queen and a forward rook."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import moves_by
from ..registry import rule


def rook_batteries(board, color):
    for rook in board.pieces(chess.ROOK, color):
        file = chess.BB_FILES[chess.square_file(rook)]
        queens = board.attackers_mask(color, rook) & board.queens & file
        for queen in chess.scan_forward(queens):
            if (rook > queen) == color:
                yield rook, queen


@rule(moves=moves_by(chess.QUEEN, from_mask=chess.BB_BACKRANKS, capture=False))
def prepare_rook_exchange(context, moves):
    board = context.board
    us = board.turn
    for rook, defender in rook_batteries(board, not us):
        if exchange_on(board, rook)[0]:
            continue
        for move in moves:
            child = context.child(move)
            queen = move.to_square
            if (child.is_check() or not child.attacks_mask(queen) & chess.BB_SQUARES[rook]
                    or context.captures_on_landing(move)):
                continue
            # Find a newly legal rook challenge with a queen recapture
            # against the forward rook's capture with check.
            ready = play(child, chess.Move.null())
            file = chess.BB_FILES[chess.square_file(rook)]
            for contest in ready.generate_legal_moves(from_mask=ready.rooks, to_mask=file & chess.BB_BACKRANKS):
                if board.is_legal(contest) or ready.is_capture(contest):
                    continue
                faced = play(ready, contest)
                take = chess.Move(rook, contest.to_square)
                if not faced.is_legal(take) or not faced.gives_check(take):
                    continue
                back = chess.Move(queen, contest.to_square)
                if play(faced, take).is_legal(back):
                    yield Explanation(move, "queen_attacks_forward_rook_and_clears_rook_challenge_with_recapture",
                                      ("The queen attacks the defended rook and clears a rook move onto its file."
                                       " The queen can recapture if the opposing rook takes with check.",),
                                      bindings=(("rook", rook), ("defender", defender), ("entry", contest.to_square)),
                                      lines=((move,),))


@rule(moves=moves_by(chess.PAWN, capture=False))
def reinforce_forward_rook(context, moves):
    board = context.board
    us = board.turn
    for rook, queen in rook_batteries(board, us):
        attackers = board.attackers_mask(not us, rook) & board.queens
        if not attackers:
            continue
        for move in moves:
            if not chess.BB_PAWN_ATTACKS[us][move.to_square] & chess.BB_SQUARES[rook]:
                continue
            child = context.child(move)
            if exchange_on(child, move.to_square)[0]:
                continue
            for attacker in chess.scan_forward(attackers):
                take = chess.Move(attacker, rook)
                back = chess.Move(move.to_square, rook)
                if child.is_legal(take) and play(child, take).is_legal(back):
                    yield Explanation(move, "pawn_reinforces_queen_backed_rook_against_queen_capture",
                                      ("The pawn advances to defend the forward rook."
                                       " It can recapture in place of the queen behind the rook.",),
                                      bindings=(("queen", queen),), lines=((move, take, back),))


@rule(moves=moves_by(chess.KNIGHT, capture=False))
def knight_blocks_forward_rook_and_guards_pawn_entry(context, moves):
    board = context.board
    us = board.turn
    king = board.king(us)
    if king is None:
        return
    for rook, _ in rook_batteries(board, not us):
        if not board.attackers_mask(us, rook) & board.queens or exchange_on(board, rook)[0]:
            continue
        entry = rook + (-8 if us else 8)
        if not 0 <= entry < 64 or not chess.BB_KING_ATTACKS[king] & chess.BB_SQUARES[entry]:
            continue
        if not board.attackers_mask(us, entry) & board.queens:
            continue
        for move in moves:
            if move.to_square != entry or exchange_on(context.child(move), entry)[0]:
                continue
            for guard in chess.scan_forward(chess.BB_PAWN_ATTACKS[us][rook] & chess.BB_KNIGHT_ATTACKS[entry]):
                if board.attackers_mask(us, guard) & board.pawns:
                    continue
                child = context.child(move)
                for push in child.generate_legal_moves(from_mask=child.pawns, to_mask=chess.BB_SQUARES[guard]):
                    if not child.is_capture(push):
                        yield Explanation(move, "knight_blocks_rook_entry_and_covers_supporting_pawn_push",
                                          ("The knight blocks the forward rook beside the king under queen cover."
                                           " It also controls where a pawn could advance to defend the rook.",),
                                          bindings=(("rook", rook), ("guard", guard)), lines=((move, push),))


@rule(moves=moves_by(chess.ROOK, target=chess.ROOK, check=True))
def trade_double_attacked_rook(context, moves):
    board = context.board
    for move in moves:
        start = move.from_square
        if chess.square_file(start) != chess.square_file(move.to_square):
            continue
        attacker = chess.BB_SQUARES[move.to_square]
        if not board.attackers_mask(not board.turn, start) & attacker:
            continue
        queens = board.attackers_mask(not board.turn, start) & board.queens
        for reply in context.captures_on_landing(move):
            if chess.BB_SQUARES[reply.from_square] & queens:
                yield Explanation(move, "exchange_double_attacked_rook_with_check",
                                  ("The rook facing an opposing rook and queen takes the rook with check."
                                   " The attacking queen can take back.",),
                                  lines=((move, reply),))


@rule(moves=moves_by(chess.ROOK, target=chess.ROOK))
def trade_against_pawn_supported_rook(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        target = move.to_square
        if chess.square_file(target) != chess.square_file(move.from_square):
            continue
        queens = board.attackers_mask(us, target) & board.queens
        if not queens:
            continue
        replies = context.captures_on_landing(move)
        child = context.child(move)
        for pawn in replies:
            if child.piece_type_at(pawn.from_square) != chess.PAWN or pawn.promotion:
                continue
            for queen in chess.scan_forward(queens & chess.BB_PAWN_ATTACKS[not us][target]):
                take = chess.Move(queen, target)
                for reply in replies:
                    if child.piece_type_at(reply.from_square) != chess.QUEEN:
                        continue
                    recaptured = play(child, reply)
                    if recaptured.is_legal(take) and play(recaptured, take).is_legal(pawn):
                        yield Explanation(move, "rook_trade_offers_queen_trade_or_pawn_chase",
                                          ("After a pawn recapture the pawn attacks our queen."
                                           " A queen recapture permits a queen trade on the same square.",),
                                          lines=((move, pawn), (move, reply, take, pawn)))


@rule(moves=moves_by(chess.PAWN, capture=False))
def defend_rook_support(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        guards = chess.BB_PAWN_ATTACKS[us][move.to_square] & board.pieces_mask(chess.PAWN, us)
        for guard in chess.scan_forward(guards):
            rooks = chess.BB_PAWN_ATTACKS[us][guard] & board.pieces_mask(chess.ROOK, us)
            knights = board.attackers_mask(not us, guard) & board.knights
            if not rooks or not knights:
                continue
            child = context.child(move)
            for rook in chess.scan_forward(rooks):
                if not board.attackers_mask(not us, rook) & board.queens:
                    continue
                for take in child.generate_legal_captures(from_mask=knights, to_mask=chess.BB_SQUARES[guard]):
                    back = chess.Move(move.to_square, guard)
                    if play(child, take).is_legal(back):
                        yield Explanation(move, "pawn_defends_rook_support_against_knight",
                                          ("The advanced pawn supports a rook under queen attack."
                                           " A second pawn can replace it if the knight takes.",),
                                          bindings=(("rook", rook),), lines=((move, take, back),))
