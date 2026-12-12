"""Piece safety."""

import chess

from ..core import Explanation
from ..geometry import mating_checks, play
from ..queries import moves_by, queen_targets_pawn_in_front_of_corner_rook
from ..registry import rule


@rule()
def paired_pawns_block_queen_bishop_mate(context):
    board = context.board
    color = board.turn
    if board.is_check():
        return
    pawns = board.pieces_mask(chess.PAWN, color)
    enemy_bishops = board.pieces_mask(chess.BISHOP, not color)
    enemy_queens = board.pieces(chess.QUEEN, not color)
    if not pawns or not enemy_bishops or not enemy_queens:
        return
    passed = play(board, chess.Move.null())
    for queen in enemy_queens:
        for threat in mating_checks(passed, chess.BB_SQUARES[queen]):
            mated = play(passed, threat)
            support = mated.attackers_mask(not color, threat.to_square) & enemy_bishops
            if not support:
                continue
            blocks = chess.between(queen, threat.to_square)
            for move in board.generate_legal_moves(from_mask=pawns, to_mask=blocks):
                child = context.child(move)
                defenders = child.attackers_mask(color, move.to_square) & pawns
                if defenders.bit_count() >= 2 and not any(mating_checks(child)):
                    yield Explanation(
                        move, "paired_pawns_block_queen_bishop_mate",
                        ("The pawn blocks the queen's mating diagonal and two friendly pawns guard the block.",),
                        bindings=(("block", move.to_square), ("mate_destination", threat.to_square)),
                        lines=((move,),),
                    )


@rule()
def knight_evades_rook_and_attacks_other_rook(context):
    board = context.board
    color = board.turn
    knights = board.pieces_mask(chess.KNIGHT, color)
    rooks = board.pieces_mask(chess.ROOK, not color)
    if rooks.bit_count() < 2:
        return
    for knight in chess.scan_forward(knights):
        attackers = board.attackers_mask(not color, knight) & rooks
        if not attackers:
            continue
        for move in board.generate_legal_moves(from_mask=chess.BB_SQUARES[knight]):
            targets = chess.BB_KNIGHT_ATTACKS[move.to_square] & rooks & ~attackers
            if not targets or board.is_capture(move):
                continue
            if not context.captures_on_landing(move):
                yield Explanation(
                    move, "knight_evades_rook_and_attacks_other_rook",
                    ("The knight escapes one rook's line and attacks the other rook.",),
                    bindings=(("knight", move.to_square), ("attacking_rook", chess.lsb(attackers)),
                              ("threatened_rook", chess.lsb(targets))),
                    lines=((move,),),
                )


@rule(moves=moves_by(chess.BISHOP))
def bishop_evades_rook_under_queen_and_pawn_cover(context, moves):
    board = context.board
    color = board.turn
    queens = board.pieces_mask(chess.QUEEN, color)
    pawns = board.pieces_mask(chess.PAWN, color)
    enemy_rooks = board.pieces_mask(chess.ROOK, not color)
    for move in moves:
        source, target = move.from_square, move.to_square
        if board.is_capture(move) or not board.attackers_mask(not color, source) & enemy_rooks:
            continue
        child = context.child(move)
        landing = chess.BB_SQUARES[target]
        for take in child.generate_legal_captures(from_mask=enemy_rooks, to_mask=landing):
            replies = tuple(play(child, take).generate_legal_captures(to_mask=landing))
            recapturers = chess.SquareSet(reply.from_square for reply in replies)
            if recapturers & queens and recapturers & pawns:
                yield Explanation(
                    move, "bishop_evades_rook_under_queen_and_pawn_cover",
                    ("The bishop leaves the rook's attack. If the other rook takes, the queen or a pawn can recapture.",),
                    bindings=(("bishop", target), ("opposing_rook", take.from_square)),
                    lines=tuple((move, take, reply) for reply in replies
                                if chess.BB_SQUARES[reply.from_square] & (queens | pawns)),
                )


@rule()
def king_steps_off_queen_file_to_guard_pawn(context):
    board = context.board
    color = board.turn
    king = board.king(color)
    home_rank = chess.BB_RANK_1 if color else chess.BB_RANK_8
    if king is None or not chess.BB_SQUARES[king] & home_rank or not board.has_kingside_castling_rights(color):
        return
    for queen in board.pieces(chess.QUEEN, not color):
        for pawn in queen_targets_pawn_in_front_of_corner_rook(board, queen, not color):
            if board.attackers_mask(color, pawn):
                continue
            for move in board.generate_legal_moves(from_mask=chess.BB_SQUARES[king], to_mask=home_rank):
                landing = move.to_square
                if not chess.BB_KING_ATTACKS[landing] & chess.BB_SQUARES[pawn]:
                    continue
                if board.is_castling(move) or chess.square_file(landing) == chess.square_file(queen):
                    continue
                child = context.child(move)
                take = chess.Move(queen, pawn)
                if take not in child.legal_moves:
                    continue
                take_back = chess.Move(landing, pawn)
                if take_back in play(child, take).legal_moves:
                    yield Explanation(
                        move, "king_steps_off_queen_file_to_guard_pawn",
                        ("The king covers the attacked pawn while staying off the opposing queen's file.",),
                        bindings=(("king", landing), ("shelter_pawn", pawn)),
                        lines=((move, take, take_back),),
                    )


@rule(moves=moves_by(chess.QUEEN, target=chess.QUEEN))
def rook_backed_knight_screens_queen_exchange(context, moves):
    board = context.board
    color = board.turn
    queens = board.pieces_mask(chess.QUEEN, color)
    enemy_queens = board.pieces_mask(chess.QUEEN, not color)
    knights = board.pieces_mask(chess.KNIGHT, color)
    enemy_knights = board.pieces_mask(chess.KNIGHT, not color)
    rooks = board.pieces_mask(chess.ROOK, color)
    if not all((queens, enemy_queens, knights, enemy_knights, rooks)):
        return
    for exchange in moves:
        screen = chess.between(exchange.from_square, exchange.to_square)
        if not screen:
            continue
        recapture = next(context.child(exchange).generate_legal_captures(
            from_mask=enemy_knights, to_mask=chess.BB_SQUARES[exchange.to_square]), None)
        if recapture is None:
            continue
        for move in board.generate_legal_moves(from_mask=knights, to_mask=screen):
            child = context.child(move)
            take = chess.Move(exchange.to_square, move.to_square)
            if take not in child.legal_moves:
                continue
            rook_reply = next(play(child, take).generate_legal_captures(
                from_mask=rooks, to_mask=chess.BB_SQUARES[move.to_square]), None)
            if rook_reply:
                yield Explanation(
                    move, "rook_backed_knight_screens_queen_exchange",
                    ("The knight screens the two queens and a rook can recapture if the queen takes it.",
                     "Taking with the queen instead would bring the opposing knight to the exchange square."),
                    bindings=(("knight", move.to_square), ("rook", rook_reply.from_square)),
                    lines=((move, take, rook_reply), (exchange, recapture)),
                )
