"""Escaping with tempo, trading minor pieces and attacking passed pawns."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import CENTER, EDGE_FILES, moves_by, passed_pawns
from ..registry import rule


def knight_chases_passer(board, knight):
    passers = sum(chess.BB_SQUARES[p] for p in passed_pawns(board, not board.turn))
    if not passers:
        return
    for move in board.generate_legal_moves(from_mask=chess.BB_SQUARES[knight], to_mask=~board.occupied):
        targets = chess.BB_KNIGHT_ATTACKS[move.to_square] & passers
        if targets and not any(play(board, move).generate_legal_captures(to_mask=chess.BB_SQUARES[move.to_square])):
            yield move, chess.lsb(targets)


@rule(moves=moves_by(chess.BISHOP, target=chess.KNIGHT, to_mask=CENTER))
def trade_frees_edge_knight(context, moves):
    board = context.board
    us = board.turn
    for knight in chess.scan_forward(board.pieces_mask(chess.KNIGHT, us) & EDGE_FILES):
        if not board.attackers_mask(not us, knight) & board.bishops:
            continue
        for move in moves:
            for reply in context.captures_on_landing(move):
                if board.piece_type_at(reply.from_square) != chess.PAWN:
                    continue
                after = play(context.child(move), reply)
                for escape, pawn in knight_chases_passer(after, knight):
                    if pawn == reply.to_square and chess.BB_KNIGHT_ATTACKS[pawn] & chess.BB_SQUARES[escape.to_square]:
                        yield Explanation(move, "bishop_trade_frees_knight_escape_attacking_recapturing_pawn",
                                          ("The bishop removes a knight controlling an escape square.",
                                           "After a pawn recapture the attacked edge knight escapes with tempo on the pawn."),
                                          lines=((move, reply, escape),))


@rule(moves=moves_by(chess.PAWN, target=chess.BISHOP))
def pawn_takes_bishop_creating_passer(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        if move.to_square in passed_pawns(context.child(move), us) and not context.captures_on_landing(move):
            yield Explanation(move, "pawn_takes_bishop_creating_safe_passer",
                              ("The pawn takes the bishop and becomes a passed pawn without an immediate recapture.",),
                              lines=((move,),))


@rule()
def edge_knight_targets_passer(context):
    board = context.board
    if board.queens:
        return
    for knight in chess.scan_forward(board.pieces_mask(chess.KNIGHT, board.turn) & EDGE_FILES):
        for move, pawn in knight_chases_passer(board, knight):
            yield Explanation(move, "edge_knight_returns_to_attack_passer",
                              ("The knight comes off the edge with an attack on a passed pawn.",),
                              bindings=(("pawn", pawn),), lines=((move,),))


@rule(moves=moves_by(chess.PAWN, from_mask=EDGE_FILES, capture=False))
def pawn_chases_knight_attacking_passer(context, moves):
    board = context.board
    us = board.turn
    if board.queens:
        return
    for move in moves:
        attacked = chess.BB_PAWN_ATTACKS[us][move.to_square] & board.pieces_mask(chess.KNIGHT, not us)
        for knight in chess.scan_forward(attacked):
            for pawn in passed_pawns(board, us):
                if chess.BB_KNIGHT_ATTACKS[knight] & chess.BB_SQUARES[pawn] and board.attackers_mask(us, pawn) & board.bishops:
                    yield Explanation(move, "edge_pawn_drives_knight_off_bishop_backed_passer",
                                      ("The pawn attacks a knight threatening a bishop-protected passer.",),
                                      bindings=(("knight", knight), ("passer", pawn)))


@rule(moves=moves_by(chess.KNIGHT, capture=False))
def knight_offers_trade_to_create_passer(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        if not chess.BB_KNIGHT_ATTACKS[end] & board.pieces_mask(chess.ROOK, not us):
            continue
        for reply in context.captures_on_landing(move):
            if board.piece_type_at(reply.from_square) != chess.BISHOP:
                continue
            after = play(context.child(move), reply)
            for back in after.generate_legal_captures(from_mask=after.pawns, to_mask=chess.BB_SQUARES[end]):
                if end in passed_pawns(play(after, back), us):
                    yield Explanation(move, "knight_attacks_rook_inviting_bishop_trade_for_passer",
                                      ("The knight attacks a rook. A bishop exchange gives it a passed pawn in return.",),
                                      lines=((move, reply, back),))


@rule(moves=moves_by(chess.BISHOP, target=chess.KNIGHT))
def bishop_removes_knight_attacking_rook(context, moves):
    board = context.board
    for move in moves:
        threatened = chess.BB_KNIGHT_ATTACKS[move.to_square] & board.pieces_mask(chess.ROOK, board.turn)
        if threatened and not board.queens:
            yield Explanation(move, "bishop_takes_knight_attacking_rook_after_queen_trade",
                              ("The bishop takes a knight that threatens a rook.",),
                              bindings=(("rook", chess.lsb(threatened)),), lines=((move,),))
