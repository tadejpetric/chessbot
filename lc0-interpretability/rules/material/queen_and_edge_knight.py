"""Attacks on an edge file and queen moves that exploit a knight's duties."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import EDGE_FILES, moves_by
from ..registry import rule


@rule(moves=moves_by(chess.PAWN, capture=False))
def pawn_attacks_queen_in_front_of_rook(context, moves):
    board = context.board
    us = board.turn
    queens = board.pieces_mask(chess.QUEEN, not us)
    if not queens or not board.pieces_mask(chess.ROOK, us):
        return
    for move in moves:
        end = move.to_square
        if not (chess.BB_PAWN_ATTACKS[us][end] & queens
                and chess.square_file(end) == chess.square_file(board.king(not us))):
            continue
        file = chess.BB_FILES[chess.square_file(end)]
        for take in context.captures_on_landing(move):
            if board.piece_type_at(take.from_square) != chess.QUEEN:
                continue
            after = play(context.child(move), take)
            for back in after.generate_legal_captures(from_mask=board.rooks & file, to_mask=chess.BB_SQUARES[end]):
                yield Explanation(move, "rook_backed_pawn_attacks_queen_on_enemy_king_file",
                                  ("A pawn advances on the king's file with tempo on the queen."
                                   " A queen capture loses the queen to the rook.",), lines=((move, take, back),))
                # A rook behind the queen can also answer a capture of its
                # partner on the wing. Drive the queen first in this setup.
                queen = take.from_square
                defenders = board.attackers_mask(not us, queen) & board.rooks & chess.BB_FILES[chess.square_file(queen)]
                for rook in chess.scan_forward(defenders):
                    partners = board.attacks_mask(rook) & board.pieces_mask(chess.ROOK, not us)
                    if partners:
                        yield Explanation(move, "pawn_tempo_against_queen_backed_by_connected_rooks",
                                          ("The pawn drives at a queen backed by a rook that also guards its partner.",),
                                          bindings=(("queen", queen), ("rook", rook), ("partner", chess.lsb(partners))),
                                          lines=((move, take, back),))


@rule(moves=moves_by(chess.QUEEN, target=chess.PAWN))
def queen_takes_pawn_with_knight_tempo(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        if context.captures_on_landing(move):
            continue
        child = context.child(move)
        targets = child.attacks_mask(end)
        if chess.BB_SQUARES[end] & EDGE_FILES:
            for knight in chess.scan_forward(targets & board.pieces_mask(chess.KNIGHT, not us) & EDGE_FILES):
                if not child.is_attacked_by(not us, knight):
                    yield Explanation(move, "queen_takes_edge_pawn_attacking_undefended_knight",
                                      ("The queen takes the edge pawn and attacks an undefended knight on the rim.",),
                                      bindings=(("knight", knight),), lines=((move,),))
        for knight in chess.scan_forward(targets & board.pieces_mask(chess.KNIGHT, us)):
            if not board.attackers_mask(not us, knight) & board.queens:
                continue
            for pawn in chess.scan_forward(targets & board.pieces_mask(chess.PAWN, not us)):
                if child.is_pinned(not us, pawn) and chess.between(end, child.king(not us)) & chess.BB_SQUARES[pawn]:
                    yield Explanation(move, "queen_takes_pawn_pinning_neighbor_and_guarding_knight",
                                      ("The queen captures a pawn, pins another to the king and covers a knight"
                                       " attacked by the opposing queen.",),
                                      bindings=(("pawn", pawn), ("knight", knight)), lines=((move,),))


@rule(moves=moves_by(chess.ROOK, to_mask=EDGE_FILES))
def rook_on_knight_file(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        file = chess.BB_FILES[chess.square_file(end)]
        knights = board.pieces_mask(chess.KNIGHT, not us) & file
        if not knights:
            continue
        child = context.child(move)
        for take in context.captures_on_landing(move):
            if board.piece_type_at(take.from_square) != chess.QUEEN:
                continue
            after = play(child, take)
            for back in after.generate_legal_captures(from_mask=board.queens, to_mask=chess.BB_SQUARES[end]):
                if (not board.is_capture(move) and chess.BB_SQUARES[take.from_square] & file
                        and chess.between(end, chess.lsb(knights)) & chess.BB_SQUARES[take.from_square]):
                    yield Explanation(move, "rook_attacks_queen_in_front_of_edge_knight",
                                      ("The rook attacks a queen on the edge knight's file."
                                       " Taking the rook allows a queen recapture.",), lines=((move, take, back),))
                if (board.piece_type_at(end) == chess.PAWN and child.attacks_mask(end) & knights
                        and chess.between(back.from_square, end) & chess.BB_SQUARES[take.from_square]):
                    yield Explanation(move, "rook_takes_edge_pawn_with_xray_queen_recapture",
                                      ("The rook takes with tempo on the knight. Capturing the rook moves"
                                       " the enemy queen out of the way of a queen recapture.",),
                                      lines=((move, take, back),))


@rule(moves=moves_by(chess.QUEEN, capture=False))
def queen_escapes_to_attack_two_targets(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        start, end = move.from_square, move.to_square
        threats = board.attackers_mask(not us, start)
        if not threats & (board.rooks | board.knights):
            continue
        child = context.child(move)
        cover = child.attackers_mask(us, end)
        if threats & board.rooks and cover & board.knights and cover & board.pawns:
            for take in context.captures_on_landing(move):
                if board.piece_type_at(take.from_square) != chess.QUEEN:
                    continue
                after = play(child, take)
                for back in after.generate_legal_captures(from_mask=board.knights, to_mask=chess.BB_SQUARES[end]):
                    yield Explanation(move, "queen_evades_rook_offering_trade_under_knight_and_pawn_cover",
                                      ("The queen escapes the rook and offers a trade under knight and pawn cover.",),
                                      lines=((move, take, back),))
        if not threats & board.knights or context.captures_on_landing(move):
            continue
        targets = child.attacks_mask(end)
        for knight in chess.scan_forward(threats & board.knights & targets):
            pawns = targets & board.pieces_mask(chess.PAWN, not us) & chess.BB_KNIGHT_ATTACKS[knight]
            for pawn in chess.scan_forward(pawns):
                if child.attackers_mask(not us, pawn) == chess.BB_SQUARES[knight]:
                    yield Explanation(move, "queen_escapes_attacking_knight_and_pawn_it_alone_guards",
                                      ("The queen evades the knight and attacks both it and a pawn"
                                       " that depends on the knight for protection.",),
                                      bindings=(("knight", knight), ("pawn", pawn)), lines=((move,),))


@rule(moves=moves_by(chess.QUEEN, target=chess.ROOK))
def free_rook_or_minor_piece(context, moves):
    board = context.board
    if not (board.bishops or board.knights):
        return
    for move in moves:
        if context.captures_on_landing(move):
            continue
        alternatives = tuple((other,) for other in board.generate_legal_captures(to_mask=board.knights | board.bishops)
                             if not context.captures_on_landing(other))
        if alternatives:
            yield Explanation(move, "queen_can_take_free_rook_instead_of_minor_piece",
                              ("Two pieces are available without recapture. The queen takes the rook.",),
                              lines=((move,), *alternatives))
