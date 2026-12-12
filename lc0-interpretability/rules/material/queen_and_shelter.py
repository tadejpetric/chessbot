"""Coordinated threats and counterattacks when both queens reach the king."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import moves_by, passed_pawns
from ..registry import rule


@rule(moves=moves_by(chess.KNIGHT, capture=False))
def attack_queen_defending_shelter(context, moves):
    board = context.board
    us = board.turn
    shelter = chess.BB_KING_ATTACKS[board.king(not us)] & board.occupied_co[not us]
    if not (shelter & board.queens and shelter & board.pawns):
        return
    for move in moves:
        end = move.to_square
        targets = chess.BB_KNIGHT_ATTACKS[end] & shelter
        if not (targets & board.queens and targets & board.pawns):
            continue
        for pawn in chess.scan_forward(targets & board.pawns):
            queens = board.attackers_mask(us, pawn) & board.queens & board.attackers_mask(us, end)
            guards = board.attackers_mask(not us, pawn) & board.queens & targets
            if not (queens and guards):
                continue
            for take in context.captures_on_landing(move):
                if board.piece_type_at(take.from_square) != chess.BISHOP:
                    continue
                after = play(context.child(move), take)
                for back in after.generate_legal_captures(from_mask=queens, to_mask=chess.BB_SQUARES[end]):
                    if after.gives_check(back):
                        yield Explanation(move, "knight_attacks_queen_and_shelter_pawn_with_checking_recapture",
                                          ("The knight attacks the queen and the pawn it defends beside the king."
                                           " If the bishop takes, the attacking queen recaptures with check.",),
                                          bindings=(("pawn", pawn), ("defender", chess.lsb(guards))),
                                          lines=((move, take, back),))


@rule(moves=moves_by(chess.QUEEN, capture=False))
def queen_offers_trade_to_stop_attack(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        start, end = move.from_square, move.to_square
        if not (board.attackers_mask(not us, start) & board.knights
                and board.attackers_mask(us, end) & board.pawns):
            continue
        child = context.child(move)
        for take in context.captures_on_landing(move):
            if board.piece_type_at(take.from_square) != chess.QUEEN:
                continue
            shelter = (board.attacks_mask(start) & board.attacks_mask(take.from_square)
                       & board.pieces_mask(chess.PAWN, us) & chess.BB_KING_ATTACKS[board.king(us)])
            if not (shelter & child.attacks_mask(end) and child.attacks_mask(end) & chess.BB_SQUARES[take.from_square]):
                continue
            after = play(child, take)
            lines = tuple((move, take, back) for back in after.generate_legal_captures(
                from_mask=after.pawns, to_mask=chess.BB_SQUARES[end]))
            if lines:
                yield Explanation(move, "queen_evades_knight_counterattacking_queen_and_guarding_shelter",
                                  ("The queen escapes the knight, keeps contact with the threatened shelter pawn"
                                   " and offers a queen trade under pawn cover.",),
                                  lines=lines)


@rule(moves=moves_by(chess.QUEEN, check=True, capture=False))
def queen_check_with_forced_defense(context, moves):
    board = context.board
    us = board.turn
    king = board.king(not us)
    if not board.pieces_mask(chess.QUEEN, not us):
        return
    for move in moves:
        start, end = move.from_square, move.to_square
        child = context.child(move)
        replies = tuple(child.legal_moves)
        if not replies or context.captures_on_landing(move):
            continue
        lines = tuple((move, reply) for reply in replies)
        if (chess.BB_SQUARES[end] & chess.BB_BACKRANKS and board.attackers_mask(not us, start) & board.queens
                and all(board.piece_type_at(r.from_square) == chess.QUEEN for r in replies)):
            yield Explanation(move, "queen_escapes_queen_with_back_rank_check_forcing_queen_block",
                              ("The queen evades the enemy queen by checking on the back rank."
                               " Only queen blocks are legal.",), lines=lines)
        if (len(replies) == 1 and replies[0].from_square == king and chess.BB_SQUARES[king] & chess.BB_CORNERS
                and chess.BB_DIAG_ATTACKS[end][0] & chess.BB_SQUARES[king]):
            yield Explanation(move, "diagonal_queen_check_forces_only_king_flight_from_corner",
                              ("The diagonal queen check has one answer, a king move out of the corner.",),
                              lines=lines)


@rule(moves=moves_by(chess.QUEEN, target=chess.PAWN))
def queen_takes_pawn_pressing_knight(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        targets = context.child(move).attacks_mask(end)
        knights = targets & board.pieces_mask(chess.KNIGHT, not us)
        if not knights or context.captures_on_landing(move):
            continue
        for knight in chess.scan_forward(knights):
            guards = board.attackers_mask(not us, knight)
            own_pawn = end - 8 if us else end + 8
            if (not guards and board.piece_at(own_pawn) == chess.Piece(chess.PAWN, us)
                    and own_pawn in passed_pawns(context.child(move), us)):
                yield Explanation(move, "queen_creates_passed_pawn_attacking_unguarded_knight",
                                  ("The queen removes the pawn blocking a friendly pawn, making it a passer"
                                   " and attacking a loose knight.",),
                                  bindings=(("knight", knight),), lines=((move,),))
            elif guards & targets & board.pawns:
                yield Explanation(move, "queen_wins_pawn_attacking_knight_and_its_pawn_guard",
                                  ("The queen takes a pawn safely and attacks both a knight and its pawn defender.",),
                                  bindings=(("knight", knight), ("guard", chess.lsb(guards & targets & board.pawns))),
                                  lines=((move,),))


@rule(moves=moves_by(chess.PAWN, from_mask=chess.BB_FILE_A | chess.BB_FILE_H, capture=False))
def edge_pawn_supports_exposed_knight(context, moves):
    board = context.board
    us = board.turn
    advanced = chess.BB_RANK_5 if us else chess.BB_RANK_4
    for move in moves:
        knights = board.pieces_mask(chess.KNIGHT, us) & advanced & chess.BB_PAWN_ATTACKS[us][move.to_square]
        for knight in chess.scan_forward(knights):
            if board.attackers_mask(us, knight) or context.captures_on_landing(move):
                continue
            yield Explanation(move, "edge_pawn_defends_loose_advanced_knight",
                              ("An edge pawn advances safely to defend an unguarded knight in enemy territory.",),
                              bindings=(("knight", knight),), lines=((move,),))


@rule(moves=moves_by(chess.QUEEN, from_mask=chess.BB_BACKRANKS, capture=False))
def queen_joins_knight_against_passed_pawn(context, moves):
    board = context.board
    us = board.turn
    if not (board.pieces_mask(chess.KNIGHT, us) and board.pieces_mask(chess.QUEEN, not us)):
        return
    for pawn in passed_pawns(board, not us):
        if not board.attackers_mask(us, pawn) & board.knights:
            continue
        for move in moves:
            end = move.to_square
            if (chess.square_rank(end) != chess.square_rank(pawn) or context.captures_on_landing(move)
                    or move in context.checking_moves):
                continue
            child = context.child(move)
            if not child.attacks_mask(end) & chess.BB_SQUARES[pawn]:
                continue
            passed = play(child, chess.Move.null())
            checks = [check for check in passed.generate_legal_moves(from_mask=chess.BB_SQUARES[end])
                      if passed.gives_check(check) and not any(play(passed, check).generate_legal_captures(
                          to_mask=chess.BB_SQUARES[check.to_square]))]
            if len(checks) >= 2:
                yield Explanation(move, "queen_joins_knight_against_passer_with_multiple_checking_routes",
                                  ("The queen attacks the passed pawn from the side with the knight."
                                   " A pass would allow several checks without losing the queen immediately.",),
                                  bindings=(("pawn", pawn), ("check", checks[0].to_square),
                                            ("other_check", checks[1].to_square)), lines=((move,),))
