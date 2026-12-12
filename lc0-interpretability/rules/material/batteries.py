"""Bishop interpositions, mating threats and counterchecks."""

import chess

from ..core import Explanation
from ..geometry import mating_checks, play
from ..queries import moves_by
from ..registry import rule


@rule(moves=moves_by(chess.BISHOP, capture=False, to_mask=chess.BB_BACKRANKS))
def bishop_enters_back_rank(context, moves):
    board = context.board
    us = board.turn
    enemy_home = chess.BB_RANK_8 if us else chess.BB_RANK_1
    for move in moves:
        end = move.to_square
        if not chess.BB_SQUARES[end] & enemy_home:
            continue
        child = context.child(move)
        if child.is_check():
            queens = child.attackers_mask(us, end) & board.queens
            for queen in chess.scan_forward(queens):
                backing = board.attackers_mask(us, queen) & board.rooks & chess.BB_FILES[chess.square_file(end)]
                if backing:
                    yield Explanation(move, "bishop_checks_at_tip_of_queen_rook_battery",
                                      ("The bishop checks on the back rank supported by the queen and rook battery.",),
                                      bindings=(("queen", queen), ("rook", chess.lsb(backing))), lines=((move,),))
            continue
        for reply in context.captures_on_landing(move):
            if child.piece_type_at(reply.from_square) != chess.ROOK:
                continue
            after = play(child, reply)
            for take in after.generate_legal_captures(from_mask=after.queens, to_mask=chess.BB_SQUARES[end]):
                if play(after, take).is_checkmate():
                    yield Explanation(move, "bishop_lures_rook_into_queen_mate",
                                      ("If the rook captures the bishop, the queen recaptures with mate.",),
                                      lines=((move, reply, take),))
        passed = play(child, chess.Move.null())
        for mate in mating_checks(passed, board.queens):
            if child.attacks_mask(end) & chess.BB_SQUARES[mate.to_square]:
                yield Explanation(move, "bishop_enters_back_rank_threatening_queen_mate",
                                  ("After a pass the queen mates with support from the bishop on the back rank.",),
                                  bindings=(("bishop", end), ("mate", mate.to_square)), lines=((move,),))


@rule(moves=moves_by(chess.QUEEN, capture=False, check=True))
def supported_queen_contact_check(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        if chess.square_distance(end, board.king(not us)) != 1 or context.captures_on_landing(move):
            continue
        defenders = context.child(move).attackers_mask(us, end)
        if defenders & board.rooks and defenders & board.bishops:
            yield Explanation(move, "queen_contact_check_with_bishop_and_rook",
                              ("The queen checks beside the king under both rook and bishop protection.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.QUEEN, target=chess.ROOK, check=True))
def countercheck_against_mate(context, moves):
    board = context.board
    if board.is_check():
        return
    passed = play(board, chess.Move.null())
    mate = next(mating_checks(passed, passed.queens), None)
    if mate:
        for move in moves:
            yield Explanation(move, "queen_takes_rook_with_check_under_mate_threat",
                              ("Facing a queen mate after a pass, the queen takes a rook with check.",),
                              bindings=(("mate", mate.to_square),), lines=((move,),))


@rule(moves=moves_by(chess.ROOK, target=chess.QUEEN))
def rook_removes_checking_queen(context, moves):
    for move in moves:
        if move.to_square in context.board.checkers() and not context.captures_on_landing(move):
            yield Explanation(move, "rook_removes_checking_queen",
                              ("A rook removes the checking queen without an immediate recapture.",),
                              lines=((move,),))


def enemy_batteries(context):
    board = context.board
    us = board.turn
    batteries = []
    for queen in board.pieces(chess.QUEEN, not us):
        file = chess.BB_FILES[chess.square_file(queen)]
        if board.attackers_mask(not us, queen) & board.rooks & file:
            batteries.append(queen)
    return tuple(batteries)


@rule(moves=moves_by(chess.KING, capture=False, to_mask=chess.BB_BACKRANKS))
def king_retreats_from_battery(context, moves):
    board = context.board
    for queen in context.query(enemy_batteries):
        for move in moves:
            start, end = move.from_square, move.to_square
            if (abs(start - end) == 8 and abs(chess.square_file(start) - chess.square_file(queen)) == 1
                    and board.attacks_mask(queen) & chess.BB_KING_ATTACKS[start]):
                yield Explanation(move, "king_retreats_beside_enemy_battery",
                                  ("A queen backed by a rook controls the adjacent file. The king retreats straight back.",),
                                  bindings=(("queen", queen),), lines=((move,),))


@rule(moves=moves_by(chess.BISHOP, capture=False, from_mask=chess.BB_BACKRANKS))
def bishop_interrupts_battery(context, moves):
    board = context.board
    us = board.turn
    for queen in context.query(enemy_batteries):
        for move in moves:
            end = move.to_square
            file = chess.BB_FILES[chess.square_file(queen)]
            contact = board.attacks_mask(queen) & file & chess.BB_KING_ATTACKS[board.king(us)]
            if not any(board.attackers_mask(not us, square) & board.bishops
                       and not board.attackers_mask(us, square) & board.rooks
                       and chess.between(queen, square) & chess.BB_SQUARES[end]
                       for square in chess.scan_forward(contact)):
                continue
            if (board.attacks_mask(queen) & file & chess.BB_SQUARES[end]
                    and board.attackers_mask(us, end) & board.pawns
                    and board.attackers_mask(not us, end) & board.pawns):
                yield Explanation(move, "bishop_blocks_queen_file_under_pawn_cover",
                                  ("The bishop blocks the battery before a bishop-supported queen entry beside the king.",),
                                  bindings=(("queen", queen),), lines=((move,),))
