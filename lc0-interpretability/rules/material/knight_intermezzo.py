"""When moving the knight uncovers a queen trade, check for an intermediate check."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import moves_by
from ..registry import rule


def checks_before_taking_queen(board, knight):
    """The knight and a pawn can both take the queen. Can the pawn wait?"""
    us = board.turn
    queens = board.pieces_mask(chess.QUEEN, not us) & chess.BB_KNIGHT_ATTACKS[knight]
    for queen in chess.scan_forward(queens):
        if not board.is_legal(chess.Move(knight, queen)):
            continue
        for take in board.generate_legal_captures(from_mask=board.pawns, to_mask=chess.BB_SQUARES[queen]):
            for check in board.generate_legal_captures(from_mask=chess.BB_SQUARES[knight],
                                                        to_mask=board.knights & ~chess.BB_SQUARES[queen]):
                if not board.gives_check(check):
                    continue
                child = play(board, check)
                rooks = child.attacks_mask(check.to_square) & child.pieces_mask(chess.ROOK, not us)
                if not rooks:
                    continue
                replies = tuple(child.legal_moves)
                if replies and all(play(child, m).is_legal(take) for m in replies):
                    yield check, tuple((check, m, take) for m in replies)


@rule(moves=moves_by(chess.KNIGHT, target=chess.KNIGHT, check=True))
def knight_intermezzo(context, moves):
    for knight in {m.from_square for m in moves}:
        for check, lines in checks_before_taking_queen(context.board, knight):
            yield Explanation(check, "knight_forks_king_and_rook_before_pawn_takes_queen",
                              ("The knight checks and attacks a rook. The pawn can still take the queen after every reply.",),
                              lines=lines)


def queen_exchanges_after_clearance(context, move):
    board = context.board
    child = context.child(move)
    for take in child.generate_legal_captures(from_mask=child.queens, to_mask=child.queens):
        if chess.between(take.from_square, take.to_square) & board.occupied == chess.BB_SQUARES[move.from_square]:
            yield take, play(child, take)


@rule(moves=moves_by(chess.KNIGHT, capture=False))
def knight_opens_queen_exchange(context, moves):
    board = context.board
    us = board.turn
    if not board.pieces_mask(chess.QUEEN, us) or not board.pieces_mask(chess.QUEEN, not us):
        return
    for move in moves:
        if not chess.BB_KNIGHT_ATTACKS[move.to_square] & board.pieces_mask(chess.KNIGHT, not us):
            continue
        for take, after in queen_exchanges_after_clearance(context, move):
            for _, lines in checks_before_taking_queen(after, move.to_square):
                yield Explanation(move, "knight_uncovers_queen_trade_with_check_in_reserve",
                                  ("Moving off the queen line allows an exchange with an intermediate knight check.",),
                                  lines=tuple((move, take, *line) for line in lines))


@rule(moves=moves_by(chess.QUEEN, target=chess.QUEEN))
def queen_exchange_under_knight_attack(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        for reply in context.captures_on_landing(move):
            if (board.piece_type_at(reply.from_square) == chess.KNIGHT
                    and chess.BB_KNIGHT_ATTACKS[reply.from_square] & board.pieces_mask(chess.KNIGHT, us)):
                yield Explanation(move, "queen_trade_draws_knight_off_attack_on_knight",
                                  ("Trading queens offers a recapture that draws the opposing knight away from our knight.",),
                                  lines=((move, reply),))


@rule(moves=moves_by(chess.QUEEN, capture=False))
def queen_behind_chased_knight(context, moves):
    board = context.board
    us = board.turn
    for knight in board.pieces(chess.KNIGHT, us):
        if not board.attackers_mask(not us, knight) & board.pawns:
            continue
        for move in moves:
            end = move.to_square
            if not board.attackers_mask(us, end) & board.pawns or context.captures_on_landing(move):
                continue
            for queen in board.pieces(chess.QUEEN, not us):
                if chess.between(end, queen) & board.occupied != chess.BB_SQUARES[knight]:
                    continue
                child = context.child(move)
                pinned = (child.attackers_mask(not us, knight) & child.pawns
                          & chess.between(end, child.king(not us)))
                if pinned and child.is_pinned(not us, chess.lsb(pinned)):
                    yield Explanation(move, "pawn_guarded_queen_pins_pawn_attacking_knight",
                                      ("The pawn-supported queen pins the knight's attacker and faces the other queen behind the knight.",),
                                      bindings=(("pawn", chess.lsb(pinned)), ("knight", knight), ("queen", queen)))


@rule(moves=moves_by(chess.KING, capture=False, to_mask=chess.BB_CORNERS))
def step_off_queen_file(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        king = move.from_square
        for queen in board.pieces(chess.QUEEN, not us):
            if chess.square_file(queen) != chess.square_file(king):
                continue
            blockers = chess.between(queen, king) & board.occupied
            if chess.popcount(blockers) != 1 or not blockers & board.pieces_mask(chess.PAWN, us):
                continue
            attacked = board.attacks_mask(chess.lsb(blockers)) & board.pieces_mask(chess.KNIGHT, not us)
            if (attacked and board.attacks_mask(queen) & attacked and not context.child(move).is_check()
                    and play(context.child(move), chess.Move.null()).is_legal(
                        chess.Move(chess.lsb(blockers), chess.lsb(attacked)))):
                yield Explanation(move, "king_unpins_pawn_attacking_queen_guarded_knight",
                                  ("The king steps into the corner so the pawn can take the queen-backed knight.",),
                                  bindings=(("pawn", chess.lsb(blockers)), ("knight", chess.lsb(attacked))))


@rule(moves=moves_by(chess.PAWN, capture=False, from_mask=chess.BB_FILE_G))
def shelter_pawn_covers_knight_entry(context, moves):
    board = context.board
    us = board.turn
    home = chess.BB_RANK_2 if us else chess.BB_RANK_7
    for move in moves:
        end = move.to_square
        if not board.attackers_mask(us, end) & board.pawns & chess.BB_FILE_H & home:
            continue
        for post in chess.scan_forward(chess.BB_PAWN_ATTACKS[us][end] & chess.BB_FILE_F):
            if (not board.attackers_mask(not us, post) & board.pawns
                    or board.attackers_mask(us, post) & board.pawns):
                continue
            for knight in board.pieces(chess.KNIGHT, not us):
                if ((knight == post or (chess.square_file(knight) == 7 and
                                        chess.BB_KNIGHT_ATTACKS[knight] & chess.BB_SQUARES[post]))
                        and chess.BB_KNIGHT_ATTACKS[post] & chess.BB_SQUARES[move.from_square]):
                    yield Explanation(move, "g_pawn_controls_supported_knight_attack_on_shelter",
                                          ("The h-pawn backs the g-pawn advance against a pawn-supported knight post attacking it.",),
                                          bindings=(("post", post), ("knight", knight)))
