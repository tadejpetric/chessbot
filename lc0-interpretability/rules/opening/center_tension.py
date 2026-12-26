"""Development while opposing pawns contest a central square."""

import chess

from ..core import Context, Explanation
from ..geometry import exchange_on, play
from ..queries import CENTER, double_pawn_advances, moves_by
from ..registry import rule


@rule(moves=moves_by(chess.PAWN, target=chess.PAWN, to_mask=CENTER))
def split_center_pair(context, moves):
    board = context.board
    us = board.turn
    own = board.pieces_mask(chess.PAWN, us)
    if not (own & chess.BB_FILE_D and own & chess.BB_FILE_E):
        return
    for move in moves:
        if chess.BB_SQUARES[move.from_square] & (chess.BB_FILE_D | chess.BB_FILE_E):
            continue
        end = move.to_square
        pair = CENTER & board.pieces_mask(chess.PAWN, not us) & chess.BB_RANKS[chess.square_rank(end)]
        if pair.bit_count() != 2 or board.attackers_mask(not us, end) & board.pawns:
            continue
        yield Explanation(move, "flank_pawn_splits_unbacked_center_pair",
                          ("A flank pawn breaks up the opposing center pair while both friendly center pawns remain.",
                           "No opposing pawn can restore the pair by recapturing."),
                          lines=((move,),))


@rule(moves=moves_by(chess.KNIGHT, target=chess.PAWN, to_mask=CENTER))
def knight_takes_instead_of_exposing_queen(context, moves):
    board = context.board
    us = board.turn
    home = chess.BB_RANK_8 if us else chess.BB_RANK_1
    undeveloped = board.pieces_mask(chess.KNIGHT, not us) & home
    if not undeveloped:
        return
    for take in moves:
        end = take.to_square
        child = context.child(take)
        if exchange_on(child, end)[0]:
            continue
        # A queen capture can also defend a neighboring pawn. Check the
        # knight alternative does not concede that pawn immediately.
        center = child.pieces_mask(chess.PAWN, us) & CENTER
        if any(exchange_on(child, p)[0] for p in chess.scan_forward(center)):
            continue
        for queen_take in board.generate_legal_captures(from_mask=board.queens, to_mask=chess.BB_SQUARES[end]):
            alternative = context.child(queen_take)
            for develop in alternative.generate_legal_moves(from_mask=undeveloped,
                                                             to_mask=chess.BB_KNIGHT_ATTACKS[end]):
                post = develop.to_square
                if alternative.is_capture(develop) or not child.is_legal(develop):
                    continue
                chase = play(alternative, develop)
                if exchange_on(chase, post)[0] or chase.is_pinned(not us, post):
                    continue
                trade = chess.Move(end, post)
                if play(child, develop).is_legal(trade):
                    yield Explanation(take, "knight_takes_instead_of_exposing_queen_to_development",
                                      ("A developing knight could attack the queen after the queen capture.",
                                       "The knight capture can answer the same development by taking the knight."),
                                      bindings=(("developing_knight", develop.from_square),),
                                      lines=((take, develop, trade), (queen_take, develop)))


@rule(when=double_pawn_advances)
def supported_break_with_knight_recovery(context):
    board = context.board
    for square, move in context.query(double_pawn_advances).items():
        target = chess.BB_SQUARES[square]
        if not target & CENTER or not board.attackers_mask(board.turn, square) & board.knights:
            continue
        child = context.child(move)
        for take in child.generate_legal_captures(from_mask=child.pawns & ~CENTER, to_mask=target):
            for recovery in knight_takes_instead_of_exposing_queen(Context(play(child, take))):
                if recovery.move.to_square == square:
                    yield Explanation(move, "center_break_with_knight_recovery_avoids_queen_chase",
                                      ("The central push offers an exchange against a flank pawn.",
                                       "The knight can recapture, avoiding development with tempo on the queen."),
                                      lines=tuple((move, take, *line) for line in recovery.lines))


@rule(moves=moves_by(chess.PAWN, target=chess.PAWN, to_mask=CENTER))
def flank_pawn_trades_opposed_center(context, moves):
    board = context.board
    us = board.turn
    home = chess.BB_RANK_1 if us else chess.BB_RANK_8
    for move in moves:
        if not chess.BB_SQUARES[move.from_square] & chess.BB_FILE_C:
            continue
        opposed = move.to_square - (8 if us else -8)
        if (board.pieces_mask(chess.PAWN, us) & chess.BB_SQUARES[opposed]
                and chess.popcount(board.pieces_mask(chess.KNIGHT, us) & home) == 2
                and board.attackers_mask(not us, move.to_square) & board.pawns & chess.BB_FILE_C):
            yield Explanation(move, "flank_pawn_exchanges_before_knight_development",
                              ("Before either knight develops, the c-pawn can exchange a blocker defended by the opposing c-pawn.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.PAWN, capture=False, to_mask=chess.BB_FILE_E))
def pawn_opens_bishop_recapture(context, moves):
    board = context.board
    us = board.turn
    home = chess.BB_RANK_1 if us else chess.BB_RANK_8
    for move in moves:
        if abs(move.to_square - move.from_square) != 8:
            continue
        defenders = board.attackers_mask(us, move.from_square) & board.bishops & home
        if not defenders:
            continue
        child = context.child(move)
        for reply in child.generate_legal_captures(from_mask=child.pawns & CENTER,
                                                  to_mask=child.pawns & chess.BB_FILE_C):
            if not board.attackers_mask(not us, reply.from_square) & board.pawns & chess.BB_FILE_C:
                continue
            after = play(child, reply)
            for back in after.generate_legal_captures(from_mask=defenders, to_mask=chess.BB_SQUARES[reply.to_square]):
                yield Explanation(move, "short_push_opens_bishop_recapture_on_flank",
                                  ("A short e-pawn advance lets the home bishop recover the c-pawn if taken.",),
                                  lines=((move, reply, back),))


@rule(moves=moves_by(chess.BISHOP, from_mask=chess.BB_BACKRANKS, capture=False))
def bishop_develops_behind_contested_center(context, moves):
    board = context.board
    us = board.turn
    own = board.pieces_mask(chess.PAWN, us) & CENTER
    third = chess.BB_RANK_3 if us else chess.BB_RANK_6
    enemy_home = chess.BB_RANK_8 if us else chess.BB_RANK_1
    for move in moves:
        end = move.to_square
        if not chess.BB_SQUARES[end] & third or context.captures_on_landing(move):
            continue
        pawn = end + (8 if us else -8)
        if (chess.BB_SQUARES[pawn] & own and board.attackers_mask(not us, pawn) & board.pawns
                and board.attackers_mask(us, pawn) & board.pawns
                and board.pieces_mask(chess.QUEEN, not us) & enemy_home):
            yield Explanation(move, "bishop_develops_behind_contested_center",
                              ("The bishop develops directly behind a defended center pawn under pawn attack.",),
                              bindings=(("pawn", pawn),))


@rule(moves=moves_by(chess.QUEEN, from_mask=chess.BB_BACKRANKS, capture=False))
def queen_supports_center_from_vacated_file(context, moves):
    board = context.board
    us = board.turn
    second = chess.BB_RANK_2 if us else chess.BB_RANK_7
    enemy_second = chess.BB_RANK_7 if us else chess.BB_RANK_2
    for move in moves:
        end = move.to_square
        if not chess.BB_SQUARES[end] & second & chess.BB_FILE_C:
            continue
        contested = board.pieces_mask(chess.PAWN, us) & chess.BB_FILE_C
        if not any(board.attackers_mask(not us, pawn) & board.pawns for pawn in chess.scan_forward(contested)):
            continue
        support = context.child(move).attacks_mask(end) & CENTER
        if support and board.pieces_mask(chess.KNIGHT, not us) & enemy_second & chess.BB_FILE_D:
            yield Explanation(move, "queen_backs_c_pawn_under_center_pressure",
                              ("The queen backs the attacked c-pawn and covers the center opposite a knight on the d-file.",),
                              bindings=(("center", chess.lsb(support)),))


@rule(moves=moves_by(chess.BISHOP, target=chess.PAWN))
def bishop_recovers_flank_pawn(context, moves):
    board = context.board
    us = board.turn
    fourth = chess.BB_RANK_4 if us else chess.BB_RANK_5
    for move in moves:
        if (chess.BB_SQUARES[move.to_square] & fourth & chess.BB_FILE_C
                and not context.captures_on_landing(move)
                and len(board.pieces(chess.PAWN, us)) < len(board.pieces(chess.PAWN, not us))):
            yield Explanation(move, "bishop_recovers_advanced_c_file_pawn",
                              ("A bishop restores material by taking an exposed pawn on the c-file.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.KNIGHT, from_mask=chess.BB_BACKRANKS, capture=False))
def develop_before_recovering_pawn(context, moves):
    board = context.board
    undeveloped = board.pieces_mask(chess.KNIGHT, not board.turn) & chess.BB_BACKRANKS
    if not undeveloped:
        return
    for direct in context.query(moves_by(chess.QUEEN, target=chess.PAWN, to_mask=CENTER)):
        target = direct.to_square
        alternative = context.child(direct)
        for chase in alternative.generate_legal_moves(from_mask=undeveloped, to_mask=chess.BB_KNIGHT_ATTACKS[target]):
            post = chase.to_square
            if alternative.is_capture(chase):
                continue
            attacked = play(alternative, chase)
            if attacked.is_pinned(not board.turn, post) or exchange_on(attacked, post)[0]:
                continue
            for move in moves:
                if not chess.BB_KNIGHT_ATTACKS[move.to_square] & chess.BB_SQUARES[target]:
                    continue
                child = context.child(move)
                if not child.is_legal(chase) or exchange_on(child, move.to_square)[0]:
                    continue
                after = play(child, chase)
                back = chess.Move(move.to_square, target)
                if after.is_legal(back) and not exchange_on(play(after, back), target)[0]:
                    yield Explanation(move, "develop_knight_before_center_recovery_to_avoid_queen_chase",
                                      ("Taking with the queen allows knight development with tempo."
                                       " Developing first lets our knight recover the pawn against the same reply.",),
                                      lines=((move, chase, back), (direct, chase)))
