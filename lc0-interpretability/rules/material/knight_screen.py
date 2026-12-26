"""When moving one of two knights exposes the queen and a second target."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import CENTER, EDGE_FILES, moves_by
from ..registry import rule


def screened_queens(board, us):
    """Our knight is the only blocker between two opposing queens."""
    knights = board.pieces_mask(chess.KNIGHT, us)
    for ours in board.pieces(chess.QUEEN, us):
        for theirs in board.pieces(chess.QUEEN, not us):
            between = chess.between(ours, theirs) & board.occupied
            if between.bit_count() == 1 and between & knights:
                yield ours, theirs, chess.lsb(between)


def edge_targets(board, us, queen, knight):
    """The same knight guards a rook pawn from the opposing queen."""
    pawns = board.pieces_mask(chess.PAWN, us) & EDGE_FILES
    return board.attacks_mask(queen) & chess.BB_KNIGHT_ATTACKS[knight] & pawns


@rule(moves=moves_by(chess.QUEEN, capture=False))
def aim_at_screen_and_pawn(context, moves):
    board = context.board
    us = board.turn
    if not (board.pieces_mask(chess.KNIGHT, not us) and board.pieces_mask(chess.QUEEN, not us)):
        return
    for move in moves:
        end = move.to_square
        child = context.child(move)
        for theirs, ours, knight in screened_queens(child, not us):
            if ours != end or not edge_targets(child, not us, end, knight):
                continue
            support = child.attackers_mask(us, knight) & child.bishops
            if support and not board.attackers_mask(us, knight) & board.bishops and not exchange_on(child, end)[0]:
                yield Explanation(move, "queen_uncovers_bishop_on_knight_screening_queen_and_guarding_pawn",
                                  ("The queen opens its bishop's line to a knight. From the new square"
                                   " it targets both that knight and the edge pawn the knight guards.",),
                                  bindings=(("knight", knight), ("queen", theirs), ("bishop", chess.lsb(support))))


@rule(moves=moves_by(chess.PAWN, capture=False))
def replace_knight_guard(context, moves):
    board = context.board
    us = board.turn
    for ours, theirs, knight in screened_queens(board, us):
        pawns = edge_targets(board, us, theirs, knight) & ~board.attacks_mask(ours)
        for move in moves:
            defended = chess.BB_PAWN_ATTACKS[us][move.to_square] & board.pieces_mask(chess.PAWN, us)
            if not any(board.attackers_mask(not us, p) & board.bishops for p in chess.scan_forward(defended)):
                continue
            child = context.child(move)
            for pawn in chess.scan_forward(pawns & child.attacks_mask(ours)):
                take, back = chess.Move(theirs, pawn), chess.Move(ours, pawn)
                if child.is_legal(take) and play(child, take).is_legal(back):
                    yield Explanation(move, "pawn_defends_bishop_target_and_opens_queen_cover_of_edge_pawn",
                                      ("The pawn supports another pawn against a bishop and clears a line"
                                       " for the queen to guard the edge pawn when the knight leaves.",),
                                      lines=((move, take, back),), bindings=(("knight", knight),))


def rook_backed_trade(board, queen, target):
    """Exchange queens on the opposing queen's square, with a rook recapture."""
    take = chess.Move(queen, target)
    if not board.is_legal(take):
        return
    after = play(board, take)
    for reply in after.generate_legal_captures(from_mask=after.rooks, to_mask=chess.BB_SQUARES[target]):
        if not exchange_on(play(after, reply), target)[0]:
            yield take, reply


def knight_trade_reveals_queens(board, take, ours, theirs, knight):
    after = play(board, take)
    back = chess.Move(knight, take.to_square)
    if knight != take.to_square and after.is_legal(back):
        for trade in rook_backed_trade(play(after, back), theirs, ours):
            yield take, back, *trade


@rule(moves=moves_by(chess.KNIGHT, to_mask=CENTER, capture=False))
def keep_queen_screen_for_recapture(context, moves):
    board = context.board
    us = board.turn
    if board.pieces_mask(chess.KNIGHT, us).bit_count() < 2:
        return
    for ours, theirs, knight in screened_queens(board, us):
        for move in moves:
            alt = chess.Move(knight, move.to_square)
            if alt == move or alt not in moves or not board.attackers_mask(us, move.to_square) & board.pawns:
                continue
            child = context.child(move)
            for take in child.generate_legal_captures(from_mask=child.bishops, to_mask=chess.BB_SQUARES[move.to_square]):
                for line in knight_trade_reveals_queens(child, take, ours, theirs, knight):
                    yield Explanation(move, "other_knight_enters_center_leaving_queen_screen_to_recapture",
                                      ("Both knights can enter the center. Leaving the screen in place"
                                       " delays a queen trade until that knight can recapture a bishop.",),
                                      lines=((move, *line),), bindings=(("screen", knight),))


@rule(moves=moves_by(chess.BISHOP, target=chess.KNIGHT, to_mask=CENTER))
def bishop_invites_queen_exchange(context, moves):
    board = context.board
    for theirs, ours, knight in screened_queens(board, not board.turn):
        for move in moves:
            for line in knight_trade_reveals_queens(board, move, theirs, ours, knight):
                yield Explanation(move, "bishop_takes_central_knight_drawing_screen_off_queen_diagonal",
                                  ("A knight recapture clears the line between the queens."
                                   " A rook can complete the resulting queen trade.",), lines=(line,))


@rule(moves=moves_by(chess.KNIGHT, target=chess.BISHOP))
def take_and_allow_queen_exchange(context, moves):
    board = context.board
    us = board.turn
    for ours, theirs, knight in screened_queens(board, us):
        for move in moves:
            if move.from_square != knight or not board.attackers_mask(us, move.to_square) & board.pawns:
                continue
            for trade in rook_backed_trade(context.child(move), theirs, ours):
                yield Explanation(move, "knight_takes_bishop_uncovering_rook_backed_queen_trade",
                                  ("The screening knight can take the bishop under pawn cover."
                                   " A rook stands ready to recapture if the queens trade.",),
                                  lines=((move, *trade),))


def knight_fork_after_chase(context):
    """A pawn chases a knight but also gives it a square to fork king and rook."""
    board = context.board
    us = board.turn
    for push in context.query(moves_by(chess.PAWN, capture=False)):
        knights = chess.BB_PAWN_ATTACKS[us][push.to_square] & board.pieces_mask(chess.KNIGHT, not us)
        forks = chess.BB_KNIGHT_ATTACKS[push.from_square]
        if not (knights & forks and forks & board.pieces_mask(chess.KING, us)
                and forks & board.pieces_mask(chess.ROOK, us)):
            continue
        child = context.child(push)
        origin = chess.BB_SQUARES[push.from_square]
        for check in child.generate_legal_moves(from_mask=knights, to_mask=origin):
            checked = play(child, check)
            for take in checked.generate_legal_captures(from_mask=checked.knights, to_mask=origin):
                yield (push, check, take), play(checked, take)


@rule(moves=moves_by(chess.QUEEN, target=chess.QUEEN))
def trade_before_knight_chase(context, moves):
    board = context.board
    for chase, after in knight_fork_after_chase(context):
        for move in moves:
            lose = chess.Move(move.to_square, move.from_square)
            if not after.is_legal(lose) or exchange_on(play(after, lose), lose.to_square)[0]:
                continue
            for trade in rook_backed_trade(board, move.from_square, move.to_square):
                position = play(context.child(move), trade[1])
                for step in chase:
                    if not position.is_legal(step):
                        break
                    position = play(position, step)
                else:
                    if not exchange_on(position, chase[-1].to_square)[0]:
                        yield Explanation(move, "trade_queens_before_pawn_chase_allows_knight_fork",
                                          ("Chasing the knight frees a checking fork of king and rook."
                                           " Capturing the knight would then lose the queen. Exchanging queens"
                                           " first leaves the same fork answerable by a safe capture.",),
                                          lines=((*trade, *chase), (*chase, lose)))


@rule(moves=moves_by(chess.ROOK, to_mask=chess.BB_BACKRANKS, capture=False))
def guard_queen_and_screen(context, moves):
    board = context.board
    us = board.turn
    for ours, _, knight in screened_queens(board, us):
        if not board.attackers_mask(not us, knight) & board.bishops:
            continue
        guards = board.attackers_mask(us, knight) & board.rooks
        if not guards or board.attackers_mask(us, ours) & board.rooks:
            continue
        for move in moves:
            end = move.to_square
            child = context.child(move)
            if not child.attacks_mask(end) & chess.BB_SQUARES[ours] or context.captures_on_landing(move):
                continue
            target = chess.BB_SQUARES[knight]
            for take in child.generate_legal_captures(from_mask=child.bishops, to_mask=target):
                after = play(child, take)
                for back in after.generate_legal_captures(from_mask=guards, to_mask=target):
                    if not exchange_on(play(after, back), knight)[0]:
                        yield Explanation(move, "rook_backs_queen_leaving_other_rook_to_cover_screening_knight",
                                          ("One rook backs the queen if the knight moves."
                                           " The other can still recapture if a bishop takes that knight.",),
                                          lines=((move, take, back),), bindings=(("queen", ours),))


def intermediate_knight_checks(board, knight, guard, victim):
    """Can the new guard take a checking knight before the queens finish trading?"""
    other_rooks = board.pieces_mask(chess.ROOK, not board.turn) & ~chess.BB_SQUARES[guard]
    for check in board.generate_legal_captures(from_mask=chess.BB_SQUARES[knight], to_mask=victim):
        if not chess.BB_KNIGHT_ATTACKS[check.to_square] & other_rooks or not board.gives_check(check):
            continue
        checked = play(board, check)
        take = chess.Move(guard, check.to_square)
        if checked.is_legal(take) and not exchange_on(play(checked, take), take.to_square)[0]:
            yield check, take


@rule(moves=moves_by(chess.ROOK, to_mask=chess.BB_BACKRANKS, capture=False))
def guard_pawn_before_intermediate_check(context, moves):
    board = context.board
    us = board.turn
    targets = chess.BB_KNIGHT_ATTACKS[board.king(us)] & board.pieces_mask(chess.PAWN, us)
    if not targets:
        return
    for theirs, ours, knight in screened_queens(board, not us):
        for move in moves:
            child = context.child(move)
            guard = move.to_square
            cover = child.attacks_mask(guard) & targets & ~board.attacks_mask(move.from_square)
            if not cover or context.captures_on_landing(move):
                continue
            for jump in child.generate_legal_moves(from_mask=chess.BB_SQUARES[knight], to_mask=CENTER & ~child.occupied):
                if not chess.BB_KNIGHT_ATTACKS[jump.to_square] & cover:
                    continue
                clear = play(child, jump)
                for trade, back in rook_backed_trade(clear, ours, theirs):
                    taken = play(clear, trade)
                    for check, take in intermediate_knight_checks(taken, jump.to_square, guard, cover):
                        if play(play(taken, check), take).is_legal(back):
                            yield Explanation(move, "rook_covers_pawn_against_knight_check_during_queen_trade",
                                              ("If the screening knight moves, the queens can trade."
                                               " The rook guards the pawn where the knight could fork king and rook"
                                               " before the opposing rook recaptures.",),
                                              lines=((move, jump, trade, check, take, back),))
