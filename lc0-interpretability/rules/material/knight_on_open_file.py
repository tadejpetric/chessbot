"""Attacking a knight along a file and using the opened line after an exchange."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import CENTER, moves_by
from ..registry import rule


@rule(moves=moves_by(chess.BISHOP, capture=False))
def double_on_knight(context, moves):
    board = context.board
    us = board.turn
    for knight in board.pieces(chess.KNIGHT, not us):
        file = chess.BB_FILES[chess.square_file(knight)]
        if (file & board.pawns or not board.attackers_mask(us, knight) & board.queens & file
                or not board.attackers_mask(not us, knight) & board.queens):
            continue
        for move in moves:
            child = context.child(move)
            if (not child.attacks_mask(move.to_square) & chess.BB_SQUARES[knight]
                    or context.captures_on_landing(move)):
                continue
            # Verify the exchange even if the remaining bishop develops
            # to cover the knight.
            for cover in child.generate_legal_moves(from_mask=child.bishops & chess.BB_BACKRANKS):
                if child.is_capture(cover):
                    continue
                defended = play(child, cover)
                if not defended.attacks_mask(cover.to_square) & chess.BB_SQUARES[knight]:
                    continue
                take = chess.Move(move.to_square, knight)
                if not defended.is_legal(take):
                    continue
                taken = play(defended, take)
                for back in taken.generate_legal_captures(from_mask=taken.queens, to_mask=chess.BB_SQUARES[knight]):
                    yield Explanation(move, "bishop_joins_queen_against_knight_on_open_file",
                                      ("The bishop joins the queen against a knight on an open file."
                                       " After a bishop defense, the exchange can bring the queens face to face.",),
                                      lines=((move, cover, take, back),))


def counterattack_on_queen(forked, queen):
    """The fork need not win a rook if the moving queen can attack our queen."""
    for escape in forked.generate_legal_moves(from_mask=chess.BB_SQUARES[queen]):
        after = play(forked, escape)
        if (after.attacks_mask(escape.to_square) & after.pieces_mask(chess.QUEEN, after.turn)
                and not exchange_on(after, escape.to_square)[0]):
            return (escape,)
    return ()


@rule(moves=moves_by(chess.KNIGHT, to_mask=CENTER, capture=False))
def knight_with_fork_recapture(context, moves):
    board = context.board
    us = board.turn
    opponents = board.occupied_co[not us]
    for move in moves:
        end = move.to_square
        targets = chess.BB_PAWN_ATTACKS[us][end] & opponents
        if not (targets & board.queens and targets & board.rooks):
            continue
        child = context.child(move)
        for take in child.generate_legal_captures(from_mask=child.knights, to_mask=chess.BB_SQUARES[end]):
            taken = play(child, take)
            for back in taken.generate_legal_captures(from_mask=taken.pawns, to_mask=chess.BB_SQUARES[end]):
                forked = play(taken, back)
                if exchange_on(forked, end)[0]:
                    continue
                escape = counterattack_on_queen(forked, chess.lsb(targets & board.queens))
                line = (move, take, back, *escape)
                yield Explanation(move, "central_knight_exchange_forks_queen_and_rook_with_pawn",
                                  ("A knight exchange on this square lets the recapturing pawn fork queen and rook.",),
                                  lines=(line,))

                # An opened bishop diagonal can make the timing important.
                # The knight attacks a square on which the bishop could
                # otherwise challenge it, as well as threatening the fork.
                for bishop in chess.scan_forward(opponents & board.bishops):
                    posts = (board.attacks_mask(bishop) & ~board.occupied
                             & chess.BB_KNIGHT_ATTACKS[end]
                             & chess.BB_DIAG_ATTACKS[move.from_square][0])
                    for post in chess.scan_forward(posts):
                        develop = chess.Move(bishop, post)
                        counter = chess.Move(end, post)
                        if (not child.is_legal(develop)
                                or chess.between(post, move.from_square) & board.occupied):
                            continue
                        developed = play(child, develop)
                        if developed.is_legal(counter) and not exchange_on(play(developed, counter), post)[0]:
                            yield Explanation(move, "knight_with_fork_recapture_covers_bishop_challenge",
                                              ("The knight also covers a bishop development square"
                                               " that would attack its old square.",),
                                              lines=(line, (move, develop, counter)))


@rule(moves=moves_by(chess.QUEEN, capture=False))
def queen_offer_to_release_knight(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        child = context.child(move)
        for take in context.captures_on_landing(move):
            if board.piece_type_at(take.from_square) != chess.QUEEN:
                continue
            file = chess.BB_FILES[chess.square_file(take.from_square)]
            pressured = board.attacks_mask(take.from_square) & board.pieces_mask(chess.KNIGHT, us) & file
            if not pressured or exchange_on(child, move.to_square)[0]:
                continue
            taken = play(child, take)
            for back in taken.generate_legal_captures(from_mask=pressured, to_mask=chess.BB_SQUARES[move.to_square]):
                if board.attackers_mask(not us, back.from_square) & board.knights:
                    yield Explanation(move, "queen_trade_relieves_double_attack_on_recapturing_knight",
                                      ("The opposing queen and knight attack a knight on the queen's file."
                                       " Offering the queen trade lets that knight recapture away from the attack.",),
                                      lines=((move, take, back),))


@rule(moves=moves_by(chess.BISHOP, capture=False))
def open_rook_support(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        child = context.child(move)
        if context.captures_on_landing(move):
            continue
        attacks = child.attacks_mask(move.to_square) & board.pieces_mask(chess.PAWN, not us) & CENTER
        if not attacks:
            continue
        file = chess.BB_FILES[chess.square_file(move.from_square)]
        for knight in chess.scan_forward(board.pieces_mask(chess.KNIGHT, us) & file & CENTER):
            if not (board.attackers_mask(us, knight) & board.pawns):
                continue
            new_rooks = child.attackers_mask(us, knight) & board.rooks & ~board.attackers_mask(us, knight)
            if not new_rooks:
                continue
            for take in child.generate_legal_captures(from_mask=child.knights, to_mask=chess.BB_SQUARES[knight]):
                after = play(child, take)
                backs = tuple(after.generate_legal_captures(from_mask=new_rooks | after.pawns,
                                                            to_mask=chess.BB_SQUARES[knight]))
                if len({after.piece_type_at(back.from_square) for back in backs}) == 2:
                    yield Explanation(move, "bishop_attacks_center_pawn_uncovering_second_recapture_on_knight",
                                      ("The bishop attacks a central pawn while opening the rook's line to our knight."
                                       " If a knight takes, either the rook or a pawn can recapture.",),
                                      lines=tuple((move, take, back) for back in backs))


@rule(moves=moves_by(chess.ROOK, capture=False))
def rook_xray_behind_knight(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        file = chess.BB_FILES[chess.square_file(move.to_square)]
        if (file & board.pawns or not file & board.pieces_mask(chess.QUEEN, not us)
                or not file & board.pieces_mask(chess.KNIGHT, us)):
            continue
        child = context.child(move)
        if context.captures_on_landing(move):
            continue
        for queen in chess.scan_forward(file & board.pieces_mask(chess.QUEEN, not us)):
            screens = chess.between(move.to_square, queen) & board.occupied
            if screens.bit_count() != 1 or not screens & board.pieces_mask(chess.KNIGHT, us):
                continue
            for take in child.generate_legal_captures(from_mask=child.knights, to_mask=screens):
                back = chess.Move(move.to_square, take.to_square)
                taken = play(child, take)
                if not taken.is_legal(back):
                    continue
                recaptured = play(taken, back)
                if not exchange_on(recaptured, take.to_square)[0]:
                    yield Explanation(move, "rook_backs_knight_with_recapture_attacking_queen",
                                      ("The rook lines up against the opposing queen through a knight."
                                       " A knight exchange allows a rook recapture attacking the queen.",),
                                      lines=((move, take, back),))
