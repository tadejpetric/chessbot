"""Bishop exchanges and pawn breaks around an advanced e-pawn."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import CENTER, moves_by
from ..registry import rule
from .advanced_e_pawn import advanced_e_pawn, facing_advanced_e_pawn
from .advanced_knights import our_advanced_e_pawn


@rule(moves=moves_by(chess.BISHOP, to_mask=CENTER, capture=False))
def chased_bishop_in_center(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        start, end = move.from_square, move.to_square
        if not (board.attackers_mask(not us, start) & board.pawns
                and board.attackers_mask(us, end) & board.pawns & CENTER
                and not context.captures_on_landing(move)):
            continue
        targets = context.child(move).attacks_mask(end) & board.pieces_mask(chess.KNIGHT, not us) & chess.BB_BACKRANKS
        if targets:
            yield Explanation(move, "bishop_escapes_pawn_to_center_attacking_undeveloped_knight",
                              ("The bishop evades a pawn by occupying a pawn-supported central square"
                               " and attacking a knight on the back rank.",),
                              bindings=(("knight", chess.lsb(targets)),), lines=((move,),))


@rule(when=our_advanced_e_pawn)
def knight_returns_to_chain_with_bishop_recapture(context):
    board = context.board
    us = board.turn
    head = context.query(our_advanced_e_pawn)
    base = board.attackers_mask(us, chess.lsb(head)) & board.pawns & chess.BB_FILE_D
    if not base:
        return
    for move in context.query(moves_by(chess.KNIGHT, from_mask=chess.BB_BACKRANKS, capture=False)):
        end = move.to_square
        if chess.BB_KNIGHT_ATTACKS[end] & (base | head) != base | head:
            continue
        for take in context.captures_on_landing(move):
            if not chess.BB_SQUARES[take.from_square] & board.bishops & CENTER:
                continue
            after = play(context.child(move), take)
            for back in after.generate_legal_captures(from_mask=after.bishops, to_mask=chess.BB_SQUARES[end]):
                if not exchange_on(play(after, back), end)[0]:
                    yield Explanation(move, "knight_backs_both_chain_pawns_with_bishop_recapture",
                                      ("The knight backs both ends of the pawn chain."
                                       " A central bishop capture can be met by a safe bishop recapture.",),
                                      lines=((move, take, back),))


@rule(moves=moves_by(chess.BISHOP, target=chess.BISHOP, to_mask=CENTER))
def trade_bishops_to_release_d_pawn(context, moves):
    board = context.board
    us = board.turn
    if not advanced_e_pawn(board, us):
        return
    for move in moves:
        for take in context.captures_on_landing(move):
            if not chess.BB_SQUARES[take.from_square] & board.pawns & chess.BB_FILE_D:
                continue
            after = play(context.child(move), take)
            entry = chess.BB_SQUARES[take.from_square]
            for push in after.generate_legal_moves(from_mask=after.pawns & chess.BB_FILE_D, to_mask=entry):
                opened = play(after, push)
                for capture in opened.generate_legal_captures(from_mask=opened.pawns & chess.BB_FILE_E, to_mask=entry):
                    last = play(opened, capture)
                    for queen in last.generate_legal_captures(from_mask=last.queens & chess.BB_FILE_D, to_mask=entry):
                        if not exchange_on(play(last, queen), queen.to_square)[0]:
                            yield Explanation(move, "central_bishop_trade_releases_d_pawn_with_queen_recapture",
                                              ("Exchanging bishops draws the d-pawn off the file."
                                               " The friendly d-pawn can advance, with the queen ready"
                                               " to recapture if the opposing e-pawn takes.",),
                                              lines=((move, take, push, capture, queen),))


@rule(moves=moves_by(chess.BISHOP, target=chess.BISHOP, from_mask=CENTER))
def bishop_exchange_exposes_b_pawn(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        child = context.child(move)
        takes = context.captures_on_landing(move)
        if not any(board.piece_type_at(m.from_square) == chess.KNIGHT for m in takes):
            continue
        for take in takes:
            if board.piece_type_at(take.from_square) != chess.QUEEN:
                continue
            targets = child.attacks_mask(take.from_square) & board.pieces_mask(chess.PAWN, not us) & chess.BB_FILE_B
            after = play(child, take)
            for win in after.generate_legal_captures(from_mask=after.queens, to_mask=targets):
                final = play(after, win)
                if (not exchange_on(final, win.to_square)[0]
                        and final.attacks_mask(win.to_square) & board.pieces_mask(chess.ROOK, not us) & chess.BB_CORNERS):
                    yield Explanation(move, "bishop_trade_leaves_b_pawn_exposed_after_queen_recapture",
                                      ("The bishop can be recaptured by a knight. Recapturing with"
                                       " the queen instead would allow a queen capture of the b-pawn"
                                       " with an attack on the corner rook.",),
                                      lines=((move, take, win),))


@rule(when=facing_advanced_e_pawn)
def f_pawn_break_with_knight_recovery(context):
    board = context.board
    us = board.turn
    enemy = chess.lsb(context.query(facing_advanced_e_pawn))
    supports = board.attackers_mask(not us, enemy) & board.pawns
    if not supports & chess.BB_FILE_D or not supports & chess.BB_FILE_F:
        return
    for move in context.query(moves_by(chess.PAWN, from_mask=chess.BB_FILE_F, capture=False)):
        end = move.to_square
        take = chess.Move(enemy, end)
        child = context.child(move)
        if not child.is_legal(take) or not child.attackers_mask(us, end) & child.rooks:
            continue
        after = play(child, take)
        for back in after.generate_legal_captures(from_mask=after.knights, to_mask=chess.BB_SQUARES[end]):
            final = play(after, back)
            # Neither the break nor its possible fork is useful if the
            # opponent can simply take our queen during this sequence.
            if exchange_on(final, end)[0] or any(
                exchange_on(position, queen)[0]
                for position in (child, final) for queen in position.pieces(chess.QUEEN, us)
            ):
                continue
            yield Explanation(move, "rook_backed_f_pawn_hits_doubly_supported_e_pawn_with_knight_recapture",
                              ("The f-pawn challenges the advanced pawn supported by the d- and f-pawns."
                               " The rook backs the break and a knight can recapture safely.",),
                              lines=((move, take, back),))
            if final.is_check():
                continue
            passed = play(final, chess.Move.null())
            for capture in passed.generate_legal_captures(from_mask=chess.BB_SQUARES[end],
                                                         to_mask=passed.pawns & chess.BB_FILE_G):
                targets = chess.BB_KNIGHT_ATTACKS[capture.to_square] & passed.occupied_co[not us]
                if (targets & passed.queens and targets & passed.bishops
                        and not exchange_on(play(passed, capture), capture.to_square)[0]):
                    yield Explanation(move, "knight_recapturing_f_pawn_can_fork_queen_and_bishop_after_pass",
                                      ("After the knight recapture, a pass allows it to win the g-pawn"
                                       " with a fork of queen and bishop.",),
                                      bindings=(("fork", capture.to_square), ("queen", chess.lsb(targets & passed.queens)),
                                                ("bishop", chess.lsb(targets & passed.bishops))),
                                      lines=((move, take, back),))


@rule(moves=moves_by(chess.KNIGHT, from_mask=chess.BB_BACKRANKS & chess.BB_FILE_B, to_mask=chess.BB_FILE_C))
def knight_development_against_rook_file(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        targets = chess.BB_KNIGHT_ATTACKS[end] & board.pieces_mask(chess.PAWN, not us) & CENTER
        if not targets:
            continue
        for take in context.captures_on_landing(move):
            if not chess.BB_SQUARES[take.from_square] & board.rooks & chess.BB_FILE_C:
                continue
            after = play(context.child(move), take)
            for back in after.generate_legal_captures(from_mask=after.pawns & chess.BB_FILE_B, to_mask=chess.BB_SQUARES[end]):
                yield Explanation(move, "knight_develops_against_center_across_rook_file_with_b_pawn_recapture",
                                  ("The queen knight develops with pressure on the center."
                                   " The b-pawn can take a rook that captures down the file.",),
                                  lines=((move, take, back),))


@rule(when=facing_advanced_e_pawn)
def knight_to_pawn_supported_entry(context):
    board = context.board
    us = board.turn
    advanced = chess.BB_RANK_6 | chess.BB_RANK_7 if us else chess.BB_RANK_2 | chess.BB_RANK_3
    if not board.pieces_mask(chess.ROOK, us) & advanced:
        return
    head = chess.lsb(context.query(facing_advanced_e_pawn))
    for move in context.query(moves_by(chess.KNIGHT, from_mask=chess.BB_FILE_D,
                                       to_mask=chess.BB_FILE_B, capture=False)):
        end = move.to_square
        if not board.attackers_mask(us, end) & board.pawns or context.captures_on_landing(move):
            continue
        for entry in chess.scan_forward(chess.BB_KNIGHT_ATTACKS[end] & chess.BB_KNIGHT_ATTACKS[head]
                                         & chess.BB_FILE_C & ~board.occupied):
            bishops = chess.BB_KNIGHT_ATTACKS[entry] & board.pieces_mask(chess.BISHOP, not us)
            support = board.attackers_mask(us, entry) & board.pawns & chess.BB_FILE_D
            if bishops and support and chess.BB_KNIGHT_ATTACKS[end] & support:
                yield Explanation(move, "knight_backs_d_pawn_with_route_to_hit_bishop_and_advanced_pawn",
                                  ("With the rook deep in enemy territory the knight guards the d-pawn."
                                   " It can aim for a square covered by that pawn to hit a bishop and the e-pawn.",),
                                  bindings=(("entry", entry), ("bishop", chess.lsb(bishops))), lines=((move,),))
