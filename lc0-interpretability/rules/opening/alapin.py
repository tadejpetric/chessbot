"""When a c-pawn backs d4 but denies the queen knight its usual tempo."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import CENTER, bishop_pins_knight_to_king, moves_by
from ..registry import rule


def c_pawn_support(board, color):
    third = chess.BB_RANK_3 if color else chess.BB_RANK_6
    fifth = chess.BB_RANK_5 if color else chess.BB_RANK_4
    return (board.pieces_mask(chess.PAWN, color) & chess.BB_FILE_C & third
            and board.pieces_mask(chess.PAWN, not color) & chess.BB_FILE_C & fifth)


@rule(moves=moves_by(chess.KNIGHT, from_mask=chess.BB_FILE_G & chess.BB_BACKRANKS,
                     to_mask=chess.BB_FILE_F, capture=False))
def king_knight_beside_contested_d_file(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        targets = chess.BB_KNIGHT_ATTACKS[end]
        if c_pawn_support(board, not us):
            child = context.child(move)
            for pawn in chess.scan_forward(targets & CENTER & board.pieces_mask(chess.PAWN, not us)):
                for push in child.generate_legal_moves(from_mask=chess.BB_SQUARES[pawn], to_mask=CENTER):
                    if child.is_capture(push) or not chess.BB_PAWN_ATTACKS[not us][push.to_square] & chess.BB_SQUARES[end]:
                        continue
                    after = play(child, push)
                    for jump in after.generate_legal_moves(from_mask=chess.BB_SQUARES[end], to_mask=CENTER):
                        if (not after.is_capture(jump) and not after.is_attacked_by(not us, jump.to_square)
                                and chess.BB_SQUARES[jump.to_square] & chess.BB_FILE_D):
                            yield Explanation(move, "knight_invites_e_pawn_advance_with_safe_d_file_post",
                                              ("The knight attacks the e-pawn. After the push the opposing c-pawn blocks the knight that could challenge it on the d-file.",),
                                              lines=((move, push, jump),))
            queens = targets & board.pieces_mask(chess.QUEEN, us) & CENTER & chess.BB_FILE_D
            if queens and board.pieces_mask(chess.PAWN, not us) & CENTER & chess.BB_FILE_D:
                yield Explanation(move, "king_knight_develops_to_back_queen_over_contested_d_pawn",
                                  ("The knight develops in support of its queen in front of the contested d-pawn.",),
                                  bindings=(("queen", chess.lsb(queens)),))
        if c_pawn_support(board, us):
            queens = board.attackers_mask(not us, end) & board.queens & CENTER & chess.BB_FILE_D
            if queens and targets & CENTER & chess.BB_FILE_D:
                for take in context.captures_on_landing(move):
                    if not queens & chess.BB_SQUARES[take.from_square]:
                        continue
                    after = play(context.child(move), take)
                    for back in after.generate_legal_captures(from_mask=after.queens, to_mask=chess.BB_SQUARES[end]):
                        yield Explanation(move, "knight_joins_c_pawn_control_of_center_against_advanced_queen",
                                          ("The knight joins the c-pawn's control of the d-file square. The queen backs the knight.",),
                                          lines=((move, take, back),))


@rule(moves=moves_by(chess.PAWN, target=chess.PAWN, from_mask=CENTER, to_mask=CENTER))
def trade_against_queen_without_knight_tempo(context, moves):
    board = context.board
    us = board.turn
    if not c_pawn_support(board, us):
        return
    for move in moves:
        for take in context.captures_on_landing(move):
            if board.piece_type_at(take.from_square) == chess.QUEEN and len(context.captures_on_landing(move)) == 1:
                yield Explanation(move, "king_pawn_exchanges_with_only_queen_recapture_against_c_pawn_setup",
                                  ("The king pawn takes in the center. Only the queen can retake with the opposing c-pawn already advanced.",),
                                  lines=((move, take),))


@rule(moves=moves_by(chess.QUEEN, target=chess.PAWN, to_mask=CENTER))
def queen_takes_while_knight_is_blocked(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        for knight in chess.scan_forward(board.pieces_mask(chess.KNIGHT, not us) & chess.BB_BACKRANKS):
            route = chess.BB_KNIGHT_ATTACKS[knight] & chess.BB_KNIGHT_ATTACKS[move.to_square]
            blocked = route & board.pieces_mask(chess.PAWN, not us) & chess.BB_FILE_C
            if blocked and not context.captures_on_landing(move):
                yield Explanation(move, "queen_takes_center_pawn_with_knight_tempo_blocked",
                                  ("A c-pawn blocks the knight development that would attack the queen after the capture.",),
                                  bindings=(("blocker", chess.lsb(blocked)), ("knight", knight)))


@rule(moves=moves_by(chess.BISHOP, capture=False, from_mask=chess.BB_BACKRANKS))
def bishop_backs_knight_against_pin(context, moves):
    board = context.board
    us = board.turn
    queens = board.pieces_mask(chess.QUEEN, not us) & CENTER
    if not queens:
        return
    for move in moves:
        child = context.child(move)
        for knight in chess.scan_forward(child.attacks_mask(move.to_square) & board.pieces_mask(chess.KNIGHT, us)):
            if not board.attackers_mask(not us, knight) & queens:
                continue
            for take in child.generate_legal_captures(from_mask=child.bishops, to_mask=chess.BB_SQUARES[knight]):
                after = play(child, take)
                back = chess.Move(move.to_square, knight)
                if after.is_legal(back):
                    yield Explanation(move, "bishop_develops_to_retake_on_knight_under_queen_and_bishop_pressure",
                                      ("The bishop develops to replace a knight attacked by both queen and bishop.",),
                                      lines=((move, take, back),))


@rule(moves=moves_by(chess.PAWN, capture=False, from_mask=chess.BB_FILE_E))
def support_advanced_queen(context, moves):
    board = context.board
    us = board.turn
    queens = board.pieces_mask(chess.QUEEN, us) & CENTER & chess.BB_FILE_D
    if not queens:
        return
    for move in moves:
        targets = chess.BB_PAWN_ATTACKS[us][move.to_square] & queens
        if not targets:
            continue
        child = context.child(move)
        for bishop in chess.scan_forward(board.pieces_mask(chess.BISHOP, us) & chess.BB_BACKRANKS):
            if move.from_square in board.attacks(bishop) and child.attacks_mask(bishop) & ~board.attacks_mask(bishop):
                yield Explanation(move, "e_pawn_guards_advanced_queen_and_opens_bishop",
                                  ("The e-pawn supports the queen on the d-file and opens a bishop diagonal.",),
                                  bindings=(("queen", chess.lsb(targets)), ("bishop", bishop)))


@rule(moves=moves_by(chess.KNIGHT, capture=False, from_mask=chess.BB_BACKRANKS))
def knight_develops_against_queen(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        targets = chess.BB_KNIGHT_ATTACKS[end] & board.pieces_mask(chess.QUEEN, not us) & CENTER
        if targets and board.attackers_mask(us, end) & board.pawns and not exchange_on(context.child(move), end)[0]:
            yield Explanation(move, "pawn_guarded_knight_develops_with_tempo_against_central_queen",
                              ("A pawn guards the developing knight as it attacks a central queen.",),
                              bindings=(("queen", chess.lsb(targets)),))


@rule(moves=moves_by(chess.PAWN, target=chess.PAWN, from_mask=chess.BB_FILE_C, to_mask=CENTER))
def exchange_beside_bishop_pressure(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        queens = board.attackers_mask(us, end) & board.queens & CENTER
        if not queens:
            continue
        for knight in chess.scan_forward(board.attackers_mask(not us, end) & board.knights):
            if board.attackers_mask(us, knight) & board.bishops & ~chess.BB_BACKRANKS:
                for back in context.captures_on_landing(move):
                    if board.piece_type_at(back.from_square) == chess.PAWN:
                        yield Explanation(move, "queen_backed_c_pawn_exchange_with_bishop_on_recapturing_knight",
                                          ("The queen backs the exchange and a bishop attacks the knight that could replace the pawn.",),
                                          lines=((move, back),), bindings=(("knight", knight),))


@rule(moves=moves_by(chess.QUEEN, capture=False, from_mask=CENTER))
def queen_evades_developing_knight(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        start, end = move.from_square, move.to_square
        attackers = board.attackers_mask(not us, start) & board.knights
        if not attackers or context.captures_on_landing(move):
            continue
        child = context.child(move)
        targets = child.attacks_mask(end)
        if (chess.BB_SQUARES[end] & chess.BB_FILE_D and targets & board.pieces_mask(chess.PAWN, not us) & CENTER
                and targets & board.pieces_mask(chess.KNIGHT, us) and board.has_queenside_castling_rights(us)):
            ready = play(child, chess.Move.null())
            if any(ready.is_queenside_castling(m) for m in ready.generate_castling_moves()):
                yield Explanation(move, "queen_evades_knight_keeping_center_pressure_and_long_castling",
                                  ("The queen stays on the d-file, covers a knight and leaves the way clear for long castling.",),
                                  lines=((move,),))
        for bishop in chess.scan_forward(targets & board.pieces_mask(chess.BISHOP, us)):
            for knight in chess.scan_forward(child.attacks_mask(bishop) & attackers):
                if chess.between(end, knight) & chess.BB_SQUARES[bishop]:
                    yield Explanation(move, "queen_evades_knight_behind_bishop_attacking_it",
                                      ("The queen lines up behind a bishop attacking the same knight.",),
                                      bindings=(("bishop", bishop), ("knight", knight)))


@rule()
def castle_releases_attack_on_queen(context):
    board = context.board
    us = board.turn
    for move in board.generate_castling_moves():
        child = context.child(move)
        for knight in board.pieces(chess.KNIGHT, us):
            queens = chess.BB_KNIGHT_ATTACKS[knight] & board.pieces_mask(chess.QUEEN, not us)
            if queens and board.is_pinned(us, knight) and not child.is_pinned(us, knight):
                yield Explanation(move, "castle_unpins_knight_attacking_queen",
                                  ("Castling releases a pinned knight with an attack on the opposing queen.",),
                                  bindings=(("knight", knight), ("queen", chess.lsb(queens))))


@rule(moves=moves_by(chess.PAWN, capture=False, from_mask=CENTER, to_mask=CENTER))
def push_isolated_pawn_against_knight(context, moves):
    board = context.board
    us = board.turn
    if board.pieces_mask(chess.PAWN, us) & (chess.BB_FILE_C | chess.BB_FILE_E):
        return
    for move in moves:
        end = move.to_square
        knights = chess.BB_PAWN_ATTACKS[us][end] & board.pieces_mask(chess.KNIGHT, not us)
        if not knights or not board.attackers_mask(us, end) & board.knights:
            continue
        for take in context.captures_on_landing(move):
            if board.piece_type_at(take.from_square) != chess.PAWN:
                continue
            after = play(context.child(move), take)
            for back in after.generate_legal_captures(from_mask=after.knights, to_mask=chess.BB_SQUARES[end]):
                yield Explanation(move, "isolated_d_pawn_attacks_knight_with_knight_recapture",
                                  ("The isolated d-pawn advances against a knight. A pawn capture lets a knight replace it.",),
                                  lines=((move, take, back),))


@rule(moves=moves_by(chess.BISHOP, target=chess.KNIGHT))
def queen_backed_bishop_exchanges_under_attack(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        if not board.attackers_mask(not us, move.from_square) & board.pawns:
            continue
        for take in context.captures_on_landing(move):
            if board.piece_type_at(take.from_square) != chess.PAWN:
                continue
            after = play(context.child(move), take)
            for queen in after.generate_legal_captures(from_mask=after.queens, to_mask=chess.BB_SQUARES[move.to_square]):
                if not exchange_on(play(after, queen), move.to_square)[0]:
                    yield Explanation(move, "chased_bishop_trades_knight_with_safe_queen_capture_of_pawn",
                                      ("The attacked bishop trades for a knight. The queen can take the recapturing pawn.",),
                                      lines=((move, take, queen),))


@rule(moves=moves_by(chess.PAWN, target=chess.BISHOP))
def b_pawn_rebuilds_center_support(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        if (chess.BB_SQUARES[move.from_square] & chess.BB_FILE_B
                and chess.BB_PAWN_ATTACKS[us][end] & CENTER & board.pieces_mask(chess.PAWN, us)
                and board.attackers_mask(not us, end) & board.queens):
            yield Explanation(move, "b_pawn_takes_bishop_restoring_center_support_under_queen_attack",
                              ("The b-pawn takes a bishop and supports the center despite the queen's attack.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.KNIGHT, from_mask=chess.BB_FILE_G & chess.BB_BACKRANKS, capture=False))
def develop_guarding_advanced_bishop(context, moves):
    board = context.board
    us = board.turn
    if not board.has_kingside_castling_rights(us):
        return
    for move in moves:
        child = context.child(move)
        guards = child.attacks_mask(move.to_square) & board.pieces_mask(chess.BISHOP, us)
        if guards and not context.captures_on_landing(move):
            ready = play(child, chess.Move.null())
            if any(ready.is_kingside_castling(castle) for castle in ready.generate_castling_moves()):
                yield Explanation(move, "knight_guards_advanced_bishop_and_clears_short_castling",
                                  ("The knight develops in support of a bishop and leaves short castling available.",),
                                  bindings=(("bishop", chess.lsb(guards)),))


def queen_exchange_loses_pawn(child, take):
    """Can the queen take the pawn and let a knight finish the exchange?"""
    if not child.is_legal(take):
        return
    after = play(child, take)
    target = chess.BB_SQUARES[take.to_square]
    if exchange_on(after, take.to_square)[0]:
        return
    for back in after.generate_legal_captures(from_mask=after.queens, to_mask=target):
        traded = play(after, back)
        for finish in traded.generate_legal_captures(from_mask=traded.knights, to_mask=target):
            if not exchange_on(play(traded, finish), take.to_square)[0]:
                yield take, back, finish


@rule(moves=moves_by(chess.KNIGHT, from_mask=chess.BB_BACKRANKS, capture=False))
def defend_before_chasing_queen(context, moves):
    board = context.board
    us = board.turn
    for pawn in chess.scan_forward(CENTER & board.pieces_mask(chess.PAWN, us)):
        attackers = board.attackers_mask(not us, pawn)
        if not attackers & board.knights:
            continue
        for queen in chess.scan_forward(attackers & board.queens):
            take = chess.Move(queen, pawn)
            for move in moves:
                if not chess.BB_KNIGHT_ATTACKS[move.to_square] & chess.BB_SQUARES[pawn]:
                    continue
                child = context.child(move)
                back = chess.Move(move.to_square, pawn)
                if (not child.is_legal(take) or not play(child, take).is_legal(back)
                        or exchange_on(child, pawn)[0]):
                    continue
                for chase in moves:
                    if (chase.from_square == move.from_square
                            or not chess.BB_KNIGHT_ATTACKS[chase.to_square] & chess.BB_SQUARES[queen]):
                        continue
                    for line in queen_exchange_loses_pawn(context.child(chase), take):
                        yield Explanation(move, "knight_guards_center_before_queen_chase",
                                          ("The other knight can chase the queen, but she can take the center"
                                           " pawn and trade queens under knight cover. Defend the pawn first.",),
                                          lines=((move, take, back), (chase, *line)))


@rule(moves=moves_by(chess.BISHOP, capture=False))
def bishop_unpins_knight_against_queen(context, moves):
    board = context.board
    us = board.turn
    for knight in board.pieces(chess.KNIGHT, us):
        queens = chess.BB_KNIGHT_ATTACKS[knight] & board.pieces_mask(chess.QUEEN, not us)
        if not queens or not board.is_pinned(us, knight):
            continue
        for bishop in chess.scan_forward(board.attackers_mask(not us, knight) & board.bishops):
            if not bishop_pins_knight_to_king(board, us, bishop, knight):
                continue
            take = chess.Move(bishop, knight)
            for move in moves:
                child = context.child(move)
                if child.is_pinned(us, knight) or not child.is_legal(take):
                    continue
                back = chess.Move(move.to_square, knight)
                if play(child, take).is_legal(back):
                    yield Explanation(move, "bishop_unpins_knight_attacking_queen",
                                      ("The bishop releases the knight's attack on the queen"
                                       " and can recapture if the pinning bishop takes.",),
                                      lines=((move, take, back),), bindings=(("queen", chess.lsb(queens)),))


@rule(moves=moves_by(chess.PAWN, capture=False, from_mask=CENTER, to_mask=CENTER))
def unmask_bishop_against_second_knight(context, moves):
    board = context.board
    us = board.turn
    knights = board.pieces_mask(chess.KNIGHT, not us)
    for move in moves:
        attacked = chess.BB_PAWN_ATTACKS[us][move.to_square] & knights
        if not attacked:
            continue
        child = context.child(move)
        for bishop in chess.scan_forward(board.attackers_mask(us, move.from_square) & board.bishops):
            opened = child.attacks_mask(bishop) & ~board.attacks_mask(bishop) & knights & ~attacked
            if opened and not child.is_pinned(us, bishop):
                yield Explanation(move, "center_push_attacks_knight_and_uncovers_bishop_on_another",
                                  ("The pawn attacks a knight while clearing the bishop's diagonal"
                                   " to the other knight.",),
                                  bindings=(("bishop", bishop), ("direct", chess.lsb(attacked)),
                                            ("discovered", chess.lsb(opened))))
