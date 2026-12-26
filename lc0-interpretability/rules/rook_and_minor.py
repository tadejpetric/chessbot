"""Rook trades, doubled rooks and minor pieces covering the back rank."""

import chess

from .core import Explanation
from .geometry import exchange_on, play
from .king_and_rooks import queenless_rooks
from .queries import CENTER, moves_by
from .registry import rule


@rule(when=queenless_rooks)
def offer_exchange_on_bishop_diagonal(context):
    board = context.board
    us = board.turn
    if not board.pieces_mask(chess.BISHOP, us):
        return
    back = chess.BB_RANK_8 if us else chess.BB_RANK_1
    for move in context.query(moves_by(chess.ROOK, capture=False)):
        end = move.to_square
        if not board.attackers_mask(us, end) & board.bishops:
            continue
        child = context.child(move)
        for take in context.captures_on_landing(move):
            if board.piece_type_at(take.from_square) != chess.ROOK:
                continue
            after = play(child, take)
            for recapture in after.generate_legal_captures(from_mask=after.bishops, to_mask=chess.BB_SQUARES[end]):
                if exchange_on(play(after, recapture), end)[0] or exchange_on(child, end)[0]:
                    continue
                line = (move, take, recapture)
                if back & chess.BB_SQUARES[end]:
                    yield Explanation(move, "rook_contests_back_rank_with_safe_bishop_recapture",
                                      ("The rook enters on the back rank. The bishop can safely complete a rook exchange there.",),
                                      lines=(line,))
                    if child.is_check():
                        yield Explanation(move, "bishop_supported_rook_exchange_checks_on_back_rank",
                                          ("The rook offers the exchange with check.",), lines=(line,))
                rank = chess.square_rank(take.from_square)
                invaded = rank < 3 if us else rank > 4
                if invaded and chess.square_file(take.from_square) == chess.square_file(end):
                    yield Explanation(move, "rook_contests_invading_rooks_file_with_bishop_recapture",
                                      ("The rook challenges an invading rook on its file. The bishop can recapture safely.",),
                                      lines=(line,))


@rule(when=queenless_rooks)
def reinforce_back_rank(context):
    board = context.board
    us = board.turn
    home = chess.BB_RANK_1 if us else chess.BB_RANK_8
    rooks = board.pieces_mask(chess.ROOK, us)
    if not rooks or not home & board.pieces_mask(chess.KING, us):
        return
    for move in context.query(moves_by(chess.KNIGHT, capture=False)):
        end = move.to_square
        cover = chess.BB_KNIGHT_ATTACKS[end] & home
        if not cover or context.captures_on_landing(move):
            continue
        child = context.child(move)
        for block in chess.scan_forward(cover):
            defender = child.attackers_mask(us, block) & rooks
            if not defender or board.attacks_mask(move.from_square) & chess.BB_SQUARES[block]:
                continue
            for check in child.generate_legal_moves(from_mask=child.rooks, to_mask=home):
                if not child.gives_check(check) or not chess.between(check.to_square, board.king(us)) & chess.BB_SQUARES[block]:
                    continue
                after = play(child, check)
                for interpose in after.generate_legal_moves(from_mask=defender, to_mask=chess.BB_SQUARES[block]):
                    challenge = play(after, interpose)
                    take = chess.Move(check.to_square, block)
                    back = chess.Move(end, block)
                    if challenge.is_legal(take) and play(challenge, take).is_legal(back):
                        yield Explanation(move, "knight_covers_rook_block_against_back_rank_check",
                                          ("The knight covers a rook interposition and can recapture after a back-rank check.",),
                                          lines=((move, check, interpose, take, back),))


@rule(when=queenless_rooks)
def king_leaves_rook_check(context):
    board = context.board
    us = board.turn
    if not board.checkers_mask() & board.rooks or not chess.BB_SQUARES[board.king(us)] & chess.BB_BACKRANKS:
        return
    for move in context.query(moves_by(chess.KING, capture=False)):
        end = move.to_square
        guards = chess.BB_KING_ATTACKS[end] & board.pieces_mask(chess.PAWN, us)
        for pawn in chess.scan_forward(guards):
            if (not chess.BB_SQUARES[end] & chess.BB_BACKRANKS and chess.popcount(guards) >= 2
                    and board.attackers_mask(not us, pawn) & board.rooks):
                yield Explanation(move, "king_leaves_back_rank_check_guarding_rook_target_and_neighbor",
                                  ("The king steps off the back rank, guarding an attacked pawn and a second pawn.",),
                                  bindings=(("target", pawn),))


@rule(when=queenless_rooks)
def double_behind_bishop_supported_rook(context):
    board = context.board
    us = board.turn
    back = chess.BB_RANK_8 if us else chess.BB_RANK_1
    front = board.pieces_mask(chess.ROOK, us) & back
    if not front or chess.popcount(board.pieces_mask(chess.ROOK, us)) < 2:
        return
    for rook in chess.scan_forward(front):
        if not board.attackers_mask(us, rook) & board.bishops:
            continue
        for enemy in chess.scan_forward(board.attackers_mask(not us, rook) & board.rooks):
            if not board.attackers_mask(not us, enemy) & board.knights:
                continue
            for move in context.query(moves_by(chess.ROOK, capture=False)):
                end = move.to_square
                if (chess.square_file(end) != chess.square_file(rook) or move.from_square == rook
                        or chess.square_file(move.from_square) == chess.square_file(rook)):
                    continue
                child = context.child(move)
                take, back_move = chess.Move(enemy, rook), chess.Move(end, rook)
                if child.is_legal(take) and not exchange_on(child, end)[0]:
                    after = play(child, take)
                    if after.is_legal(back_move) and after.gives_check(back_move):
                        yield Explanation(move, "double_behind_bishop_supported_rook_with_checking_recapture",
                                          ("The opposing rook has knight cover. Doubling behind the bishop-supported rook allows a recapture with check.",),
                                          lines=((move, take, back_move),))


@rule(when=queenless_rooks)
def surround_supported_rook(context):
    board = context.board
    us = board.turn
    home = chess.BB_RANK_1 if us else chess.BB_RANK_8
    invaders = board.pieces_mask(chess.ROOK, not us) & home
    if not invaders or not board.pieces_mask(chess.ROOK, us) & home:
        return
    for move in context.query(moves_by(chess.ROOK, capture=False, to_mask=home)):
        end = move.to_square
        for invader in chess.scan_forward(invaders):
            if not board.attackers_mask(not us, invader) & board.rooks:
                continue
            child = context.child(move)
            attacks = child.attackers_mask(us, invader) & child.rooks
            if chess.popcount(attacks) != 2 or not attacks & chess.BB_SQUARES[end]:
                continue
            for take in context.captures_on_landing(move):
                if take.from_square == invader:
                    after = play(child, take)
                    for back in after.generate_legal_captures(from_mask=after.rooks, to_mask=chess.BB_SQUARES[end]):
                        yield Explanation(move, "both_rooks_contest_doubled_rooks_on_back_rank",
                                          ("Both rooks attack the front rook of a doubled pair and can trade it off.",),
                                          lines=((move, take, back),))


@rule(when=queenless_rooks)
def choose_back_rank_exchange(context):
    board = context.board
    us = board.turn
    for move in context.query(moves_by(chess.ROOK, target=chess.ROOK, to_mask=chess.BB_BACKRANKS)):
        start, end = move.from_square, move.to_square
        if move in context.checking_moves and board.attackers_mask(us, start) & board.rooks:
            other = board.attacks_mask(start) & board.pieces_mask(chess.ROOK, not us) & ~chess.BB_SQUARES[end]
            if any(board.is_legal(chess.Move(start, square)) for square in chess.scan_forward(other)):
                yield Explanation(move, "supported_rook_chooses_checking_trade_between_two_rooks",
                                  ("The supported rook can take either rook and chooses the capture with check.",),
                                  lines=((move,),))
        if not board.checkers_mask() & chess.BB_SQUARES[end]:
            continue
        for alternative in board.generate_legal_captures(from_mask=board.knights, to_mask=chess.BB_SQUARES[end]):
            for pawn in chess.scan_forward(board.pieces_mask(chess.PAWN, not us) & CENTER):
                advance = pawn + (-8 if us else 8)
                if board.attacks_mask(alternative.from_square) & chess.BB_SQUARES[advance]:
                    yield Explanation(move, "rook_recaptures_preserving_knight_control_of_center_advance",
                                      ("Both rook and knight can answer check. Recapturing with the rook keeps the knight covering a central pawn advance.",),
                                      lines=((move,), (alternative,)), bindings=(("pawn", pawn),))


@rule(when=queenless_rooks)
def rook_pressures_lone_center_pawn(context):
    board = context.board
    us = board.turn
    pawns = board.pieces_mask(chess.PAWN, not us) & CENTER
    if not pawns:
        return
    for move in context.query(moves_by(chess.ROOK, capture=False)):
        start, end = move.from_square, move.to_square
        if not chess.BB_SQUARES[start] & chess.BB_BACKRANKS or context.captures_on_landing(move):
            continue
        targets = context.child(move).attacks_mask(end) & pawns & ~board.attacks_mask(start)
        for pawn in chess.scan_forward(targets):
            if board.is_attacked_by(not us, pawn):
                continue
            if chess.square_file(pawn) == chess.square_file(end):
                yield Explanation(move, "rook_takes_file_of_loose_central_pawn",
                                  ("The rook steps onto the file of an undefended central pawn.",),
                                  bindings=(("pawn", pawn),))
            else:
                yield Explanation(move, "rook_comes_down_file_to_attack_loose_center_pawn_from_side",
                                  ("The rook leaves its back rank and attacks an undefended central pawn from the side.",),
                                  bindings=(("pawn", pawn),))


@rule(when=queenless_rooks)
def play_against_doubled_pawns(context):
    board = context.board
    us = board.turn
    own, enemy = (board.pieces_mask(chess.PAWN, color) for color in (us, not us))
    for move in context.query(moves_by(chess.PAWN, capture=False)):
        start, end = move.from_square, move.to_square
        if move.promotion or context.captures_on_landing(move):
            continue
        file = chess.BB_FILES[chess.square_file(start)]
        rank = chess.BB_RANK_4 if us else chess.BB_RANK_5
        if not chess.BB_SQUARES[end] & rank:
            continue
        if chess.popcount(file & own) > 1:
            yield Explanation(move, "front_doubled_pawn_reaches_fourth_safely_in_rook_ending",
                              ("The front doubled pawn reaches the fourth rank without allowing an immediate capture.",),
                              lines=((move,),))
        if chess.square_distance(start, end) != 1:
            continue
        for square in chess.scan_forward(chess.BB_PAWN_ATTACKS[us][end] & ~board.occupied):
            if board.attackers_mask(us, square) & board.rooks:
                continue
            on_file = enemy & chess.BB_FILES[chess.square_file(square)]
            if chess.popcount(on_file) < 2:
                continue
            child = context.child(move)
            for push in child.generate_legal_moves(from_mask=on_file, to_mask=chess.BB_SQUARES[square]):
                after = play(child, push)
                take = chess.Move(end, square)
                if after.is_legal(take) and not exchange_on(play(after, take), square)[0]:
                    yield Explanation(move, "pawn_restrains_front_doubled_pawn_in_rook_ending",
                                      ("The pawn takes control of the advance square of the opposing doubled pawns.",),
                                      lines=((move, push, take),))


@rule(when=queenless_rooks)
def bishop_intervenes_on_rook_rank(context):
    board = context.board
    us = board.turn
    for move in context.query(moves_by(chess.BISHOP, capture=False)):
        end = move.to_square
        rank = chess.BB_RANKS[chess.square_rank(end)]
        pawns = board.pieces_mask(chess.PAWN, us) & CENTER & rank
        if not pawns or not board.attackers_mask(us, end) & board.rooks:
            continue
        for take in context.captures_on_landing(move):
            if not chess.BB_SQUARES[take.from_square] & rank & board.rooks:
                continue
            for pawn in chess.scan_forward(pawns):
                if (not chess.between(take.from_square, pawn) & chess.BB_SQUARES[end]
                        or not chess.BB_KING_ATTACKS[end] & board.attackers_mask(us, end) & board.rooks):
                    continue
                after = play(context.child(move), take)
                for back in after.generate_legal_captures(from_mask=after.rooks, to_mask=chess.BB_SQUARES[end]):
                    if not exchange_on(play(after, back), end)[0]:
                        yield Explanation(move, "bishop_screens_center_pawn_from_rook_with_rook_recapture",
                                          ("A bishop under rook cover steps between the opposing rook and the center pawn.",),
                                          bindings=(("pawn", pawn),), lines=((move, take, back),))


@rule(when=queenless_rooks)
def active_knight(context):
    board = context.board
    us = board.turn
    enemy = board.pieces_mask(chess.PAWN, not us)
    for move in context.query(moves_by(chess.KNIGHT, capture=False)):
        end = move.to_square
        if exchange_on(context.child(move), end)[0]:
            continue
        if move in context.checking_moves:
            yield Explanation(move, "knight_checks_without_losing_material_in_rook_ending",
                              ("The knight checks without losing material on the landing square.",),
                              lines=((move,),))
        targets = chess.BB_KNIGHT_ATTACKS[end] & enemy
        if chess.popcount(targets) < 2:
            continue
        for pawn in chess.scan_forward(targets):
            others = targets & board.attackers_mask(not us, pawn) & board.pawns
            if (others and others & chess.BB_KING_ATTACKS[board.king(not us)]
                    and context.child(move).attackers_mask(us, pawn) & board.rooks):
                yield Explanation(move, "knight_attacks_both_pawns_in_chain_reinforcing_rook",
                                  ("The knight joins the rook against a pawn and attacks its defender beside the king.",),
                                  bindings=(("target", pawn), ("defender", chess.lsb(others))))


@rule(when=queenless_rooks)
def king_keeps_pawns_in_reach(context):
    board = context.board
    us = board.turn
    if not board.is_check():
        return
    for move in context.query(moves_by(chess.KING, capture=False)):
        start, end = move.from_square, move.to_square
        protected = chess.BB_KING_ATTACKS[end] & board.pieces_mask(chess.PAWN, us)
        if not protected:
            continue
        if end - start == (-8 if us else 8):
            abandoned = chess.BB_KING_ATTACKS[start] & board.pieces_mask(chess.PAWN, us) & ~protected
            if any(exchange_on(context.child(move), pawn)[0] for pawn in chess.scan_forward(abandoned)):
                continue
            yield Explanation(move, "king_steps_straight_back_from_check_covering_pawn",
                              ("The king steps back a rank on the same file while protecting a pawn.",),
                              bindings=(("pawn", chess.lsb(protected)),))
        if board.checkers_mask() & board.knights:
            file = chess.BB_FILES[chess.square_file(end)]
            for pawn in chess.scan_forward(protected & file & CENTER):
                if (pawn - end == (8 if us else -8) and board.attackers_mask(not us, pawn) & board.rooks):
                    yield Explanation(move, "king_escapes_knight_check_behind_rook_target",
                                      ("The king escapes check behind a central pawn under rook attack.",),
                                      bindings=(("pawn", pawn),))


@rule(moves=moves_by(chess.KNIGHT, capture=False))
def knight_covers_rook_target(context, moves):
    board = context.board
    us = board.turn
    if board.queens or not board.pieces_mask(chess.ROOK, not us):
        return
    pawns = board.pieces_mask(chess.PAWN, us)
    for move in moves:
        end = move.to_square
        covered = chess.BB_KNIGHT_ATTACKS[end] & pawns
        if not covered or context.captures_on_landing(move):
            continue
        child = context.child(move)
        for pawn in chess.scan_forward(covered & ~board.attacks_mask(move.from_square)):
            for reply in child.generate_legal_captures(from_mask=child.rooks, to_mask=chess.BB_SQUARES[pawn]):
                back = chess.Move(end, pawn)
                if play(child, reply).is_legal(back):
                    yield Explanation(move, "knight_backs_pawn_against_rook_capture",
                                      ("A knight adds cover to a pawn and can recapture a rook that takes it.",),
                                      lines=((move, reply, back),))
                    if covered.bit_count() >= 2:
                        yield Explanation(move, "knight_covers_second_pawn_while_defending_against_rook",
                                          ("The knight simultaneously covers a second pawn.",),
                                          bindings=(("other", chess.lsb(covered & ~chess.BB_SQUARES[pawn])),))


@rule(moves=moves_by(chess.ROOK, capture=False))
def pin_pawn_against_king(context, moves):
    board = context.board
    them = not board.turn
    king = board.king(them)
    aligned = board.pieces_mask(chess.PAWN, them) & chess.BB_RANKS[chess.square_rank(king)]
    for pawn in chess.scan_forward(aligned):
        if board.is_pinned(them, pawn) or board.attackers_mask(them, pawn) & board.knights:
            continue
        for move in moves:
            if not chess.between(move.to_square, king) & chess.BB_SQUARES[pawn]:
                continue
            child = context.child(move)
            if child.is_pinned(them, pawn) and not context.captures_on_landing(move):
                yield Explanation(move, "rook_pins_pawn_outside_knight_cover",
                                  ("The rook attacks a pawn along the king's rank and pins it."
                                   " No knight yet covers the pawn.",),
                                  bindings=(("pawn", pawn), ("king", king)))
