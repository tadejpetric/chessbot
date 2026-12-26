"""King activity, knight pressure, and outside passers in rook endings."""

import chess

from .activity import relative_rank
from .core import Explanation
from .endgame import distance_to_center
from .geometry import exchange_on, play
from .king_and_rooks import queenless_rooks
from .queries import CENTER, moves_by, passed_pawns
from .registry import rule


@rule(when=queenless_rooks)
def king_takes_over_defense(context):
    board = context.board
    us = board.turn
    own = board.pieces_mask(chess.PAWN, us)
    for move in context.query(moves_by(chess.KING, capture=False)):
        start, end = move.from_square, move.to_square
        if distance_to_center(end) >= distance_to_center(start):
            continue
        cover = chess.BB_KING_ATTACKS[end]
        added = cover & ~chess.BB_KING_ATTACKS[start]
        for pawn in chess.scan_forward(added & own):
            if board.attackers_mask(not us, pawn) & board.knights:
                if (chess.BB_FILES[chess.square_file(end)] & cover & own).bit_count() == 2:
                    yield Explanation(move, "king_guards_both_doubled_pawns_against_knight",
                                      ("The king steps between doubled pawns to cover both,"
                                       " including the one attacked by a knight.",), lines=((move,),))
                yield Explanation(move, "king_centralizes_to_guard_knight_target",
                                  ("Moving inward the king takes over defense of a pawn attacked by a knight.",),
                                  bindings=(("pawn", pawn),), lines=((move,),))
        for knight in chess.scan_forward(cover & board.pieces_mask(chess.KNIGHT, us)):
            if (board.attackers_mask(not us, knight) & board.rooks and cover & own
                    and not exchange_on(context.child(move), knight)[0]):
                yield Explanation(move, "king_centralizes_beside_rook_target_and_pawn",
                                  ("The king steps inward, guarding both the knight under rook attack and a pawn.",),
                                  bindings=(("knight", knight),), lines=((move,),))


def king_recovery_lines(board, pawn, knight):
    """Trace the rook-first exchange even when taking with the knight scores equally."""
    target = chess.BB_SQUARES[pawn]
    for take in board.generate_legal_captures(from_mask=board.rooks, to_mask=target):
        after = play(board, take)
        for back in after.generate_legal_captures(from_mask=after.rooks, to_mask=target):
            traded = play(after, back)
            follow = chess.Move(knight, pawn)
            finish = chess.Move(board.king(not board.turn), pawn)
            if traded.is_legal(follow) and play(traded, follow).is_legal(finish):
                yield take, back, follow, finish


@rule(when=queenless_rooks)
def king_approaches_rook_target(context):
    board = context.board
    us = board.turn
    if not board.pieces_mask(chess.KNIGHT, not us):
        return
    for move in context.query(moves_by(chess.KING, capture=False)):
        start, end = move.from_square, move.to_square
        if board.is_castling(move) or distance_to_center(end) >= distance_to_center(start):
            continue
        child = context.child(move)
        for pawn in board.pieces(chess.PAWN, us):
            if chess.square_distance(end, pawn) != 2 or chess.square_distance(start, pawn) <= 2:
                continue
            if (not child.attackers_mask(not us, pawn) & child.rooks or exchange_on(child, pawn)[0]):
                continue
            jumps = chess.BB_KNIGHT_ATTACKS[pawn] & ~child.occupied
            for jump in child.generate_legal_moves(from_mask=child.knights, to_mask=jumps):
                attacked = play(child, jump)
                if attacked.is_check() or not exchange_on(play(attacked, chess.Move.null()), pawn)[0]:
                    continue
                guard = chess.BB_KING_ATTACKS[pawn] & ~attacked.occupied
                for step in attacked.generate_legal_moves(from_mask=chess.BB_SQUARES[end], to_mask=guard):
                    defended = play(attacked, step)
                    if exchange_on(defended, pawn)[0]:
                        continue
                    for line in king_recovery_lines(defended, pawn, jump.to_square):
                        yield Explanation(move, "king_approaches_rook_target_before_knight_joins_attack",
                                          ("The king can reach the pawn in two moves. When a knight"
                                           " joins the attacking rook, the king's second step prevents"
                                           " a pawn loss by covering the final recapture.",),
                                          bindings=(("pawn", pawn),),
                                          lines=((move, jump, step, *line),))


@rule(when=queenless_rooks)
def oppose_rook_pressure(context):
    board = context.board
    us = board.turn
    own = board.pieces_mask(chess.PAWN, us)
    for move in context.query(moves_by(chess.ROOK, capture=False)):
        end = move.to_square
        file = chess.BB_FILES[chess.square_file(end)]
        cover = context.child(move).attacks_mask(end) & file & own
        if not cover or exchange_on(context.child(move), end)[0]:
            continue
        for pawn in chess.scan_forward(cover):
            if (board.attackers_mask(not us, pawn) & board.rooks
                    and not board.is_attacked_by(us, pawn)
                    and relative_rank(end, us) < relative_rank(pawn, us)):
                yield Explanation(move, "rook_behind_loose_pawn_attacked_by_rook",
                                  ("The rook steps behind a pawn attacked by the opposing rook.",),
                                  bindings=(("pawn", pawn),), lines=((move,),))


@rule(when=queenless_rooks)
def rook_hits_both_sides(context):
    board = context.board
    us = board.turn
    enemy = board.occupied_co[not us]
    pawns = board.pawns & enemy
    for move in context.query(moves_by(chess.ROOK, capture=False)):
        end = move.to_square
        child = context.child(move)
        attacks = child.attacks_mask(end)
        if exchange_on(child, end)[0]:
            continue
        rank = chess.BB_RANKS[chess.square_rank(end)]
        along = attacks & rank
        if along & pawns and along & enemy & board.knights:
            yield Explanation(move, "rook_attacks_knight_and_pawn_on_same_rank",
                              ("The rook pressures a knight on one side and a pawn on the other.",), lines=((move,),))
        if relative_rank(end, us) == 6 and relative_rank(move.from_square, us) != 6:
            for pawn in chess.scan_forward(along & pawns & chess.BB_KING_ATTACKS[board.king(not us)]):
                if child.is_pinned(not us, pawn) and child.attackers_mask(us, pawn) & board.knights:
                    yield Explanation(move, "rook_pins_pawn_on_seventh_with_knight_pressure",
                                      ("The rook pins a pawn to the king on the seventh."
                                       " A knight also attacks that pawn.",),
                                      bindings=(("pawn", pawn),), lines=((move,),))
        # A lateral attack can also keep a friendly pawn protected on the file.
        file = chess.BB_FILES[chess.square_file(end)]
        if along & pawns and attacks & file & board.pieces_mask(chess.PAWN, us):
            for pawn in chess.scan_forward(along & pawns):
                if child.attackers_mask(us, pawn) & board.knights:
                    yield Explanation(move, "rook_joins_knight_against_pawn_covering_own_pawn",
                                      ("The rook joins the knight against a pawn on its rank"
                                       " while guarding a friendly pawn on its file.",),
                                      bindings=(("target", pawn),), lines=((move,),))


@rule(when=queenless_rooks)
def unpin_pawn_against_rook_and_knight(context):
    board = context.board
    us = board.turn
    king = board.king(us)
    for pawn in chess.scan_forward(board.pieces_mask(chess.PAWN, us) & chess.BB_KING_ATTACKS[king]):
        if not board.is_pinned(us, pawn):
            continue
        pressure = board.attackers_mask(not us, pawn)
        if not pressure & board.knights or not pressure & board.rooks:
            continue
        for move in context.query(moves_by(chess.KING, capture=False)):
            if not chess.BB_KING_ATTACKS[move.to_square] & chess.BB_SQUARES[pawn]:
                continue
            child = context.child(move)
            if child.is_pinned(us, pawn):
                continue
            for take in child.generate_legal_captures(from_mask=child.rooks, to_mask=chess.BB_SQUARES[pawn]):
                if not child.gives_check(take):
                    yield Explanation(move, "king_unpins_double_attacked_pawn_avoiding_rook_check",
                                      ("The king stays beside the pinned pawn attacked by rook and knight."
                                       " A rook capture there would no longer check.",),
                                      lines=((move, take),))


@rule(when=queenless_rooks)
def pawn_play(context):
    board = context.board
    us = board.turn
    for move in context.query(moves_by(chess.PAWN, capture=False)):
        if move.promotion or exchange_on(context.child(move), move.to_square)[0]:
            continue
        end = move.to_square
        attacks = chess.BB_PAWN_ATTACKS[us][end]
        if (attacks & board.pieces_mask(chess.KNIGHT, not us) & CENTER
                and board.attackers_mask(us, end) & board.kings):
            yield Explanation(move, "king_backed_pawn_chases_central_knight_with_rooks",
                              ("The pawn advances under king protection to drive a central knight away.",),
                              lines=((move,),))
        for pawn in chess.scan_forward(attacks & board.pieces_mask(chess.PAWN, us)):
            if (board.attackers_mask(not us, pawn) & board.rooks and not board.is_attacked_by(us, pawn)
                    and not exchange_on(context.child(move), pawn)[0]):
                yield Explanation(move, "pawn_defends_loose_pawn_against_rook",
                                  ("The advance covers a previously loose pawn under rook attack.",),
                                  bindings=(("pawn", pawn),), lines=((move,),))


@rule(when=queenless_rooks)
def knight_attacks(context):
    board = context.board
    us = board.turn
    enemy = board.occupied_co[not us]
    king = board.king(not us)
    for move in context.query(moves_by(chess.KNIGHT, capture=False)):
        end = move.to_square
        if exchange_on(context.child(move), end)[0]:
            continue
        attacks = chess.BB_KNIGHT_ATTACKS[end]
        pawns = attacks & board.pawns & enemy
        if (pawns & chess.BB_KING_ATTACKS[king] and chess.BB_SQUARES[end] & CENTER
                and board.attackers_mask(us, end) & board.pawns):
            yield Explanation(move, "knight_takes_covered_center_attacking_king_shelter",
                              ("The knight attacks a pawn beside the king from a pawn-supported central square.",),
                              lines=((move,),))
        if pawns and attacks & enemy & board.rooks and not context.captures_on_landing(move):
            yield Explanation(move, "knight_attacks_rook_and_pawn_without_trade",
                              ("The knight attacks a rook and a pawn at once."
                               " The opponent cannot trade it off immediately.",), lines=((move,),))


@rule(when=queenless_rooks)
def passer_and_rook(context):
    board = context.board
    us = board.turn
    step = 8 if us else -8
    rooks = board.pieces_mask(chess.ROOK, us)
    if not rooks:
        return
    for pawn in passed_pawns(board, us):
        file = chess.square_file(pawn)
        promotion = chess.square(file, 7 if us else 0)
        if board.occupied & (chess.between(pawn, promotion) | chess.BB_SQUARES[promotion]):
            continue
        seventh = promotion - step
        sixth = seventh - step
        for move in board.generate_legal_moves(from_mask=chess.BB_SQUARES[pawn], to_mask=chess.BB_FILES[file]):
            if move.promotion:
                continue
            child = context.child(move)
            if child.has_legal_en_passant() or exchange_on(child, move.to_square)[0]:
                continue
            left = chess.square_distance(move.to_square, promotion)
            if chess.square_distance(board.king(not us), promotion) > left:
                yield Explanation(move, "clear_passed_pawn_outpaces_king_with_rooks",
                                  ("After the advance the pawn has a clear file and the enemy king"
                                   " cannot reach the promotion square in time on foot.",),
                                  activation=(7 - left) / 6, policy_only=True, lines=((move,),))
            for rook in chess.scan_forward(rooks & chess.BB_PAWN_ATTACKS[us][sixth]):
                if not board.attacks_mask(rook) & chess.BB_SQUARES[seventh]:
                    continue
                yield Explanation(move, "passed_pawn_runs_to_seventh_beside_rook",
                                  ("The passed pawn has a clear path to the seventh."
                                   " On the sixth it guards a rook that covers its next step.",),
                                  bindings=(("rook", rook), ("seventh", seventh)), lines=((move,),))


@rule(when=queenless_rooks)
def rook_pressures_knight_from_pawn_cover(context):
    board = context.board
    us = board.turn
    knights = board.pieces_mask(chess.KNIGHT, not us)
    if not knights:
        return
    for move in context.query(moves_by(chess.ROOK, capture=False)):
        end = move.to_square
        pawns = board.attackers_mask(us, end) & board.pawns
        if not pawns or relative_rank(end, us) < 5:
            continue
        child = context.child(move)
        for knight in chess.scan_forward(child.attacks_mask(end) & knights):
            if child.attackers_mask(not us, knight) & child.kings and not exchange_on(child, end)[0]:
                yield Explanation(move, "advanced_rook_attacks_king_guarded_knight_from_pawn_cover",
                                  ("A pawn supports the rook deep in enemy territory,"
                                   " putting pressure on a knight beside its king.",),
                                  bindings=(("pawn", chess.lsb(pawns)), ("knight", knight)), lines=((move,),))


@rule(when=queenless_rooks)
def knight_regroups_after_pawn_chase(context):
    board = context.board
    us = board.turn
    pawns = board.pieces_mask(chess.PAWN, us)
    for rook in board.pieces(chess.ROOK, not us):
        targets = board.attacks_mask(rook) & pawns
        if targets.bit_count() < 2:
            continue
        for move in context.query(moves_by(chess.KNIGHT, capture=False)):
            if not board.attackers_mask(not us, move.from_square) & board.pawns:
                continue
            child = context.child(move)
            if exchange_on(child, move.to_square)[0]:
                continue
            ready = play(child, chess.Move.null())
            for jump in ready.generate_legal_moves(from_mask=chess.BB_SQUARES[move.to_square]):
                guarded = chess.BB_KNIGHT_ATTACKS[jump.to_square] & targets
                if guarded.bit_count() >= 2 and not exchange_on(play(ready, jump), jump.to_square)[0]:
                    yield Explanation(move, "chased_knight_regroups_to_cover_two_rook_targets",
                                      ("After escaping pawn attack the knight can jump to a safe post"
                                       " covering two pawns under attack by the same rook.",),
                                      bindings=(("rook", rook), ("via", jump.to_square)), lines=((move,),))


@rule(when=queenless_rooks)
def push_to_supported_wing(context):
    board = context.board
    us = board.turn
    for move in context.query(moves_by(chess.PAWN, capture=False)):
        end = move.to_square
        if (chess.square_file(end) not in (0, 7) or relative_rank(end, us) < 4
                or move.promotion or exchange_on(context.child(move), end)[0]):
            continue
        support = board.attackers_mask(us, end) & board.pawns
        if support and not board.is_attacked_by(not us, chess.lsb(support)):
            yield Explanation(move, "edge_pawn_advances_under_unchallenged_pawn_cover_with_rooks",
                              ("The edge pawn enters the enemy half with support from an unattacked pawn.",),
                              bindings=(("guard", chess.lsb(support)),), lines=((move,),))


@rule(when=queenless_rooks)
def king_covers_knight_approach(context):
    board = context.board
    us = board.turn
    knights = board.pieces_mask(chess.KNIGHT, not us)
    if not knights:
        return
    for move in context.query(moves_by(chess.KING, from_mask=chess.BB_BACKRANKS, capture=False)):
        if relative_rank(move.to_square, us) != 1:
            continue
        cover = chess.BB_KING_ATTACKS[move.to_square] & board.pieces_mask(chess.PAWN, us)
        if cover.bit_count() < 2:
            continue
        child = context.child(move)
        for pawn in chess.scan_forward(cover):
            posts = CENTER & chess.BB_KNIGHT_ATTACKS[pawn]
            for jump in child.generate_legal_moves(from_mask=knights, to_mask=posts):
                if child.attackers_mask(not us, jump.to_square) & board.pawns and not exchange_on(
                        play(child, jump), jump.to_square)[0]:
                    yield Explanation(move, "king_joins_pawn_shelter_before_knight_reaches_center",
                                      ("The king steps up alongside several pawns."
                                       " A knight can attack one of them from a pawn-supported central square.",),
                                      bindings=(("pawn", pawn),), lines=((move, jump),))
