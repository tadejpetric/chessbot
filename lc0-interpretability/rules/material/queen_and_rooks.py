"""Queen evasions, rook lifts and pressure on shelter pawns."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import in_check, moves_by
from ..registry import rule


@rule(moves=moves_by(chess.QUEEN, capture=False))
def queen_leaves_rook_attack(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        start, end = move.from_square, move.to_square
        if not board.attackers_mask(not us, start) & board.rooks or context.captures_on_landing(move):
            continue
        if board.attackers_mask(us, end) & board.bishops:
            yield Explanation(move, "queen_evades_rook_under_bishop_cover",
                              ("The queen escapes a rook attack to a bishop-defended square.",),
                              lines=((move,),))
        file = chess.BB_FILES[chess.square_file(start)]
        attacked = board.pieces_mask(chess.PAWN, us) & file
        for pawn in chess.scan_forward(context.child(move).attacks_mask(end) & attacked):
            if chess.square_rank(pawn) == chess.square_rank(end) and board.attackers_mask(not us, pawn) & board.bishops:
                yield Explanation(move, "queen_leaves_rook_file_guarding_pawn",
                                  ("The queen leaves the rook's file and covers a pawn attacked by a bishop.",),
                                  bindings=(("pawn", pawn),))


@rule(moves=moves_by(chess.ROOK, capture=False))
def rook_on_open_file(context, moves):
    board = context.board
    us = board.turn
    home = chess.BB_RANK_1 if us else chess.BB_RANK_8
    seventh = chess.BB_RANK_7 if us else chess.BB_RANK_2
    for move in moves:
        start, end = move.from_square, move.to_square
        file = chess.BB_FILES[chess.square_file(end)]
        child = context.child(move)
        if (chess.BB_SQUARES[start] & chess.BB_CORNERS and chess.BB_SQUARES[end] & home
                and file & (chess.BB_FILE_D | chess.BB_FILE_E) and not board.occupied & file):
            other = board.pieces_mask(chess.ROOK, us) & ~home
            if other and board.attackers_mask(us, end) & board.queens:
                yield Explanation(move, "corner_rook_joins_active_rook_on_open_center",
                                  ("A corner rook occupies an empty central file while the other rook is already active.",),
                                  lines=((move,),))
        if chess.BB_SQUARES[end] & seventh and not context.captures_on_landing(move):
            targets = child.attacks_mask(end) & board.pieces_mask(chess.PAWN, not us) & seventh
            if chess.popcount(targets) >= 2:
                yield Explanation(move, "rook_invades_seventh_attacking_two_pawns",
                                  ("The rook invades the seventh between two enemy pawns.",),
                                  bindings=(("left", chess.lsb(targets)), ("right", chess.msb(targets))))
        if (child.attacks_mask(end) & board.pieces_mask(chess.QUEEN, not us)
                and child.attackers_mask(us, end) & board.rooks & (chess.BB_FILE_D | chess.BB_FILE_E) & ~file):
            yield Explanation(move, "rook_attacks_queen_with_lateral_rook_cover",
                              ("A rook attacks the queen with lateral support from the other rook.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.ROOK, capture=False))
def rook_guards_battery_target(context, moves):
    board = context.board
    us = board.turn
    home = chess.BB_RANK_1 if us else chess.BB_RANK_8
    shelter = board.pieces_mask(chess.PAWN, us) & chess.BB_KING_ATTACKS[board.king(us)]
    for pawn in chess.scan_forward(shelter):
        for bishop in chess.scan_forward(board.attackers_mask(not us, pawn) & board.bishops):
            if not board.attackers_mask(not us, bishop) & board.queens:
                continue
            for move in moves:
                end = move.to_square
                if (chess.BB_SQUARES[move.from_square] & home and chess.square_rank(end) == chess.square_rank(pawn)
                        and context.child(move).attacks_mask(end) & chess.BB_SQUARES[pawn]):
                    yield Explanation(move, "rook_guards_shelter_against_bishop_battery",
                                      ("A rook defends a shelter pawn laterally against a queen-backed bishop.",),
                                      bindings=(("pawn", pawn), ("bishop", bishop)))


@rule(moves=moves_by(chess.QUEEN, capture=False, check=True))
def pawn_supported_queen_file_check(context, moves):
    board = context.board
    us = board.turn
    king = board.king(not us)
    for move in moves:
        end = move.to_square
        if (chess.square_file(end) == chess.square_file(king) and board.attackers_mask(us, end) & board.pawns
                and not context.captures_on_landing(move)):
            yield Explanation(move, "pawn_supported_queen_file_check",
                              ("The queen checks along the king's file from a pawn-supported square.",),
                              lines=((move,),))


@rule(when=in_check)
def block_attacking_queen(context):
    board = context.board
    checker = board.queens & board.checkers_mask()
    if not checker:
        return
    for piece in (chess.ROOK, chess.BISHOP):
        for move in context.query(moves_by(piece, capture=False)):
            if context.child(move).attacks_mask(move.to_square) & checker:
                name = chess.piece_name(piece)
                yield Explanation(move, f"{name}_blocks_check_attacking_queen",
                                  (f"The {name} blocks a check and attacks the checking queen.",),
                                  lines=((move,),))


@rule(moves=moves_by(chess.ROOK, capture=False, from_mask=chess.BB_CORNERS))
def rook_contests_file_preserving_king_guard(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        file = chess.BB_FILES[chess.square_file(end)]
        if not context.child(move).attacks_mask(end) & board.pieces_mask(chess.ROOK, not us) & file:
            continue
        for other in context.moves_by_piece[chess.ROOK]:
            if other.to_square != end or other == move:
                continue
            if chess.square_distance(other.from_square, board.king(us)) > 2:
                continue
            guarded = board.attacks_mask(other.from_square)
            pawns = guarded & board.pieces_mask(chess.PAWN, us)
            if (guarded & board.pieces_mask(chess.BISHOP, not us)
                    or any(board.attackers_mask(not us, pawn) & board.bishops for pawn in chess.scan_forward(pawns))):
                yield Explanation(move, "corner_rook_contests_file_preserving_king_guard",
                                  ("The corner rook contests a file, keeping the other rook near the king.",),
                                  lines=((move,), (other,)))


@rule(moves=moves_by(chess.QUEEN, capture=False, to_mask=chess.BB_BACKRANKS))
def queen_backs_rook_lift(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        file = chess.BB_FILES[chess.square_file(move.to_square)]
        if file & board.pawns:
            continue
        front = context.child(move).attacks_mask(move.to_square) & board.pieces_mask(chess.ROOK, us) & file
        for rook in chess.scan_forward(front):
            if board.attackers_mask(us, rook) & board.rooks:
                yield Explanation(move, "queen_backs_laterally_guarded_rook",
                                  ("The queen backs a rook on an open file while the second rook guards it across the rank.",),
                                  bindings=(("rook", rook),))


@rule(moves=moves_by(chess.BISHOP, target=chess.PAWN))
def bishop_takes_shelter_with_heavy_support(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        support = board.attackers_mask(us, move.to_square)
        backing = board.attackers_mask(us, move.from_square) & board.queens
        if support & board.rooks and backing and chess.square_distance(move.to_square, board.king(not us)) <= 2:
            child = context.child(move)
            if (child.attackers_mask(us, move.to_square) & board.queens
                    and chess.BB_SQUARES[board.king(not us)] & chess.BB_CORNERS):
                yield Explanation(move, "bishop_takes_near_king_with_queen_and_rook",
                                  ("The bishop captures near the king with queen and rook support.",),
                                  lines=((move,),))


@rule(moves=moves_by(chess.BISHOP, capture=False))
def bishop_blocks_rook_pressure(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        if not board.attackers_mask(us, end) & board.queens:
            continue
        for rook in chess.scan_forward(board.attackers_mask(not us, end) & board.rooks):
            pawns = board.attacks_mask(rook) & board.pieces_mask(chess.PAWN, us)
            for pawn in chess.scan_forward(pawns):
                if chess.between(rook, pawn) & chess.BB_SQUARES[end]:
                    yield Explanation(move, "bishop_screens_pawn_against_rook",
                                      ("A queen-supported bishop steps between an enemy rook and a friendly pawn.",),
                                      bindings=(("rook", rook), ("pawn", pawn)))


@rule(moves=moves_by(chess.ROOK, target=chess.PAWN))
def rook_pawn_raids(context, moves):
    board = context.board
    us = board.turn
    seventh = chess.BB_RANK_7 if us else chess.BB_RANK_2
    for move in moves:
        end = move.to_square
        if context.captures_on_landing(move):
            continue
        child = context.child(move)
        targets = child.attacks_mask(end)
        pawns = targets & board.pieces_mask(chess.PAWN, not us) & seventh
        if chess.BB_SQUARES[end] & seventh and pawns.bit_count() >= 2:
            yield Explanation(move, "rook_wins_pawn_attacking_two_more_on_seventh",
                              ("The rook wins a pawn on the seventh rank between two more enemy pawns.",),
                              bindings=(("left", chess.lsb(pawns)), ("right", chess.msb(pawns))), lines=((move,),))
        file = chess.BB_FILES[chess.square_file(end)]
        for pawn in chess.scan_forward(targets & board.pieces_mask(chess.PAWN, us) & file):
            if board.attackers_mask(not us, pawn) & board.queens and not board.attackers_mask(us, pawn) & board.rooks:
                yield Explanation(move, "rook_wins_pawn_covering_own_pawn_against_queen",
                                  ("A rook capture wins a pawn and adds a defender to a pawn targeted by the queen.",),
                                  bindings=(("pawn", pawn),), lines=((move,),))


@rule(moves=moves_by(chess.QUEEN, capture=False))
def queen_attack_on_back_rank_rook_and_pawns(context, moves):
    board = context.board
    us = board.turn
    rooks = board.pieces_mask(chess.ROOK, not us) & chess.BB_BACKRANKS
    if not rooks:
        return
    for move in moves:
        end = move.to_square
        targets = context.child(move).attacks_mask(end)
        pawns = targets & board.pieces_mask(chess.PAWN, not us)
        if (targets & rooks and pawns.bit_count() >= 3 and not context.captures_on_landing(move)
                and targets & board.pieces_mask(chess.PAWN, us) & chess.BB_KING_ATTACKS[board.king(us)]):
            yield Explanation(move, "queen_attacks_back_rank_rook_and_three_pawns_covering_shelter",
                              ("The queen attacks a back-rank rook and three pawns, also covering its king's shelter.",),
                              bindings=(("rook", chess.lsb(targets & rooks)),), lines=((move,),))


@rule(moves=moves_by(chess.ROOK, from_mask=chess.BB_BACKRANKS, to_mask=chess.BB_BACKRANKS, capture=False))
def rook_escapes_queen_pressing_seventh(context, moves):
    board = context.board
    us = board.turn
    seventh = chess.BB_RANK_7 if us else chess.BB_RANK_2
    active = board.pieces_mask(chess.ROOK, us) & seventh
    if not active:
        return
    for move in moves:
        if not board.attackers_mask(not us, move.from_square) & board.queens or context.captures_on_landing(move):
            continue
        targets = context.child(move).attacks_mask(move.to_square)
        for pawn in chess.scan_forward(targets & seventh & board.pieces_mask(chess.PAWN, not us)):
            if board.attackers_mask(us, pawn) & active:
                yield Explanation(move, "rook_escapes_queen_adding_second_attack_on_seventh_rank_pawn",
                                  ("The rook evades the queen by joining the other rook against a seventh-rank pawn.",),
                                  bindings=(("pawn", pawn),), lines=((move,),))


@rule(moves=moves_by(chess.ROOK, capture=False))
def rook_attacks_queen_with_diagonal_support(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        child = context.child(move)
        guards = child.attackers_mask(us, end) & board.queens & chess.BB_DIAG_ATTACKS[end][0]
        shelter = chess.BB_KING_ATTACKS[board.king(not us)] & board.pieces_mask(chess.PAWN, not us)
        if not guards:
            continue
        for take in context.captures_on_landing(move):
            if board.piece_type_at(take.from_square) != chess.QUEEN:
                continue
            if not child.attacks_mask(end) & chess.BB_SQUARES[take.from_square]:
                continue
            after = play(child, take)
            for back in after.generate_legal_captures(from_mask=guards, to_mask=chess.BB_SQUARES[end]):
                if not any(play(after, back).generate_legal_captures(to_mask=chess.BB_SQUARES[end])):
                    between = any(chess.between(end, pawn) & chess.BB_SQUARES[take.from_square]
                                  for pawn in chess.scan_forward(shelter & chess.BB_FILES[chess.square_file(end)]))
                    if not between:
                        yield Explanation(move, "rook_chases_queen_with_diagonal_queen_recapture",
                                          ("The rook attacks the queen under diagonal cover from its own queen."
                                           " An exchange on that square leaves the recapturing queen safe.",),
                                          lines=((move, take, back),))
                        continue
                    yield Explanation(move, "rook_attacks_queen_with_safe_diagonal_queen_recapture",
                                      ("The rook attacks the queen in front of a shelter pawn. Its queen backs it diagonally"
                                       " and can recapture safely.",), lines=((move, take, back),))


@rule(moves=moves_by(chess.QUEEN, target=chess.PAWN))
def queen_escapes_rook_and_takes_pawn(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        start, end = move.from_square, move.to_square
        if not board.attackers_mask(not us, start) & board.rooks or context.captures_on_landing(move):
            continue
        targets = context.child(move).attacks_mask(end)
        if targets & board.pieces_mask(chess.PAWN, not us) and targets & board.pieces_mask(chess.ROOK, us):
            yield Explanation(move, "queen_escapes_rook_winning_pawn_and_covering_own_rook",
                              ("The queen escapes a rook by taking a pawn, attacking a second pawn"
                               " and guarding a friendly rook.",), lines=((move,),))
