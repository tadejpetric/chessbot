"""Queen pressure."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import CENTER, moves_by, queen_targets_pawn_in_front_of_corner_rook
from ..registry import rule


@rule(moves=moves_by(chess.QUEEN, capture=False))
def queen_adds_pressure_to_screened_bishop(context, moves):
    board = context.board
    color = board.turn
    queens = board.pieces_mask(chess.QUEEN, color)
    bishops = board.pieces_mask(chess.BISHOP, color)
    knights = board.pieces_mask(chess.KNIGHT, not color)
    enemy_bishops = board.pieces_mask(chess.BISHOP, not color)
    if not queens or not bishops or not knights or not enemy_bishops:
        return
    for move in moves:
        child = context.child(move)
        queen_attacks = child.attacks_mask(move.to_square)
        if not (queen_attacks & knights and queen_attacks & enemy_bishops):
            continue
        if context.captures_on_landing(move):
            continue
        for bishop in chess.scan_forward(bishops):
            attacked_knights = child.attacks_mask(bishop) & queen_attacks & knights
            for target in chess.scan_forward(queen_attacks & enemy_bishops):
                screen = chess.between(bishop, target) & child.occupied
                if screen.bit_count() == 1 and screen & attacked_knights:
                    knight = chess.lsb(screen)
                    yield Explanation(
                        move, "queen_adds_pressure_to_screened_bishop",
                        ("The queen attacks both the knight already under bishop attack and the bishop it screens.",),
                        bindings=(("queen", move.to_square), ("knight", knight),
                                  ("target_bishop", target), ("attacking_bishop", bishop)),
                        lines=((move,),),
                    )
                    # Keep the option of a rook trade while adding pressure.
                    for rook in child.pieces(chess.ROOK, not color):
                        file = chess.BB_FILES[chess.square_file(rook)]
                        for trade in child.generate_legal_captures(from_mask=chess.BB_SQUARES[rook],
                                                                  to_mask=child.rooks & file):
                            after = play(child, trade)
                            for back in after.generate_legal_captures(from_mask=after.rooks,
                                                                     to_mask=chess.BB_SQUARES[trade.to_square]):
                                yield Explanation(move, "queen_attacks_screened_minors_preserving_rook_trade",
                                                  ("The queen attacks both minors while a rook can replace its partner on the contested file.",),
                                                  lines=((move, trade, back),))


@rule(moves=moves_by(chess.QUEEN, capture=False))
def queen_attacks_knight_and_its_edge_pawn(context, moves):
    board = context.board
    color = board.turn
    queens = board.pieces_mask(chess.QUEEN, color)
    knights = board.pieces_mask(chess.KNIGHT, not color)
    pawns = board.pieces_mask(chess.PAWN, not color) & (chess.BB_FILE_A | chess.BB_FILE_H)
    bishops = board.pieces_mask(chess.BISHOP, color)
    if not queens or not knights or not pawns or not bishops:
        return
    pressured_knights = chess.SquareSet(knight for knight in chess.scan_forward(knights)
                                        if board.attackers_mask(color, knight) & bishops)
    if not pressured_knights:
        return
    for move in moves:
        child = context.child(move)
        attacks = child.attacks_mask(move.to_square)
        if not (pressured_knights & attacks and attacks & pawns):
            continue
        if context.captures_on_landing(move):
            continue
        for knight in pressured_knights & attacks:
            threatened_pawns = chess.BB_KNIGHT_ATTACKS[knight] & attacks & pawns
            for pawn in chess.scan_forward(threatened_pawns):
                yield Explanation(
                    move, "queen_attacks_knight_and_its_edge_pawn",
                    ("The queen joins bishop pressure against a knight and attacks the edge pawn it guards.",),
                    bindings=(("queen", move.to_square), ("knight", knight), ("pawn", pawn)),
                    lines=((move,),),
                )


@rule()
def queen_develops_against_pawn_and_corner_rook(context):
    board = context.board
    color = board.turn
    home = chess.BB_RANK_1 if color else chess.BB_RANK_8
    queens = board.pieces_mask(chess.QUEEN, color) & home
    central_pawns = board.pieces_mask(chess.PAWN, not color) & (chess.BB_FILE_D | chess.BB_FILE_E)
    if not queens or not central_pawns or any(board.is_pinned(color, knight)
                                             for knight in board.pieces(chess.KNIGHT, color)):
        return
    for move in board.generate_legal_moves(from_mask=queens):
        if board.is_capture(move):
            continue
        child = context.child(move)
        if not child.attacks_mask(move.to_square) & central_pawns:
            continue
        for pawn in queen_targets_pawn_in_front_of_corner_rook(child, move.to_square, color):
            if child.attackers_mask(not color, pawn):
                continue
            if not context.captures_on_landing(move):
                yield Explanation(
                    move, "queen_develops_against_pawn_and_corner_rook",
                    ("The queen attacks an undefended pawn that stands next to a corner rook.",
                     "The move also puts pressure on a central pawn."),
                    bindings=(("queen", move.to_square), ("target_pawn", pawn)),
                    lines=((move,),),
                )


@rule()
def queen_attacks_center_and_king_shelter_pawns(context):
    board = context.board
    color = board.turn
    king = board.king(not color)
    if king is None or not board.pieces_mask(chess.ROOK, not color) & chess.BB_CORNERS:
        return
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    shelter = chess.BB_KING_ATTACKS[king] & enemy_pawns & chess.BB_FILES[chess.square_file(king)]
    center = CENTER & enemy_pawns
    own_home = chess.BB_RANK_1 if color else chess.BB_RANK_8
    enemy_home = chess.BB_RANK_8 if color else chess.BB_RANK_1
    if not shelter or not center or not board.pieces_mask(chess.QUEEN, not color) & enemy_home:
        return
    for move in board.generate_legal_moves(from_mask=board.pieces_mask(chess.QUEEN, color) & own_home):
        if board.is_capture(move):
            continue
        child = context.child(move)
        attacks = child.attacks_mask(move.to_square)
        if (attacks & shelter and attacks & center
                and not context.captures_on_landing(move)):
            yield Explanation(
                move, "queen_attacks_center_and_king_shelter_pawns",
                ("The queen attacks both a central pawn and the pawn in front of the opposing king.",),
                bindings=(("central_pawn", chess.lsb(attacks & center)), ("shelter_pawn", chess.lsb(shelter))),
                lines=((move,),),
            )


@rule()
def knight_screens_queen_attack_under_pawn_cover(context):
    board = context.board
    color = board.turn
    queens = board.pieces_mask(chess.QUEEN, not color)
    pawns = board.pieces_mask(chess.PAWN, color)
    knights = board.pieces_mask(chess.KNIGHT, color)
    center_pawns = pawns & (chess.BB_FILE_D | chess.BB_FILE_E)
    if not all((knights, queens, center_pawns)):
        return
    for queen in chess.scan_forward(queens):
        if not board.attacks_mask(queen) & center_pawns:
            continue
        for pawn in queen_targets_pawn_in_front_of_corner_rook(board, queen, not color):
            if board.attackers_mask(color, pawn):
                continue
            between = chess.between(queen, pawn)
            for move in board.generate_legal_moves(from_mask=knights, to_mask=between):
                child = context.child(move)
                take = chess.Move(queen, move.to_square)
                if take not in child.legal_moves:
                    continue
                replies = tuple(play(child, take).generate_legal_captures(
                    from_mask=pawns, to_mask=chess.BB_SQUARES[move.to_square]))
                if len(replies) >= 2:
                    yield Explanation(
                        move, "knight_screens_queen_attack_under_pawn_cover",
                        ("The knight screens the attacked pawn. Either neighboring pawn can recapture if the queen takes.",),
                        bindings=(("knight", move.to_square), ("screened_pawn", pawn), ("opposing_queen", queen)),
                        lines=tuple((move, take, reply) for reply in replies),
                    )


@rule()
def queen_switches_to_attack_shelter_and_guard_advanced_pawn(context):
    board = context.board
    color = board.turn
    advanced_rank = chess.BB_RANK_5 if color else chess.BB_RANK_4
    pawns = board.pieces_mask(chess.PAWN, color) & advanced_rank & (chess.BB_FILE_D | chess.BB_FILE_E)
    if not pawns:
        return
    for queen in board.pieces(chess.QUEEN, color):
        rank = chess.BB_RANKS[chess.square_rank(queen)]
        for move in board.generate_legal_moves(from_mask=chess.BB_SQUARES[queen], to_mask=rank):
            if board.is_capture(move):
                continue
            child = context.child(move)
            support = child.attacks_mask(move.to_square) & pawns
            if not support or context.captures_on_landing(move):
                continue
            for pawn in queen_targets_pawn_in_front_of_corner_rook(child, move.to_square, color):
                if not child.attackers_mask(not color, pawn):
                    yield Explanation(
                        move, "queen_switches_to_attack_shelter_and_guard_advanced_pawn",
                        ("The queen switches files to attack an undefended pawn beside the corner rook.",
                         "The queen also backs its advanced central pawn."),
                        bindings=(("queen", move.to_square), ("target_pawn", pawn),
                                  ("friendly_pawn", chess.lsb(support))),
                        lines=((move,),),
                    )


@rule(moves=moves_by(chess.QUEEN, capture=False))
def queen_pairs_with_rook_against_knight_and_guards_bishop(context, moves):
    board = context.board
    color = board.turn
    rooks = board.pieces_mask(chess.ROOK, color)
    bishops = board.pieces_mask(chess.BISHOP, color)
    enemy_rooks = board.pieces_mask(chess.ROOK, not color)
    enemy_knights = board.pieces_mask(chess.KNIGHT, not color)
    if not all((rooks, bishops, enemy_rooks, enemy_knights)):
        return
    exposed = chess.SquareSet(bishop for bishop in chess.scan_forward(bishops)
                              if board.attackers_mask(not color, bishop) & enemy_rooks)
    if not exposed:
        return
    for move in moves:
        square = move.to_square
        file = chess.BB_FILES[chess.square_file(square)]
        child = context.child(move)
        guarded = child.attacks(square) & exposed
        supporting = child.attackers_mask(color, square) & rooks & file
        knights = child.attacks_mask(square) & enemy_knights & file
        if not (guarded and supporting and knights):
            continue
        if not any(child.generate_legal_captures(to_mask=chess.BB_SQUARES[square])):
            yield Explanation(
                move, "queen_pairs_with_rook_against_knight_and_guards_bishop",
                ("The queen attacks the knight along a file backed by a rook and keeps the threatened bishop covered.",),
                bindings=(("queen", square), ("target_knight", chess.lsb(knights)),
                          ("backing_rook", chess.lsb(supporting)), ("covered_bishop", min(guarded))),
                lines=((move,),),
            )


@rule()
def queen_backs_bishop_development_against_queen(context):
    board = context.board
    color = board.turn
    home_rank = chess.BB_RANK_1 if color else chess.BB_RANK_8
    bishops = board.pieces_mask(chess.BISHOP, color) & home_rank
    queens = board.pieces_mask(chess.QUEEN, color)
    enemy_queens = board.pieces_mask(chess.QUEEN, not color)
    if not all((bishops, queens, enemy_queens)):
        return
    for move in board.generate_legal_moves(from_mask=bishops):
        if board.is_capture(move):
            continue
        square = chess.BB_SQUARES[move.to_square]
        child = context.child(move)
        threatened = child.attacks_mask(move.to_square) & enemy_queens
        if not threatened or any(child.generate_legal_captures(to_mask=queens)):
            continue
        for take in child.generate_legal_captures(from_mask=threatened, to_mask=square):
            reply = next(play(child, take).generate_legal_captures(from_mask=queens, to_mask=square), None)
            if reply:
                yield Explanation(
                    move, "queen_backs_bishop_development_against_queen",
                    ("The bishop develops with an attack on the opposing queen.",
                     "Its own queen can recapture if the opposing queen takes."),
                    bindings=(("bishop", move.to_square), ("opposing_queen", take.from_square),
                              ("covering_queen", reply.from_square)),
                    lines=((move, take, reply),),
                )
