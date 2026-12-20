"""Bishop development."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import CENTER, double_pawn_advances, queen_targets_pawn_in_front_of_corner_rook
from ..registry import rule


@rule()
def bishop_develops_in_front_of_king_to_clear_castling(context):
    board = context.board
    color = board.turn
    if not board.has_kingside_castling_rights(color) or board.is_check():
        return
    home = 0 if color else 7
    origin = chess.square(5, home)
    destination = chess.square(4, 1 if color else 6)
    if board.piece_at(origin) != chess.Piece(chess.BISHOP, color):
        return
    move = chess.Move(origin, destination)
    if not board.is_legal(move) or board.is_capture(move):
        return
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    if any(chess.BB_SQUARES[square] & CENTER and board.attackers_mask(not color, square) & enemy_pawns
           for square in context.query(double_pawn_advances)):
        return
    child = context.child(move)
    if child.is_check() or any(child.generate_legal_captures(to_mask=chess.BB_SQUARES[destination])):
        return
    ready = play(child, chess.Move.null())
    if any(ready.is_kingside_castling(castle) for castle in ready.generate_castling_moves()):
        yield Explanation(
            move, "bishop_develops_in_front_of_king_to_clear_castling",
            ("The bishop develops directly in front of the king and makes short castling available.",),
            bindings=(("bishop", destination),),
            lines=((move,),),
        )


@rule()
def bishop_develops_against_center_pressure(context):
    board = context.board
    color = board.turn
    home_rank = chess.BB_RANK_1 if color else chess.BB_RANK_8
    bishops = board.pieces_mask(chess.BISHOP, color) & home_rank
    central_pawns = board.pieces_mask(chess.PAWN, color) & CENTER
    pressing_knights = chess.SquareSet(knight for knight in board.pieces(chess.KNIGHT, not color)
                                      if chess.BB_KNIGHT_ATTACKS[knight] & central_pawns)
    king = board.king(not color)
    if not pressing_knights:
        return
    for move in board.generate_legal_moves(from_mask=bishops):
        if board.is_capture(move):
            continue
        child = context.child(move)
        new_attacks = child.attacks(move.to_square) - board.attacks(move.from_square)
        for knight in new_attacks & pressing_knights:
            facts = ("The bishop leaves its back rank and attacks a knight that threatens a friendly central pawn.",)
            if (king is not None and child.is_pinned(not color, knight)
                    and chess.between(move.to_square, king) & chess.BB_SQUARES[knight]):
                facts += ("The knight is pinned to its king.",)
            yield Explanation(
                move, "bishop_develops_against_center_pressure", facts,
                bindings=(("bishop", move.to_square), ("knight", knight),
                          ("central_pawn", chess.lsb(chess.BB_KNIGHT_ATTACKS[knight] & central_pawns))),
                lines=((move,),),
            )


@rule()
def flank_pawn_prepares_bishop(context):
    board = context.board
    color = board.turn
    home_rank = 0 if color else 7
    pawn_rank = 1 if color else 6
    step = 8 if color else -8
    pawns = board.pieces_mask(chess.PAWN, color)
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    for file in (1, 6):
        inward = 1 if file == 1 else -1
        bishop = chess.square(file + inward, home_rank)
        if board.piece_at(bishop) != chess.Piece(chess.BISHOP, color):
            continue
        source = chess.square(file, pawn_rank)
        move = chess.Move(source, source + step)
        if not (pawns & chess.BB_SQUARES[source] and board.is_legal(move) and not board.is_capture(move)):
            continue
        inside_files = sum(chess.BB_FILES[file + inward * distance] for distance in range(2, 5))
        if not board.attacks_mask(bishop) & pawns & inside_files:
            continue
        child = context.child(move)
        landing = move.to_square
        covered = chess.BB_PAWN_ATTACKS[color][landing] & chess.BB_FILES[file + inward]
        enemy_home = 7 - home_rank
        enemy_king_castled = child.king(not color) in (
            chess.square(6, enemy_home), chess.square(2, enemy_home),
        ) and not child.has_castling_rights(not color)
        flank_captures = child.generate_legal_captures(
            from_mask=enemy_pawns, to_mask=covered & pawns if enemy_king_castled else chess.BB_EMPTY,
        )
        for take in flank_captures:
            # When their matching flank pawn has already advanced, it
            # supports the break against our center before the exchange.
            break_square = take.to_square + step
            if (board.attackers_mask(not color, break_square) & enemy_pawns
                    & chess.BB_FILES[file]):
                continue
            recapture = chess.Move(landing, take.to_square)
            if play(child, take).is_legal(recapture):
                yield Explanation(
                    move, "flank_pawn_opens_bishop_and_backs_exchange",
                    ("The pawn opens a diagonal for the bishop and can recapture on the adjacent pawn's square.",
                     "The opposing king is already in its castled position."),
                    bindings=(("bishop", bishop), ("covered_pawn", take.to_square)),
                    lines=((move, take, recapture),),
                )
        edge = chess.square(file - inward, pawn_rank)
        break_source = chess.square(file + inward, pawn_rank)
        break_move = chess.Move(break_source, break_source + 2 * step)
        if (pawns & chess.BB_SQUARES[edge] and pawns & chess.BB_SQUARES[break_source]
                and board.is_legal(break_move) and not any(board.generate_castling_moves())):
            for square in chess.scan_forward(covered):
                attackers = child.attackers(not color, square) & chess.SquareSet(enemy_pawns)
                if any(child.attackers_mask(not color, pawn) & enemy_pawns for pawn in attackers):
                    yield Explanation(
                        move, "flank_pawn_opens_bishop_and_covers_break",
                        ("The edge pawn backs the opening advance, which also guards the adjacent pawn's double step.",),
                        bindings=(("bishop", bishop), ("break_square", square)),
                        lines=((move,), (break_move,)),
                    )


@rule()
def bishop_develops_behind_flank_pawn(context):
    board = context.board
    color = board.turn
    home_rank = chess.BB_RANK_1 if color else chess.BB_RANK_8
    pawn_rank = chess.BB_RANK_2 if color else chess.BB_RANK_7
    flank_files = chess.BB_FILE_B | chess.BB_FILE_G
    bishops = board.pieces_mask(chess.BISHOP, color) & home_rank
    pawns = board.pieces_mask(chess.PAWN, color)
    forward = 8 if color else -8
    enemy_home = chess.BB_RANK_8 if color else chess.BB_RANK_1
    enemy_king = board.king(not color)
    king_pawn = None
    if enemy_king is not None and chess.BB_SQUARES[enemy_king] & enemy_home:
        shield_square = enemy_king - forward
        if board.piece_at(shield_square) == chess.Piece(chess.PAWN, not color):
            king_pawn = shield_square
    for move in board.generate_legal_moves(from_mask=bishops, to_mask=pawn_rank & flank_files):
        if board.is_capture(move):
            continue
        landing = move.to_square
        shield = landing + forward
        if chess.BB_SQUARES[shield] & pawns and board.attackers_mask(color, shield) & pawns:
            yield Explanation(
                move, "bishop_develops_behind_flank_pawn",
                ("The bishop develops behind an advanced flank pawn that another pawn protects.",),
                bindings=(("bishop", landing), ("flank_pawn", shield)),
                lines=((move,),),
            )
            if (king_pawn is not None
                    and abs(chess.square_file(king_pawn) - chess.square_file(landing))
                    == abs(chess.square_rank(king_pawn) - chess.square_rank(landing))):
                yield Explanation(
                    move, "developing_bishop_diagonal_reaches_king_shelter",
                    ("The bishop's diagonal points toward the pawn in front of the opposing king.",),
                    bindings=(("bishop", landing), ("king_pawn", king_pawn)),
                    lines=((move,),),
                )


@rule()
def bishop_develops_on_flank_to_offer_exchange(context):
    board = context.board
    color = board.turn
    home_rank = chess.BB_RANK_1 if color else chess.BB_RANK_8
    bishops = board.pieces_mask(chess.BISHOP, color) & home_rank
    knights = board.pieces_mask(chess.KNIGHT, color)
    enemy_bishops = board.pieces_mask(chess.BISHOP, not color)
    edge = chess.BB_FILE_A | chess.BB_FILE_H
    pawns = board.pieces_mask(chess.PAWN, color)
    if not bishops or not knights or not enemy_bishops:
        return
    for move in board.generate_legal_moves(from_mask=bishops, to_mask=edge):
        # The bishop is constrained by its own central pawn chain.
        blockers = board.attacks_mask(move.from_square) & pawns
        if not any(board.attackers_mask(color, pawn) & blockers for pawn in chess.scan_forward(pawns & CENTER)):
            continue
        if board.is_capture(move):
            continue
        square = chess.BB_SQUARES[move.to_square]
        child = context.child(move)
        for take in child.generate_legal_captures(from_mask=enemy_bishops, to_mask=square):
            reply = next(play(child, take).generate_legal_captures(from_mask=knights, to_mask=square), None)
            if reply:
                yield Explanation(
                    move, "bishop_develops_on_flank_to_offer_exchange",
                    ("A bishop blocked by its own center pawn chain offers a trade with a knight recapture.",),
                    bindings=(("bishop", move.to_square), ("opposing_bishop", take.from_square),
                              ("covering_knight", reply.from_square)),
                    lines=((move, take, reply),),
                )


@rule()
def bishop_checks_to_induce_flank_pawn_block(context):
    board = context.board
    color = board.turn
    home = chess.BB_RANK_1 if color else chess.BB_RANK_8
    enemy_home = chess.BB_RANK_7 if color else chess.BB_RANK_2
    bishops = board.pieces_mask(chess.BISHOP, color) & home
    queens = board.pieces_mask(chess.QUEEN, color)
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    knights = board.pieces_mask(chess.KNIGHT, not color)
    queen_pressures_shelter = any(board.attackers_mask(not color, pawn) & knights
                                 for queen in chess.scan_forward(queens)
                                 for pawn in queen_targets_pawn_in_front_of_corner_rook(board, queen, color))
    if not bishops or not queen_pressures_shelter:
        return
    forward = -8 if color else 8
    for move in board.generate_legal_moves(from_mask=bishops):
        if move not in context.checking_moves or board.is_capture(move):
            continue
        child = context.child(move)
        if context.captures_on_landing(move):
            continue
        for block in child.generate_legal_moves(from_mask=enemy_pawns & enemy_home):
            square = block.to_square
            if square - block.from_square != forward:
                continue
            blocked = play(child, block)
            if blocked.attackers_mask(not color, square) & enemy_pawns:
                continue
            for retreat in blocked.generate_legal_moves(from_mask=chess.BB_SQUARES[move.to_square]):
                after = play(blocked, retreat)
                if after.attacks_mask(retreat.to_square) & knights:
                    yield Explanation(
                        move, "bishop_checks_to_induce_flank_pawn_block",
                        ("The bishop checks while the queen pressures the shelter.",
                         "If the flank pawn blocks, it gives up its double advance and the bishop can retreat to attack a knight."),
                        bindings=(("bishop", move.to_square), ("blocking_pawn", square)),
                        lines=((move, block, retreat),),
                    )
                    break
