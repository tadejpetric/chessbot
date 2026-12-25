"""Center support."""

import chess

from ..core import Context, Explanation
from ..geometry import exchange_on, play
from ..queries import CENTER, knight_bishop_retreat_lines, moves_by
from ..registry import rule


@rule(moves=moves_by(chess.PAWN))
def pawn_challenges_piece_in_own_center(context, moves):
    board = context.board
    color = board.turn
    home_rank = chess.BB_RANK_2 if color else chess.BB_RANK_7
    own_center = (chess.BB_D4 | chess.BB_E4) if color else (chess.BB_D5 | chess.BB_E5)
    pawns = board.pieces_mask(chess.PAWN, color)
    targets = board.occupied_co[not color] & own_center
    if not targets:
        return
    support_pieces = pawns | board.pieces_mask(chess.QUEEN, color)
    central_files = chess.BB_FILE_D | chess.BB_FILE_E
    forward = 8 if color else -8
    for move in moves:
        source, landing = move.from_square, move.to_square
        if board.is_capture(move):
            if chess.BB_SQUARES[landing] & targets:
                yield Explanation(
                    move, "pawn_captures_piece_in_own_center",
                    ("A pawn takes an opposing piece that advanced into its side of the center.",),
                    bindings=(("capture_square", landing),),
                    lines=((move,),),
                )
                child = context.child(move)
                knight_support = child.attackers_mask(color, landing) & board.knights
                if knight_support:
                    yield Explanation(
                        move, "knight_backs_capture_in_own_center",
                        ("A knight guards the pawn after it captures in its own side of the center.",),
                        bindings=(("pawn", landing), ("knight", chess.lsb(knight_support))),
                        lines=((move,),),
                    )
            continue
        if not chess.BB_SQUARES[source] & home_rank & central_files or landing - source != forward:
            continue
        contested = chess.BB_PAWN_ATTACKS[color][landing] & targets
        if not contested:
            continue
        child = context.child(move)
        support = child.attackers_mask(color, landing) & support_pieces
        # A supported landing does not protect the pawn at the other
        # end of the chain once its guard advances.
        guarded = board.attacks_mask(source) & pawns
        if support and not any(exchange_on(child, pawn)[0] for pawn in chess.scan_forward(guarded)):
            yield Explanation(
                move, "supported_pawn_challenges_piece_in_own_center",
                ("A one-square advance on a central file attacks an opposing piece.",
                 "A pawn or queen supports the advancing pawn."),
                bindings=(("pawn", landing), ("target", chess.lsb(contested)), ("support", chess.lsb(support))),
                lines=((move,),),
            )


@rule(moves=moves_by(chess.PAWN))
def pawn_reinforces_attacked_center(context, moves):
    board = context.board
    color = board.turn
    pawns = board.pieces_mask(chess.PAWN, color)
    central_pawns = pawns & CENTER
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    enemy_knights = board.pieces_mask(chess.KNIGHT, not color)
    if not central_pawns or not (enemy_pawns or enemy_knights):
        return
    forward = 8 if color else -8
    reinforcements = []
    for move in moves:
        if move.to_square - move.from_square != forward:
            continue
        attacked = chess.BB_PAWN_ATTACKS[color][move.to_square] & central_pawns
        if not attacked:
            continue
        child = context.child(move)
        for capture in child.generate_legal_captures(from_mask=enemy_pawns | enemy_knights, to_mask=attacked):
            recapture = chess.Move(move.to_square, capture.to_square)
            replied = play(child, capture)
            if not replied.is_legal(recapture):
                continue
            if chess.BB_SQUARES[capture.from_square] & enemy_knights:
                existing = pawns & ~chess.BB_SQUARES[move.from_square]
                if any(replied.generate_legal_captures(from_mask=existing, to_mask=chess.BB_SQUARES[capture.to_square])):
                    continue
                yield Explanation(
                    move, "pawn_defends_center_against_knight_capture",
                    ("The advance supplies the first pawn recapture if an opposing knight takes the central pawn.",),
                    bindings=(("support", move.to_square), ("center", capture.to_square),
                              ("attacking_knight", capture.from_square)),
                    lines=((move, capture, recapture),),
                )
                continue
            reinforcements.append((move, capture, recapture))
            yield Explanation(
                move, "pawn_reinforces_attacked_center",
                ("The advancing pawn can recapture if an opposing pawn takes the friendly central pawn.",),
                bindings=(("support", move.to_square), ("center", capture.to_square),
                          ("attacking_pawn", capture.from_square)),
                lines=((move, capture, recapture),),
            )

    for move, capture, recapture in reinforcements:
        alternatives = {
            alternative.to_square for alternative, attack, _ in reinforcements
            if alternative != move and attack.to_square == capture.to_square
        }
        if not alternatives:
            continue
        child = context.child(move)
        home = chess.BB_RANK_1 if color else chess.BB_RANK_8
        for bishop in board.pieces(chess.BISHOP, color) & home:
            for square in (child.attacks(bishop) & board.attacks(bishop)) & chess.SquareSet(alternatives):
                yield Explanation(
                    move, "pawn_support_preserves_home_bishop_diagonal",
                    ("The pawn supports the center while keeping a home bishop's development diagonal open.",),
                    bindings=(("bishop", bishop), ("open_square", square), ("support", move.to_square)),
                    lines=((move, capture, recapture),),
                )
        for line in knight_bishop_retreat_lines(Context(child)):
            bishop = line[1].from_square
            for square in child.attacks(bishop) & alternatives:
                behind_bishop = (chess.square_rank(square) - chess.square_rank(bishop)) * forward < 0
                if behind_bishop:
                    yield Explanation(
                        move, "pawn_support_preserves_bishop_retreat",
                        ("This pawn advance supports the center and leaves a backward diagonal open for the bishop.",
                         "The other supporting pawn advance would occupy that diagonal as a knight can attack the bishop."),
                        bindings=(("bishop", bishop), ("open_retreat", square),
                                  ("support", move.to_square)),
                        lines=((move, *line),),
                    )


@rule(moves=moves_by(chess.PAWN, target=chess.PAWN, to_mask=CENTER))
def knight_recapture_opens_bishop_exchange(context, moves):
    board = context.board
    us = board.turn
    own = board.pieces_mask(chess.BISHOP, us)
    enemy = board.pieces_mask(chess.BISHOP, not us)
    if not own or not enemy:
        return
    for move in moves:
        if not board.attackers_mask(us, move.to_square) & board.knights:
            continue
        child = context.child(move)
        for reply in context.captures_on_landing(move):
            if child.piece_type_at(reply.from_square) != chess.KNIGHT:
                continue
            after = play(child, reply)
            for take in after.generate_legal_captures(from_mask=own, to_mask=enemy):
                ray = chess.between(take.from_square, take.to_square)
                if ray & child.occupied != chess.BB_SQUARES[reply.from_square]:
                    continue
                final = play(after, take)
                if final.attacks_mask(take.to_square) & board.pieces_mask(chess.QUEEN, not us):
                    yield Explanation(move, "knight_recapture_allows_bishop_exchange_with_queen_tempo",
                                      ("If a knight recaptures in the center, it clears a bishop capture attacking the queen.",),
                                      lines=((move, reply, take),))
