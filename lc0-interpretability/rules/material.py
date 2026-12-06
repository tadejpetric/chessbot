"""Legal forks, exchanges, and pinned recapturers."""

import chess

from .core import Explanation, Strength
from .geometry import play


# Tested-by: test_reasoning.MechanicsTests.test_knight_fork_forces_a_safe_queen_capture_after_every_reply
# Tested-by: test_reasoning.MechanicsTests.test_fork_does_not_claim_a_queen_win_that_trades_the_knight
def royal_knight_forks(context):
    board = context.board
    attacker = board.turn
    knights = board.pieces(chess.KNIGHT, attacker)
    enemy_queens = board.pieces(chess.QUEEN, not attacker)
    for move in board.generate_legal_moves(from_mask=int(knights)):
        if move not in context.checking_moves:
            continue
        child = context.child(move)
        if move.to_square not in child.checkers():
            continue
        for queen in child.attacks(move.to_square) & enemy_queens & child.occupied_co[not attacker]:
            roles = (("knight", move.to_square), ("queen", queen))
            yield Explanation(move, "knight_checks_and_attacks_queen",
                              ("The checking knight attacks an enemy queen.",), bindings=roles)
            take = chess.Move(move.to_square, queen)
            lines = []
            for reply in child.legal_moves:
                # Exclude queen exchanges from a proof that claims a clean queen win.
                if child.piece_type_at(reply.to_square) == chess.QUEEN:
                    break
                position = play(child, reply)
                if take not in position.legal_moves or any(
                    play(position, take).generate_legal_captures(to_mask=chess.BB_SQUARES[queen])
                ):
                    break
                lines.append((move, reply, take))
            else:
                if lines:
                    yield Explanation(
                        move, "royal_knight_fork",
                        (f"The knight checks and attacks the queen on {chess.square_name(queen)}.",
                         "Every legal reply leaves the queen capturable by that knight without a recapture."),
                        tuple(lines), Strength.CLEAN_QUEEN_WIN,
                        roles,
                    )


def knight_bishop_retreat_lines(context):
    board = context.board
    color = board.turn
    bishops = board.pieces_mask(chess.BISHOP, not color)
    edge_pawns = board.pieces_mask(chess.PAWN, not color) & (chess.BB_FILE_A | chess.BB_FILE_H)
    if not bishops or not edge_pawns:
        return
    knights = board.pieces_mask(chess.KNIGHT, color)
    for move in board.generate_legal_moves(from_mask=knights):
        if board.is_capture(move):
            continue
        covered = chess.BB_KNIGHT_ATTACKS[move.to_square]
        attacked_bishops = bishops & covered
        if not attacked_bishops:
            continue
        child = context.child(move)
        for retreat in child.generate_legal_moves(from_mask=attacked_bishops, to_mask=covered):
            if child.is_capture(retreat):
                continue
            after_retreat = play(child, retreat)
            take = chess.Move(move.to_square, retreat.to_square)
            if not after_retreat.is_legal(take):
                continue
            after_capture = play(after_retreat, take)
            for recapture in after_capture.generate_legal_captures(
                from_mask=edge_pawns, to_mask=chess.BB_SQUARES[take.to_square]
            ):
                yield move, retreat, take, recapture


def knight_covers_bishop_retreat(context):
    for move, retreat, take, recapture in knight_bishop_retreat_lines(context):
        yield Explanation(
            move, "knight_covers_bishop_retreat",
            ("The knight attacks a bishop and covers one of its legal retreats.",
             "The knight can take the bishop there and draw an edge pawn onto an inner file."),
            bindings=(("knight", move.to_square), ("bishop", retreat.from_square),
                      ("retreat", retreat.to_square), ("edge_pawn", recapture.from_square)),
            lines=((move, retreat, take, recapture),),
        )


def bishop_retreat_preserves_pawn_recaptures(context):
    board = context.board
    color = board.turn
    bishops = board.pieces_mask(chess.BISHOP, color)
    enemy_bishops = board.pieces_mask(chess.BISHOP, not color)
    enemy_queen = board.pieces_mask(chess.QUEEN, not color)
    pawns = board.pieces_mask(chess.PAWN, color)
    for exchange in board.generate_legal_captures(from_mask=bishops, to_mask=enemy_bishops):
        source = exchange.from_square
        if not board.attackers_mask(color, source) & pawns:
            continue
        queen_recapture = next(context.child(exchange).generate_legal_captures(
            from_mask=enemy_queen, to_mask=chess.BB_SQUARES[exchange.to_square]
        ), None)
        if queen_recapture is None:
            continue

        for retreat in board.generate_legal_moves(from_mask=chess.BB_SQUARES[source]):
            if board.is_capture(retreat):
                continue
            child = context.child(retreat)
            take = chess.Move(exchange.to_square, retreat.to_square)
            if not child.is_legal(take):
                continue
            recaptures = tuple(play(child, take).generate_legal_captures(
                from_mask=pawns, to_mask=chess.BB_SQUARES[retreat.to_square]
            ))
            if len(recaptures) < 2:
                continue
            yield Explanation(
                retreat, "bishop_retreat_preserves_pawn_recaptures",
                ("The bishop can retreat and still allow an exchange backed by either of two pawns.",
                 "Taking the opposing bishop immediately would let the opposing queen recapture."),
                bindings=(("bishop", source), ("retreat", retreat.to_square),
                          ("opposing_bishop", exchange.to_square), ("queen", queen_recapture.from_square)),
                lines=tuple((retreat, take, reply) for reply in recaptures)
                       + ((exchange, queen_recapture),),
            )


def bishop_retreat_guards_knight_against_bishop(context):
    board = context.board
    color = board.turn
    bishops = board.pieces_mask(chess.BISHOP, color)
    knights = board.pieces_mask(chess.KNIGHT, color)
    enemy_bishops = board.pieces_mask(chess.BISHOP, not color)
    enemy_knights = board.pieces_mask(chess.KNIGHT, not color)
    if not knights or not enemy_bishops or not enemy_knights:
        return
    for move in board.generate_legal_moves(from_mask=bishops):
        if board.is_capture(move) or not chess.BB_KNIGHT_ATTACKS[move.from_square] & enemy_knights:
            continue
        child = context.child(move)
        for knight in child.attacks(move.to_square) & knights:
            for attacker in child.attackers(not color, knight) & enemy_bishops:
                screen = chess.between(attacker, move.to_square) & child.occupied
                if screen == chess.BB_SQUARES[knight]:
                    yield Explanation(
                        move, "bishop_retreat_guards_knight_against_bishop",
                        ("The bishop evades a knight attack and backs its own knight against an opposing bishop.",),
                        bindings=(("bishop", move.to_square), ("knight", knight), ("attacker", attacker)),
                        lines=((move,),),
                    )


def bishop_retreat_attacks_pawn_that_chased_it(context):
    board = context.board
    color = board.turn
    bishops = board.pieces_mask(chess.BISHOP, color)
    enemy_pawns = board.pieces_mask(chess.PAWN, not color) & (chess.BB_FILE_A | chess.BB_FILE_H)
    if not enemy_pawns:
        return
    for move in board.generate_legal_moves(from_mask=bishops):
        attackers = board.attackers_mask(not color, move.from_square) & enemy_pawns
        if not attackers or board.is_capture(move):
            continue
        child = context.child(move)
        counterattack = child.attacks_mask(move.to_square) & attackers
        if not counterattack or any(child.generate_legal_captures(to_mask=chess.BB_SQUARES[move.to_square])):
            continue
        yield Explanation(
            move, "bishop_retreat_attacks_pawn_that_chased_it",
            ("The bishop evades an edge pawn's attack and attacks that pawn from a new square.",
             "The opponent has no immediate legal capture on the retreat square."),
            bindings=(("bishop", move.to_square), ("pawn", chess.lsb(counterattack))),
            lines=((move,),),
        )


def bishop_attacks_queen_with_inner_pawn_support(context):
    board = context.board
    color = board.turn
    bishops = board.pieces_mask(chess.BISHOP, color)
    queens = board.pieces_mask(chess.QUEEN, not color)
    pawns = board.pieces_mask(chess.PAWN, color) & ~(chess.BB_FILE_A | chess.BB_FILE_H)
    if not queens or not pawns:
        return
    for move in board.generate_legal_moves(from_mask=bishops):
        if board.is_capture(move):
            continue
        child = context.child(move)
        landing = move.to_square
        for take in child.generate_legal_captures(from_mask=queens, to_mask=chess.BB_SQUARES[landing]):
            if take.from_square not in child.attacks(landing):
                continue
            recapture = next(play(child, take).generate_legal_captures(
                from_mask=pawns, to_mask=chess.BB_SQUARES[landing]
            ), None)
            if recapture:
                yield Explanation(
                    move, "bishop_attacks_queen_with_inner_pawn_support",
                    ("The bishop attacks the queen from a square where an interior pawn can recapture.",),
                    bindings=(("bishop", landing), ("queen", take.from_square), ("pawn", recapture.from_square)),
                    lines=((move, take, recapture),),
                )


def unrecapturable_piece_capture(context):
    board = context.board
    enemy_pieces = board.occupied_co[not board.turn] & ~board.pawns
    captures = []
    queen_targets = set()
    knight_captures = {}
    for move in board.generate_legal_captures(to_mask=enemy_pieces):
        child = context.child(move)
        if not any(child.generate_legal_captures(to_mask=chess.BB_SQUARES[move.to_square])):
            mover = board.piece_type_at(move.from_square)
            captures.append((move, mover))
            if mover == chess.QUEEN:
                queen_targets.add(move.to_square)
            if mover == chess.KNIGHT:
                knight_captures.setdefault(move.to_square, []).append(move)
    for move, mover in captures:
        yield Explanation(
            move, "unrecapturable_piece_capture",
            ("The move captures a piece and allows no immediate legal recapture.",),
            bindings=(("captured_piece", move.to_square),),
            lines=((move,),),
        )
        if (mover in (chess.KNIGHT, chess.BISHOP) and move.to_square in queen_targets
                and board.piece_type_at(move.to_square) in (chess.KNIGHT, chess.BISHOP)):
            yield Explanation(
                move, "minor_piece_takes_minor_without_using_queen",
                ("A minor piece can make the safe capture and keep the queen on its square.",),
                bindings=(("captured_piece", move.to_square),),
                lines=((move,),),
            )
        if mover == chess.ROOK and move.to_square in knight_captures:
            bishops = board.pieces_mask(chess.BISHOP, board.turn)
            enemy_bishops = board.pieces_mask(chess.BISHOP, not board.turn)
            for other in knight_captures[move.to_square]:
                alternative = context.child(other)
                for attacker in chess.scan_forward(enemy_bishops & alternative.bishops):
                    exposed = (alternative.attacks(attacker) - board.attacks(attacker)) & bishops
                    if exposed:
                        yield Explanation(
                            move, "rook_capture_keeps_knight_on_bishop_diagonal",
                            ("The rook can take safely and keep the knight screening a friendly bishop.",
                             "The knight capture would open an opposing bishop's attack on that bishop."),
                            bindings=(("rook", move.to_square), ("knight", other.from_square),
                                      ("attacking_bishop", attacker), ("screened_bishop", min(exposed))),
                            lines=((move,), (other,)),
                        )


def minor_exchange_center_with_queen_recapture(context):
    board = context.board
    color = board.turn
    center = chess.BB_D4 | chess.BB_E4 | chess.BB_D5 | chess.BB_E5
    bishops = board.pieces_mask(chess.BISHOP, color)
    enemy_knights = board.pieces_mask(chess.KNIGHT, not color)
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    own_queens = board.pieces_mask(chess.QUEEN, color)
    for move in board.generate_legal_captures(from_mask=bishops, to_mask=enemy_knights & center):
        land = move.to_square
        square = chess.BB_SQUARES[land]
        child = context.child(move)
        for take in child.generate_legal_captures(from_mask=enemy_pawns, to_mask=square):
            for reply in play(child, take).generate_legal_captures(from_mask=own_queens, to_mask=square):
                yield Explanation(
                    move, "bishop_takes_central_knight_with_queen_recapture",
                    ("The bishop exchanges the central knight, leaving the queen available to retake the pawn.",),
                    bindings=(("center", land), ("queen", reply.from_square)),
                    lines=((move, take, reply),),
                )
    own_pawns = board.pieces_mask(chess.PAWN, color)
    enemy_bishops = board.pieces_mask(chess.BISHOP, not color)
    enemy_queens = board.pieces_mask(chess.QUEEN, not color)
    for move in board.generate_legal_captures(from_mask=own_pawns & center, to_mask=enemy_bishops & center):
        land = move.to_square
        file = chess.BB_FILES[chess.square_file(land)]
        child = context.child(move)
        for take in child.generate_legal_captures(from_mask=enemy_queens & file, to_mask=chess.BB_SQUARES[land]):
            yield Explanation(
                move, "pawn_takes_central_bishop_before_queen_recapture",
                ("The pawn takes the central bishop even if the opposing queen retakes the pawn.",),
                bindings=(("center", land), ("opposing_queen", take.from_square)),
                lines=((move, take),),
            )


def bishop_takes_wing_pawn_with_knight_recapture(context):
    board = context.board
    color = board.turn
    if not board.has_kingside_castling_rights(color):
        return
    home = chess.F1 if color else chess.F8
    if board.piece_at(home) != chess.Piece(chess.BISHOP, color):
        return
    wings = chess.BB_FILE_A | chess.BB_FILE_B | chess.BB_FILE_G | chess.BB_FILE_H
    pawns = board.pieces_mask(chess.PAWN, not color)
    bishops = board.pieces_mask(chess.BISHOP, not color)
    knights = board.pieces_mask(chess.KNIGHT, color)
    for move in board.generate_legal_captures(from_mask=chess.BB_SQUARES[home], to_mask=pawns & wings):
        square = chess.BB_SQUARES[move.to_square]
        child = context.child(move)
        for take in child.generate_legal_captures(from_mask=bishops, to_mask=square):
            for reply in play(child, take).generate_legal_captures(from_mask=knights, to_mask=square):
                yield Explanation(
                    move, "bishop_takes_wing_pawn_with_knight_recapture",
                    ("The bishop develops by taking a wing pawn, and the knight can retake if the bishops exchange.",),
                    bindings=(("pawn", move.to_square), ("knight", reply.from_square)),
                    lines=((move, take, reply),),
                )


def rook_pins_bishop_to_king(board, color):
    king = board.king(color)
    if king is None:
        return
    file = chess.BB_FILES[chess.square_file(king)]
    rooks = board.pieces_mask(chess.ROOK, not color)
    bishops = board.pieces_mask(chess.BISHOP, color)
    for rook in chess.scan_forward(rooks & file):
        screen = chess.between(rook, king) & board.occupied
        if screen and screen.bit_count() == 1 and screen & bishops:
            yield rook, chess.lsb(screen)


def exchanges_around_rook_pinned_bishop(context):
    board = context.board
    color = board.turn
    own_pawns = board.pieces_mask(chess.PAWN, color)
    own_bishops = board.pieces_mask(chess.BISHOP, color)
    enemy_bishops = board.pieces_mask(chess.BISHOP, not color)
    queens = board.pieces_mask(chess.QUEEN, color)
    for rook, pinned in rook_pins_bishop_to_king(board, color):
        for move in board.generate_legal_captures(from_mask=own_pawns, to_mask=enemy_bishops):
            for other in board.generate_legal_captures(from_mask=queens, to_mask=chess.BB_SQUARES[move.to_square]):
                if (board.attackers_mask(color, pinned) & chess.BB_SQUARES[other.from_square]
                        and not context.child(other).attackers_mask(color, pinned) & chess.BB_SQUARES[other.to_square]
                        and not any(context.child(move).generate_legal_captures(to_mask=chess.BB_SQUARES[move.to_square]))):
                    yield Explanation(
                        move, "pawn_recaptures_keeping_queen_cover_of_pinned_bishop",
                        ("The pawn recaptures and keeps the queen guarding the bishop pinned by the rook.",),
                        bindings=(("pinned_bishop", pinned), ("opposing_rook", rook)),
                        lines=((move,), (other,)),
                    )

    enemy_queens = board.pieces_mask(chess.QUEEN, not color)
    enemy_knights = board.pieces_mask(chess.KNIGHT, not color)
    for rook, pinned in rook_pins_bishop_to_king(board, not color):
        guards = board.attackers_mask(not color, pinned) & enemy_queens
        for move in board.generate_legal_captures(from_mask=own_bishops, to_mask=enemy_knights):
            child = context.child(move)
            for take in child.generate_legal_captures(from_mask=guards, to_mask=chess.BB_SQUARES[move.to_square]):
                replied = play(child, take)
                if not replied.attackers_mask(not color, pinned) & chess.BB_SQUARES[take.to_square]:
                    yield Explanation(
                        move, "bishop_takes_knight_to_deflect_guard_of_pinned_bishop",
                        ("Taking the knight offers a queen recapture that would pull it away from the pinned bishop.",),
                        bindings=(("pinned_bishop", pinned), ("rook", rook)),
                        lines=((move, take),),
                    )
        for move in board.generate_legal_moves(from_mask=own_bishops):
            if board.is_capture(move) or board.attacks_mask(move.from_square) & chess.BB_SQUARES[pinned]:
                continue
            child = context.child(move)
            if not child.attacks_mask(move.to_square) & chess.BB_SQUARES[pinned]:
                continue
            if any(child.generate_legal_captures(to_mask=chess.BB_SQUARES[move.to_square])):
                continue
            blocks = chess.between(move.to_square, pinned)
            if any(chess.BB_PAWN_ATTACKS[not color][block.to_square] & chess.BB_SQUARES[move.to_square]
                   for block in child.generate_legal_moves(from_mask=child.pieces_mask(chess.PAWN, not color),
                                                           to_mask=blocks)):
                continue
            yield Explanation(
                move, "bishop_adds_attack_to_rook_pinned_bishop",
                ("The bishop adds a second attack to the opposing bishop that the rook pins to its king.",),
                bindings=(("pinned_bishop", pinned), ("rook", rook)),
                lines=((move,),),
            )


def rook_captures_bishop_under_bishop_cover(context):
    board = context.board
    color = board.turn
    advanced_rank = chess.BB_RANK_7 if color else chess.BB_RANK_2
    rooks = board.pieces_mask(chess.ROOK, color)
    bishops = board.pieces_mask(chess.BISHOP, color)
    targets = board.pieces_mask(chess.BISHOP, not color) & advanced_rank
    for move in board.generate_legal_captures(from_mask=rooks, to_mask=targets):
        square = chess.BB_SQUARES[move.to_square]
        child = context.child(move)
        support = child.attackers_mask(color, move.to_square) & bishops
        if support and not any(child.generate_legal_captures(to_mask=square)):
            yield Explanation(
                move, "rook_captures_bishop_under_bishop_cover",
                ("The rook takes on the opposing second rank while the bishop remains in support.",),
                bindings=(("supporting_bishop", chess.lsb(support)),),
                lines=((move,),),
            )


def queen_trades_with_bishop_recapture(context):
    board = context.board
    own_queens = board.pieces_mask(chess.QUEEN, board.turn)
    opposing_queens = board.pieces_mask(chess.QUEEN, not board.turn)
    opposing_bishops = board.pieces_mask(chess.BISHOP, not board.turn)
    for move in board.generate_legal_captures(from_mask=own_queens, to_mask=opposing_queens):
        for reply in context.child(move).generate_legal_captures(
                from_mask=opposing_bishops, to_mask=chess.BB_SQUARES[move.to_square]):
            yield Explanation(
                move, "queen_trades_with_bishop_recapture",
                ("The queen can take the opposing queen and the opposing bishop can recapture.",),
                bindings=(("exchange_square", move.to_square), ("opposing_bishop", reply.from_square)),
                lines=((move, reply),),
            )


def bishop_checks_unmasking_rook_capture_of_queen(board):
    color = board.turn
    rooks = board.pieces_mask(chess.ROOK, color)
    bishops = board.pieces_mask(chess.BISHOP, color)
    queens = board.pieces(chess.QUEEN, not color)
    for queen in queens:
        file = chess.BB_FILES[chess.square_file(queen)]
        for rook in chess.scan_forward(rooks & file):
            screen = chess.between(rook, queen) & board.occupied
            if screen.bit_count() != 1 or not screen & bishops:
                continue
            for check in board.generate_legal_moves(from_mask=screen):
                if not board.gives_check(check):
                    continue
                child = play(board, check)
                capture = chess.Move(rook, queen)
                lines = []
                for reply in child.legal_moves:
                    if reply.from_square == queen or capture not in play(child, reply).legal_moves:
                        break
                    lines.append((check, reply, capture))
                else:
                    if lines:
                        yield check, rook, queen, tuple(lines)


def bishop_discovery_leaves_queen_en_prise(context):
    for check, rook, queen, lines in bishop_checks_unmasking_rook_capture_of_queen(context.board):
        yield Explanation(
            check, "bishop_discovery_leaves_queen_en_prise",
            ("The bishop checks while opening the rook's line to the opposing queen.",
             "The rook can take that queen after every legal check evasion."),
            bindings=(("bishop", check.to_square), ("rook", rook), ("opposing_queen", queen)),
            lines=lines,
        )


def knight_check_invites_queen_onto_discovery_file(context):
    board = context.board
    color = board.turn
    knights = board.pieces_mask(chess.KNIGHT, color)
    enemy_bishops = board.pieces_mask(chess.BISHOP, not color)
    enemy_queens = board.pieces_mask(chess.QUEEN, not color)
    for move in board.generate_legal_captures(from_mask=knights, to_mask=enemy_bishops):
        if move not in context.checking_moves:
            continue
        square = chess.BB_SQUARES[move.to_square]
        child = context.child(move)
        for reply in child.generate_legal_captures(from_mask=enemy_queens, to_mask=square):
            for check, rook, queen, lines in bishop_checks_unmasking_rook_capture_of_queen(play(child, reply)):
                if queen == reply.to_square:
                    yield Explanation(
                        move, "knight_check_invites_queen_onto_discovery_file",
                        ("If the queen takes the checking knight, a bishop check opens the rook's line to that queen.",),
                        bindings=(("knight", move.to_square), ("bishop", check.from_square), ("rook", rook)),
                        lines=tuple((move, reply, *line) for line in lines),
                    )


def rook_trades_for_queen(context):
    board = context.board
    rooks = board.pieces_mask(chess.ROOK, board.turn)
    queens = board.pieces_mask(chess.QUEEN, not board.turn)
    for move in board.generate_legal_captures(from_mask=rooks, to_mask=queens):
        square = chess.BB_SQUARES[move.to_square]
        replies = tuple(context.child(move).generate_legal_captures(to_mask=square))
        if replies:
            yield Explanation(
                move, "rook_trades_for_queen",
                ("The rook takes a queen even when the opponent can take the rook back.",),
                bindings=(("queen_square", move.to_square),),
                lines=tuple((move, reply) for reply in replies),
            )


def rook_exchanges_on_open_central_file(context):
    board = context.board
    color = board.turn
    central_files = chess.BB_FILE_D | chess.BB_FILE_E
    own_rooks = board.pieces_mask(chess.ROOK, color)
    enemy_rooks = board.pieces_mask(chess.ROOK, not color)
    enemy_bishops = board.pieces_mask(chess.BISHOP, not color)
    if board.queens or own_rooks.bit_count() != enemy_rooks.bit_count():
        return
    for move in board.generate_legal_captures(from_mask=own_rooks & central_files, to_mask=enemy_rooks & central_files):
        file = chess.BB_FILES[chess.square_file(move.from_square)]
        if not file & chess.BB_SQUARES[move.to_square] or file & board.pawns:
            continue
        square = chess.BB_SQUARES[move.to_square]
        for reply in context.child(move).generate_legal_captures(from_mask=enemy_bishops, to_mask=square):
            yield Explanation(
                move, "rook_exchanges_on_open_central_file",
                ("The rook takes the opposing rook on the open file and an opposing bishop can recapture.",),
                bindings=(("exchange_square", move.to_square), ("bishop", reply.from_square)),
                lines=((move, reply),),
            )


def pawn_takes_advanced_pawn_without_replacement(context):
    board = context.board
    color = board.turn
    own_half = chess.BB_RANK_4 if color else chess.BB_RANK_5
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    own_pawns = board.pieces_mask(chess.PAWN, color)
    for move in board.generate_legal_captures(from_mask=own_pawns, to_mask=enemy_pawns & own_half):
        if not chess.BB_PAWN_ATTACKS[not color][move.to_square] & chess.BB_SQUARES[move.from_square]:
            continue
        child = context.child(move)
        if not any(child.generate_legal_captures(to_mask=chess.BB_SQUARES[move.to_square])):
            yield Explanation(
                move, "pawn_takes_advanced_pawn_without_replacement",
                ("The pawn takes the opposing pawn that could capture it, with no immediate recapture.",),
                bindings=(("pawn", move.from_square), ("captured_pawn", move.to_square)),
                lines=((move,),),
            )


def king_takes_undefended_rook(context):
    board = context.board
    king = board.pieces_mask(chess.KING, board.turn)
    rooks = board.pieces_mask(chess.ROOK, not board.turn)
    for move in board.generate_legal_captures(from_mask=king, to_mask=rooks):
        yield Explanation(
            move, "king_takes_undefended_rook",
            ("The king can legally take the opposing rook.",),
            bindings=(("rook_square", move.to_square),),
            lines=((move,),),
        )


def bishop_takes_queen_without_leaving_bishop_hanging(context):
    board = context.board
    color = board.turn
    bishops = board.pieces_mask(chess.BISHOP, color)
    knights = board.pieces_mask(chess.KNIGHT, color)
    enemy_bishops = board.pieces_mask(chess.BISHOP, not color)
    enemy_queens = board.pieces_mask(chess.QUEEN, not color)
    for move in board.generate_legal_captures(from_mask=bishops, to_mask=enemy_queens):
        target = chess.BB_SQUARES[move.to_square]
        child = context.child(move)
        for alternative in board.generate_legal_captures(from_mask=knights, to_mask=target):
            after_knight = context.child(alternative)
            for loss in after_knight.generate_legal_captures(
                    from_mask=enemy_bishops, to_mask=chess.BB_SQUARES[move.from_square]):
                lost_square = chess.BB_SQUARES[loss.to_square]
                if any(play(after_knight, loss).generate_legal_captures(to_mask=lost_square)):
                    continue
                take = chess.Move(loss.from_square, move.to_square)
                if take not in child.legal_moves:
                    continue
                reply = chess.Move(alternative.from_square, move.to_square)
                if reply in play(child, take).legal_moves:
                    yield Explanation(
                        move, "bishop_takes_queen_without_leaving_bishop_hanging",
                        ("Taking with the knight would leave the bishop en prise.",
                         "Taking with the bishop keeps the knight available to finish the exchange."),
                        bindings=(("bishop", move.from_square), ("opposing_bishop", loss.from_square)),
                        lines=((move, take, reply), (alternative, loss)),
                    )


def queen_adds_pressure_to_screened_bishop(context):
    board = context.board
    color = board.turn
    queens = board.pieces_mask(chess.QUEEN, color)
    bishops = board.pieces_mask(chess.BISHOP, color)
    knights = board.pieces_mask(chess.KNIGHT, not color)
    enemy_bishops = board.pieces_mask(chess.BISHOP, not color)
    if not queens or not bishops or not knights or not enemy_bishops:
        return
    for move in board.generate_legal_moves(from_mask=queens):
        if board.is_capture(move):
            continue
        child = context.child(move)
        queen_attacks = child.attacks_mask(move.to_square)
        if not (queen_attacks & knights and queen_attacks & enemy_bishops):
            continue
        if any(child.generate_legal_captures(to_mask=chess.BB_SQUARES[move.to_square])):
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


def queen_attacks_knight_and_its_edge_pawn(context):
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
    for move in board.generate_legal_moves(from_mask=queens):
        if board.is_capture(move):
            continue
        child = context.child(move)
        attacks = child.attacks_mask(move.to_square)
        if not (pressured_knights & attacks and attacks & pawns):
            continue
        if any(child.generate_legal_captures(to_mask=chess.BB_SQUARES[move.to_square])):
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


def shelter_pawn_recaptures(board, capture):
    child = play(board, capture)
    color = child.turn
    king = child.king(color)
    target = capture.to_square
    if king is None or chess.square_file(king) != chess.square_file(target) or chess.square_distance(king, target) != 2:
        return ()
    home_pawns = chess.BB_RANK_2 if color else chess.BB_RANK_7
    shield = child.pieces_mask(chess.PAWN, color) & home_pawns
    return tuple(child.generate_legal_captures(from_mask=shield, to_mask=chess.BB_SQUARES[target]))


def bishops_exchange_near_king_shelter(context):
    board = context.board
    color = board.turn
    bishops = board.pieces_mask(chess.BISHOP, color)
    enemies = board.pieces_mask(chess.BISHOP, not color)
    queens = board.pieces_mask(chess.QUEEN, color)
    king = board.king(color)
    for move in board.generate_legal_captures(from_mask=bishops, to_mask=enemies):
        source, target = move.from_square, move.to_square
        recaptures = shelter_pawn_recaptures(board, move)
        if recaptures and board.attackers_mask(color, source) & queens:
            yield Explanation(
                move, "queen_backs_bishop_exchange_into_king_shelter",
                ("The queen backs the bishop along the exchange diagonal.",
                 "A pawn from the opposing king's shelter can recapture."),
                lines=tuple((move, reply) for reply in recaptures),
                bindings=(("bishop", source), ("opposing_bishop", target)),
            )
        if king is None or chess.square_file(king) != chess.square_file(source):
            continue
        if chess.square_distance(king, source) != 2 or board.is_check():
            continue
        opponent = board.copy(stack=False)
        opponent.turn = not color
        opponent.ep_square = None
        reverse = chess.Move(target, source)
        if reverse in opponent.legal_moves and shelter_pawn_recaptures(opponent, reverse):
            yield Explanation(
                move, "bishop_exchanges_to_preserve_king_shelter",
                ("The bishop can take first. If the opposing bishop took it, a shelter pawn could recapture.",
                 "Taking now removes that threat to the pawn shelter."),
                lines=((move,),),
                bindings=(("bishop", source), ("opposing_bishop", target), ("king", king)),
            )


def bishop_exchange_keeps_connected_flank_pawns(context):
    board = context.board
    if board.queens or board.rooks:
        return
    color = board.turn
    bishops = board.pieces_mask(chess.BISHOP, color)
    enemy_bishops = board.pieces_mask(chess.BISHOP, not color)
    if bishops.bit_count() != 1 or enemy_bishops.bit_count() != 1:
        return
    pawns = board.pieces_mask(chess.PAWN, color)
    enemy_knights = board.pieces_mask(chess.KNIGHT, not color)
    inner_files = {1: 0, 6: 7}
    for move in board.generate_legal_captures(from_mask=bishops, to_mask=enemy_bishops):
        landing = move.to_square
        file = chess.square_file(landing)
        if file not in inner_files:
            continue
        inner_pawns = pawns & chess.BB_FILES[file]
        outer_pawns = pawns & chess.BB_FILES[inner_files[file]]
        if not inner_pawns or not outer_pawns:
            continue
        child = context.child(move)
        reply = next(child.generate_legal_captures(from_mask=enemy_knights,
                                                   to_mask=chess.BB_SQUARES[landing]), None)
        if reply is None:
            continue
        for inner in chess.scan_forward(inner_pawns):
            for outer in chess.scan_forward(outer_pawns):
                if abs(chess.square_rank(inner) - chess.square_rank(outer)) <= 1:
                    yield Explanation(
                        move, "bishop_exchange_keeps_connected_flank_pawns",
                        ("The last bishops can trade while leaving connected pawns on the wing.",
                         "The opposing knight recaptures on the inner pawn's file."),
                        bindings=(("inner_pawn", inner), ("outer_pawn", outer), ("knight", landing)),
                        lines=((move, reply),),
                    )


def knight_capture_unblocks_rook_support(context):
    board = context.board
    color = board.turn
    knights = board.pieces_mask(chess.KNIGHT, color)
    rooks = board.pieces_mask(chess.ROOK, color)
    bishops = board.pieces_mask(chess.BISHOP, color)
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    if not rooks or not bishops:
        return
    for capture in board.generate_legal_captures(from_mask=knights, to_mask=enemy_pawns):
        source_file = chess.BB_FILES[chess.square_file(capture.from_square)]
        for rook in chess.scan_forward(rooks & source_file):
            if capture.from_square not in board.attacks(rook):
                continue
            child = context.child(capture)
            newly_defended = child.attacks(rook) - board.attacks(rook)
            for bishop in newly_defended & bishops & source_file:
                yield Explanation(
                    capture, "knight_capture_unblocks_rook_support",
                    ("The knight takes a pawn and opens its rook's line of support to a bishop.",),
                    bindings=(("knight", capture.to_square), ("rook", rook), ("bishop", bishop)),
                    lines=((capture,),),
                )


def bishop_pins_knight_pressuring_center_to_rook(context):
    board = context.board
    color = board.turn
    central_pawns = board.pieces_mask(chess.PAWN, color) & (chess.BB_D4 | chess.BB_E4 | chess.BB_D5 | chess.BB_E5)
    knights = chess.SquareSet(knight for knight in board.pieces(chess.KNIGHT, not color)
                             if chess.BB_KNIGHT_ATTACKS[knight] & central_pawns)
    rooks = board.pieces_mask(chess.ROOK, not color)
    if not knights or not rooks:
        return
    bishops = board.pieces_mask(chess.BISHOP, color)
    for move in board.generate_legal_moves(from_mask=bishops):
        if board.is_capture(move):
            continue
        child = context.child(move)
        attacked_knights = child.attacks(move.to_square) & knights
        for knight in attacked_knights:
            for rook in chess.scan_forward(rooks):
                between = chess.between(move.to_square, rook)
                knight_bit = chess.BB_SQUARES[knight]
                if between & child.occupied == knight_bit:
                    yield Explanation(
                        move, "bishop_pins_knight_pressuring_center_to_rook",
                        ("The bishop attacks a knight that stands alone between it and a rook.",
                         "The knight also attacks a friendly central pawn."),
                        bindings=(("bishop", move.to_square), ("knight", knight), ("rook", rook),
                                  ("central_pawn", chess.lsb(chess.BB_KNIGHT_ATTACKS[knight] & central_pawns))),
                        lines=((move,),),
                    )


def bishop_pins_knight_to_king(board, knight_color, bishop, knight):
    king = board.king(knight_color)
    knight_mask = chess.BB_SQUARES[knight]
    return (king is not None and bool(board.attacks_mask(bishop) & knight_mask)
            and chess.between(bishop, king) & board.occupied == knight_mask)


def bishop_pins_knight_defending_attacked_pawn(context):
    board = context.board
    color = board.turn
    center = chess.BB_D4 | chess.BB_E4 | chess.BB_D5 | chess.BB_E5
    pawns = board.pieces_mask(chess.PAWN, color) & center
    enemy_pawns = board.pieces_mask(chess.PAWN, not color) & center
    knights = board.pieces_mask(chess.KNIGHT, not color)
    bishops = board.pieces_mask(chess.BISHOP, color)
    if not all((pawns, enemy_pawns, knights)):
        return
    contested = chess.SquareSet(pawn for pawn in chess.scan_forward(enemy_pawns)
                               if board.attackers_mask(color, pawn) & pawns)
    if not contested:
        return
    for move in board.generate_legal_moves(from_mask=bishops):
        if board.is_capture(move):
            continue
        child = context.child(move)
        for knight in chess.scan_forward(child.attacks_mask(move.to_square) & knights):
            defended = contested & chess.BB_KNIGHT_ATTACKS[knight]
            if defended and bishop_pins_knight_to_king(child, not color, move.to_square, knight):
                yield Explanation(
                    move, "bishop_pins_knight_defending_attacked_pawn",
                    ("The bishop pins a knight to its king and removes its defense of an attacked central pawn.",),
                    bindings=(("bishop", move.to_square), ("knight", knight), ("contested_pawn", min(defended))),
                    lines=((move,),),
                )


def attacked_bishop_takes_pinned_knight_with_check(context):
    board = context.board
    color = board.turn
    bishops = board.pieces_mask(chess.BISHOP, color)
    knights = board.pieces_mask(chess.KNIGHT, not color)
    pawns = board.pieces_mask(chess.PAWN, not color)
    edge = chess.BB_FILE_A | chess.BB_FILE_H
    for move in board.generate_legal_captures(from_mask=bishops, to_mask=knights):
        source, target = move.from_square, move.to_square
        if (move not in context.checking_moves or not board.attackers_mask(not color, source) & pawns & edge
                or not bishop_pins_knight_to_king(board, not color, source, target)):
            continue
        yield Explanation(
            move, "attacked_bishop_takes_pinned_knight_with_check",
            ("The bishop under pawn attack can take the pinned knight with check.",),
            bindings=(("bishop", source), ("knight", target)),
            lines=((move,),),
        )


def queen_targets_pawn_in_front_of_corner_rook(board, queen, queen_color):
    enemy_home = chess.BB_RANK_7 if queen_color else chess.BB_RANK_2
    corner_rooks = board.pieces_mask(chess.ROOK, not queen_color) & chess.BB_CORNERS
    pawns = board.pieces_mask(chess.PAWN, not queen_color) & enemy_home
    for pawn in chess.scan_forward(board.attacks_mask(queen) & pawns & chess.BB_FILES[chess.square_file(queen)]):
        if corner_rooks & chess.BB_KING_ATTACKS[pawn]:
            yield pawn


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
            if not any(child.generate_legal_captures(to_mask=chess.BB_SQUARES[move.to_square])):
                yield Explanation(
                    move, "queen_develops_against_pawn_and_corner_rook",
                    ("The queen attacks an undefended pawn that stands next to a corner rook.",
                     "The move also puts pressure on a central pawn."),
                    bindings=(("queen", move.to_square), ("target_pawn", pawn)),
                    lines=((move,),),
                )


def queen_attacks_center_and_king_shelter_pawns(context):
    board = context.board
    color = board.turn
    king = board.king(not color)
    if king is None or not board.pieces_mask(chess.ROOK, not color) & chess.BB_CORNERS:
        return
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    shelter = chess.BB_KING_ATTACKS[king] & enemy_pawns & chess.BB_FILES[chess.square_file(king)]
    center = (chess.BB_D4 | chess.BB_E4 | chess.BB_D5 | chess.BB_E5) & enemy_pawns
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
                and not any(child.generate_legal_captures(to_mask=chess.BB_SQUARES[move.to_square]))):
            yield Explanation(
                move, "queen_attacks_center_and_king_shelter_pawns",
                ("The queen attacks both a central pawn and the pawn in front of the opposing king.",),
                bindings=(("central_pawn", chess.lsb(attacks & center)), ("shelter_pawn", chess.lsb(shelter))),
                lines=((move,),),
            )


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
            if not support or any(child.generate_legal_captures(to_mask=chess.BB_SQUARES[move.to_square])):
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


def queen_pairs_with_rook_against_knight_and_guards_bishop(context):
    board = context.board
    color = board.turn
    queens = board.pieces_mask(chess.QUEEN, color)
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
    for move in board.generate_legal_moves(from_mask=queens):
        if board.is_capture(move):
            continue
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


def bishop_retreats_under_queen_cover_to_guard_center(context):
    board = context.board
    color = board.turn
    near = (chess.BB_D4 | chess.BB_E4) if color else (chess.BB_D5 | chess.BB_E5)
    far = (chess.BB_D5 | chess.BB_E5) if color else (chess.BB_D4 | chess.BB_E4)
    pawns = board.pieces_mask(chess.PAWN, color) & (near | far)
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    queens = board.pieces_mask(chess.QUEEN, color)
    bishops = board.pieces_mask(chess.BISHOP, color)
    if not all((pawns, enemy_pawns, queens, bishops)):
        return
    attacked = chess.SquareSet(pawn for pawn in chess.scan_forward(pawns)
                               if board.attackers_mask(not color, pawn) & enemy_pawns)
    if not attacked:
        return
    for move in board.generate_legal_moves(from_mask=bishops):
        source, target = move.from_square, move.to_square
        if (target > source) == color or board.is_capture(move):
            continue
        attacking = board.attackers_mask(not color, source) & enemy_pawns
        if not attacking:
            continue
        child = context.child(move)
        if not child.attackers_mask(color, target) & queens:
            continue
        if any(child.generate_legal_captures(to_mask=chess.BB_SQUARES[target])):
            continue
        guarded = child.attacks(target) & attacked
        advanced_under_same_attack = any(attacked & far & chess.BB_PAWN_ATTACKS[not color][pawn]
                                         for pawn in chess.scan_forward(attacking))
        near_rule = "bishop_retreat_covers_home_center_pawn"
        if advanced_under_same_attack and not guarded & far:
            near_rule = "bishop_retreat_covers_home_center_pawn_leaving_advanced_pawn_under_pressure"
        for zone, rule in (
            (far, "bishop_retreat_covers_advanced_center_pawn"),
            (near, near_rule),
        ):
            for pawn in guarded & zone:
                yield Explanation(
                    move, rule,
                    ("The bishop retreats out of pawn attack under queen cover and guards an attacked central pawn.",),
                    bindings=(("bishop", target), ("guarded_pawn", pawn)),
                    lines=((move,),),
                )


def pawn_capture_opens_bishop_cover(context):
    board = context.board
    color = board.turn
    pawns = board.pieces_mask(chess.PAWN, color)
    bishops = board.pieces_mask(chess.BISHOP, color)
    enemy_minors = (board.knights | board.bishops) & board.occupied_co[not color]
    for move in board.generate_legal_captures(from_mask=pawns, to_mask=enemy_minors):
        child = context.child(move)
        opened = child.attackers_mask(color, move.to_square) & ~board.attackers_mask(color, move.to_square)
        cover = opened & bishops & board.attackers_mask(color, move.from_square)
        if cover:
            yield Explanation(
                move, "pawn_capture_opens_bishop_cover",
                ("The pawn takes the minor piece and opens its bishop's diagonal to the capture square.",),
                bindings=(("pawn", move.to_square), ("covering_bishop", chess.lsb(cover))),
                lines=((move,),),
            )


def shelter_pawn_captures_intruding_pawn_under_queen_cover(context):
    board = context.board
    color = board.turn
    king = board.king(color)
    if king is None:
        return
    pawns = board.pieces_mask(chess.PAWN, color) & chess.BB_KING_ATTACKS[king]
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    queens = board.pieces_mask(chess.QUEEN, color)
    enemy_bishops = board.pieces_mask(chess.BISHOP, not color)
    for move in board.generate_legal_captures(from_mask=pawns, to_mask=enemy_pawns):
        child = context.child(move)
        square = chess.BB_SQUARES[move.to_square]
        for take in child.generate_legal_captures(from_mask=enemy_bishops, to_mask=square):
            reply = next(play(child, take).generate_legal_captures(from_mask=queens, to_mask=square), None)
            if reply:
                yield Explanation(
                    move, "shelter_pawn_captures_intruding_pawn_under_queen_cover",
                    ("The shelter pawn takes the intruding pawn. The queen can recapture if a bishop takes back.",),
                    bindings=(("pawn", move.to_square), ("queen", reply.from_square)),
                    lines=((move, take, reply),),
                )


def flank_knight_threatens_undefended_pawn(context):
    board = context.board
    color = board.turn
    knights = board.pieces_mask(chess.KNIGHT, color)
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    edge = chess.BB_FILE_A | chess.BB_FILE_H
    for move in board.generate_legal_moves(from_mask=knights, to_mask=edge):
        if board.is_capture(move):
            continue
        square = move.to_square
        threats = chess.BB_KNIGHT_ATTACKS[square] & enemy_pawns & ~board.attacks_mask(move.from_square)
        if not threats:
            continue
        child = context.child(move)
        if any(child.generate_legal_captures(to_mask=chess.BB_SQUARES[square])):
            continue
        for pawn in chess.scan_forward(threats):
            if not child.attackers_mask(not color, pawn):
                yield Explanation(
                    move, "flank_knight_threatens_undefended_pawn",
                    ("The knight reaches the edge safely and attacks an undefended pawn.",),
                    bindings=(("knight", square), ("pawn", pawn)),
                    lines=((move,),),
                )


def knight_takes_pawn_with_tempo_against_rook(context):
    board = context.board
    color = board.turn
    knights = board.pieces_mask(chess.KNIGHT, color)
    enemy_rooks = board.pieces_mask(chess.ROOK, not color)
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    for move in board.generate_legal_captures(from_mask=knights, to_mask=enemy_pawns):
        landing = chess.BB_SQUARES[move.to_square]
        threatened = chess.BB_KNIGHT_ATTACKS[move.to_square] & enemy_rooks
        if not threatened:
            continue
        child = context.child(move)
        if not any(child.generate_legal_captures(to_mask=landing)):
            yield Explanation(
                move, "knight_takes_pawn_with_tempo_against_rook",
                ("The knight wins the pawn and attacks an opposing rook.",),
                bindings=(("knight", move.to_square), ("opposing_rook", chess.lsb(threatened))),
                lines=((move,),),
            )


def knight_blocks_pawn_and_covers_rook(context):
    board = context.board
    color = board.turn
    forward = 8 if color else -8
    center = (chess.BB_D4 | chess.BB_E4) if color else (chess.BB_D5 | chess.BB_E5)
    pawns = board.pieces_mask(chess.PAWN, color)
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    knights = board.pieces_mask(chess.KNIGHT, color)
    rooks = board.pieces_mask(chess.ROOK, color)
    for move in board.generate_legal_moves(from_mask=knights, to_mask=center):
        landing = move.to_square
        blocked = landing + forward
        covered = chess.BB_KNIGHT_ATTACKS[landing] & rooks & ~board.attacks_mask(move.from_square)
        if board.is_capture(move) or not covered or not enemy_pawns & chess.BB_SQUARES[blocked]:
            continue
        child = context.child(move)
        support = child.attackers_mask(color, landing) & pawns
        if not support:
            continue
        yield Explanation(
            move, "knight_blocks_pawn_and_covers_rook",
            ("The knight takes a pawn-supported central square, blocks an opposing pawn and guards a rook.",),
            bindings=(("knight", landing), ("rook", chess.lsb(covered)), ("blocked_pawn", blocked)),
            lines=((move,),),
        )


def knight_joins_rook_attack_on_bishop(context):
    board = context.board
    color = board.turn
    rooks = board.pieces_mask(chess.ROOK, color)
    knights = board.pieces_mask(chess.KNIGHT, color)
    bishops = board.pieces_mask(chess.BISHOP, not color)
    if rooks.bit_count() < 2 or not bishops:
        return
    for bishop in chess.scan_forward(bishops):
        for rook in chess.scan_forward(board.attackers_mask(color, bishop) & rooks):
            file = chess.BB_FILES[chess.square_file(rook)]
            backing = board.attackers_mask(color, rook) & rooks & file
            if not backing:
                continue
            for move in board.generate_legal_moves(from_mask=knights, to_mask=chess.BB_KNIGHT_ATTACKS[bishop]):
                if board.is_capture(move):
                    continue
                child = context.child(move)
                if not child.attackers_mask(color, rook) & backing:
                    continue
                if any(child.generate_legal_captures(to_mask=chess.BB_SQUARES[move.to_square])):
                    continue
                yield Explanation(
                    move, "knight_joins_rook_attack_on_bishop",
                    ("The knight joins the front rook's attack on a bishop and keeps the two rooks connected.",),
                    bindings=(("knight", move.to_square), ("bishop", bishop), ("attacking_rook", rook)),
                    lines=((move,),),
                )


def pawn_captures_opening_rook_attack(board, target):
    color = board.turn
    own_pawns = board.pieces_mask(chess.PAWN, color)
    own_knights = board.pieces_mask(chess.KNIGHT, color)
    enemy_rooks = board.pieces_mask(chess.ROOK, not color)
    for move in board.generate_legal_captures(from_mask=own_pawns, to_mask=target):
        source_file = chess.BB_FILES[chess.square_file(move.from_square)]
        if not (enemy_rooks & source_file and own_knights & source_file):
            continue
        child = play(board, move)
        for take in child.generate_legal_captures(from_mask=enemy_rooks & source_file,
                                                 to_mask=own_knights & source_file):
            if not chess.between(take.from_square, take.to_square) & chess.BB_SQUARES[move.from_square]:
                continue
            if not any(play(child, take).generate_legal_captures(to_mask=chess.BB_SQUARES[take.to_square])):
                yield move, take


def knight_exchange_exploits_pawn_screen(context):
    board = context.board
    color = board.turn
    knights = board.pieces_mask(chess.KNIGHT, color)
    enemy_bishops = board.pieces_mask(chess.BISHOP, not color)
    for move in board.generate_legal_captures(from_mask=knights, to_mask=enemy_bishops):
        target = chess.BB_SQUARES[move.to_square]
        for reply, take in pawn_captures_opening_rook_attack(context.child(move), target):
            yield Explanation(
                move, "knight_exchange_exploits_pawn_screen",
                ("The knight can take the bishop. If a pawn recaptures, a rook wins the knight behind it.",),
                bindings=(("opening_pawn", reply.from_square), ("rook_target", take.to_square)),
                lines=((move, reply, take),),
            )


def knight_recaptures_without_opening_rook_line(context):
    board = context.board
    enemy_knights = board.pieces_mask(chess.KNIGHT, not board.turn)
    for alternative, take in pawn_captures_opening_rook_attack(board, enemy_knights):
        move = chess.Move(take.to_square, alternative.to_square)
        if move not in board.legal_moves:
            continue
        yield Explanation(
            move, "knight_recaptures_without_opening_rook_line",
            ("The knight can capture and keep the pawn on its file.",
             "Taking with the pawn would expose the knight to a rook capture."),
            bindings=(("knight", move.from_square), ("screen", alternative.from_square), ("rook", take.from_square)),
            lines=((move,), (alternative, take)),
        )
        yield Explanation(
            alternative, "pawn_capture_exposes_knight_to_rook",
            ("The pawn opens the rook's line to a knight that can capture on the same square itself.",),
            lines=((alternative, take), (move,)),
        )


def knight_removes_pawn_defending_rook_target(context):
    board = context.board
    color = board.turn
    knights = board.pieces_mask(chess.KNIGHT, color)
    enemy_knights = board.pieces_mask(chess.KNIGHT, not color)
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    rooks = board.pieces_mask(chess.ROOK, color)
    for move in board.generate_legal_captures(from_mask=knights, to_mask=enemy_pawns):
        guarded = chess.BB_PAWN_ATTACKS[not color][move.to_square] & enemy_knights
        if not guarded:
            continue
        child = context.child(move)
        for reply in child.generate_legal_captures(
                from_mask=enemy_knights & ~guarded, to_mask=chess.BB_SQUARES[move.to_square]):
            after_reply = play(child, reply)
            for take in after_reply.generate_legal_captures(from_mask=rooks, to_mask=guarded):
                capture_square = chess.BB_SQUARES[take.to_square]
                if not any(play(after_reply, take).generate_legal_captures(to_mask=capture_square)):
                    yield Explanation(
                        move, "knight_removes_pawn_defending_rook_target",
                        ("The knight removes the pawn defending a rook target.",
                         "If the other knight recaptures, the rook wins the newly undefended knight."),
                        bindings=(("pawn", move.to_square), ("rook_target", take.to_square)),
                        lines=((move, reply, take),),
                    )


def queen_backs_knight_attacking_multiple_targets(context):
    board = context.board
    color = board.turn
    knights = board.pieces_mask(chess.KNIGHT, color)
    queens = board.pieces_mask(chess.QUEEN, color)
    bishops = board.pieces_mask(chess.BISHOP, not color)
    pawn_files = chess.BB_FILE_A | chess.BB_FILE_D | chess.BB_FILE_E | chess.BB_FILE_H
    pawns = board.pieces_mask(chess.PAWN, not color) & pawn_files
    if not all((knights, queens, pawns)):
        return
    for move in board.generate_legal_moves(from_mask=knights):
        if board.is_capture(move):
            continue
        square = move.to_square
        targets = chess.BB_KNIGHT_ATTACKS[square] & (pawns | bishops)
        if targets.bit_count() < 2:
            continue
        child = context.child(move)
        support = child.attackers_mask(color, square) & queens
        if support and not any(child.generate_legal_captures(to_mask=chess.BB_SQUARES[square])):
            yield Explanation(
                move, "queen_backs_knight_attacking_multiple_targets",
                ("A queen-backed knight attacks several opposing pieces or pawns.",),
                bindings=(("knight", square), ("covering_queen", chess.lsb(support))),
                lines=((move,),),
            )


def knight_retreats_to_guard_two_pawns(context):
    board = context.board
    color = board.turn
    pawns = board.pieces_mask(chess.PAWN, color)
    knights = board.pieces_mask(chess.KNIGHT, color)
    enemy_knights = board.pieces_mask(chess.KNIGHT, not color)
    center = chess.BB_D4 | chess.BB_E4 | chess.BB_D5 | chess.BB_E5
    enemy_center_pawns = board.pieces_mask(chess.PAWN, not color) & center
    if any(board.generate_legal_captures(from_mask=pawns, to_mask=enemy_center_pawns)):
        return
    for move in board.generate_legal_moves(from_mask=knights):
        if (move.to_square > move.from_square) == color or board.is_capture(move):
            continue
        defended = chess.BB_KNIGHT_ATTACKS[move.to_square] & pawns
        for pawn in chess.scan_forward(defended & center):
            peers = defended & chess.BB_RANKS[chess.square_rank(pawn)] & ~chess.BB_SQUARES[pawn]
            if not peers or not board.attackers_mask(not color, pawn) & enemy_knights:
                continue
            child = context.child(move)
            if not any(child.generate_legal_captures(to_mask=chess.BB_SQUARES[move.to_square])):
                yield Explanation(
                    move, "knight_retreats_to_guard_two_pawns",
                    ("The knight retreats to cover an attacked central pawn and a second pawn on its rank.",),
                    bindings=(("knight", move.to_square), ("central_pawn", pawn),
                              ("second_pawn", chess.lsb(peers))),
                    lines=((move,),),
                )


def knight_captures_knight_forking_rook(context):
    board = context.board
    color = board.turn
    knights = board.pieces_mask(chess.KNIGHT, color)
    opposing_knights = board.pieces_mask(chess.KNIGHT, not color)
    rooks = board.pieces_mask(chess.ROOK, color)
    enemy_rooks = board.pieces_mask(chess.ROOK, not color)
    for move in board.generate_legal_captures(from_mask=knights, to_mask=opposing_knights):
        attacks = chess.BB_KNIGHT_ATTACKS[move.to_square]
        if not (attacks & chess.BB_SQUARES[move.from_square] and attacks & rooks):
            continue
        child = context.child(move)
        others = knights & ~chess.BB_SQUARES[move.from_square]
        for reply in child.generate_legal_captures(
                from_mask=enemy_rooks, to_mask=others | chess.BB_SQUARES[move.to_square]):
            yield Explanation(
                move, "knight_captures_knight_forking_rook",
                ("The knight removes the fork on itself and its rook. The opposing rook can still take a knight.",),
                bindings=(("forking_knight", move.to_square), ("threatened_rook", chess.lsb(attacks & rooks))),
                lines=((move, reply),),
            )


def rook_capture_unmasks_attack_on_knight(context):
    board = context.board
    color = board.turn
    rooks = board.pieces_mask(chess.ROOK, color)
    knights = board.pieces_mask(chess.KNIGHT, not color)
    if rooks.bit_count() < 2 or knights.bit_count() < 2:
        return
    for move in board.generate_legal_captures(from_mask=rooks, to_mask=knights):
        source, target = move.from_square, move.to_square
        file = chess.BB_FILES[chess.square_file(source)]
        if chess.BB_SQUARES[target] & file:
            continue
        child = context.child(move)
        if any(child.generate_legal_captures(to_mask=chess.BB_SQUARES[target])):
            continue
        for rook in chess.scan_forward(rooks & file & ~chess.BB_SQUARES[source]):
            threats = (child.attacks_mask(rook) & ~board.attacks_mask(rook)) & knights & file
            if threats:
                yield Explanation(
                    move, "rook_capture_unmasks_attack_on_knight",
                    ("The front rook wins one knight and clears the file for the rear rook to attack the other.",),
                    bindings=(("captured_knight", target), ("rear_rook", rook),
                              ("attacked_knight", chess.lsb(threats))),
                    lines=((move,),),
                )


def rook_guards_pawn_and_attacks_its_opponent(context):
    board = context.board
    color = board.turn
    rooks = board.pieces_mask(chess.ROOK, color)
    enemy_rooks = board.pieces_mask(chess.ROOK, not color)
    pawns = board.pieces_mask(chess.PAWN, color)
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    edge = chess.BB_FILE_A | chess.BB_FILE_H
    if not all((rooks, enemy_rooks, pawns & edge, enemy_pawns & edge)):
        return
    for move in board.generate_legal_moves(from_mask=rooks, to_mask=edge):
        if board.is_capture(move):
            continue
        square = move.to_square
        child = context.child(move)
        line = child.attacks_mask(square) & chess.BB_FILES[chess.square_file(square)]
        if not (line & pawns and line & enemy_pawns):
            continue
        if any(child.generate_legal_captures(to_mask=chess.BB_SQUARES[square])):
            continue
        for take in child.generate_legal_captures(from_mask=enemy_rooks, to_mask=line & pawns):
            reply = chess.Move(square, take.to_square)
            if reply in play(child, take).legal_moves:
                yield Explanation(
                    move, "rook_guards_pawn_and_attacks_its_opponent",
                    ("The rook guards its pawn against the opposing rook and attacks the enemy pawn on the same file.",),
                    bindings=(("rook", square), ("guarded_pawn", take.to_square),
                              ("attacked_pawn", chess.lsb(line & enemy_pawns))),
                    lines=((move, take, reply),),
                )


def bishop_takes_pawn_under_rook_cover(context):
    board = context.board
    color = board.turn
    bishops = board.pieces_mask(chess.BISHOP, color)
    rooks = board.pieces_mask(chess.ROOK, color)
    enemy_rooks = board.pieces_mask(chess.ROOK, not color)
    enemy_pawns = board.pieces_mask(chess.PAWN, not color)
    edge = chess.BB_FILE_A | chess.BB_FILE_H
    king = board.king(not color)
    home_rank = chess.BB_RANK_8 if color else chess.BB_RANK_1
    if (king is None or rooks.bit_count() < 2 or not (enemy_rooks and enemy_pawns & edge)
            or not home_rank & chess.BB_SQUARES[king]):
        return
    for move in board.generate_legal_captures(from_mask=bishops, to_mask=enemy_pawns & edge):
        square = move.to_square
        target = chess.BB_SQUARES[square]
        file = chess.BB_FILES[chess.square_file(square)]
        alternatives = tuple(board.generate_legal_captures(from_mask=rooks & file, to_mask=target))
        child = context.child(move)
        if not alternatives or child.is_check():
            continue
        advance = child.copy(stack=False)
        advance.turn = color
        advance.ep_square = None
        entry = next((check for check in advance.generate_legal_moves(
            from_mask=rooks & ~file, to_mask=child.attacks_mask(square) & home_rank)
            if advance.gives_check(check)), None)
        if entry is None:
            continue
        for take in child.generate_legal_captures(from_mask=enemy_rooks & file, to_mask=target):
            after = play(child, take)
            for rook_capture in alternatives:
                reply = chess.Move(rook_capture.from_square, square)
                if reply in after.legal_moves:
                    yield Explanation(
                        move, "bishop_takes_pawn_under_rook_cover",
                        ("The bishop takes the pawn under rook cover.",
                         "The bishop also supports an entry square for the other rook on the back rank."),
                        bindings=(("bishop", square), ("covering_rook", reply.from_square),
                                  ("entry_square", entry.to_square)),
                        lines=((move, take, reply),),
                    )


def rook_trades_with_invader_on_edge_file(context):
    board = context.board
    color = board.turn
    rooks = board.pieces_mask(chess.ROOK, color)
    enemy_rooks = board.pieces_mask(chess.ROOK, not color)
    enemy_bishops = board.pieces_mask(chess.BISHOP, not color)
    edge = chess.BB_FILE_A | chess.BB_FILE_H
    home_rank = chess.BB_RANK_1 if color else chess.BB_RANK_8
    for move in board.generate_legal_captures(from_mask=rooks & edge & home_rank, to_mask=enemy_rooks & edge):
        if chess.square_file(move.from_square) != chess.square_file(move.to_square):
            continue
        child = context.child(move)
        for reply in child.generate_legal_captures(
                from_mask=enemy_bishops, to_mask=chess.BB_SQUARES[move.to_square]):
            yield Explanation(
                move, "rook_trades_with_invader_on_edge_file",
                ("The rook trades off the opposing rook that has invaded its file.",),
                bindings=(("invading_rook", move.to_square), ("opposing_bishop", reply.from_square)),
                lines=((move, reply),),
            )


def supported_knight_attacks_bishop_in_center(context):
    board = context.board
    color = board.turn
    forward = 8 if color else -8
    near_center = (chess.BB_D4 | chess.BB_E4) if color else (chess.BB_D5 | chess.BB_E5)
    far_center = (chess.BB_D5 | chess.BB_E5) if color else (chess.BB_D4 | chess.BB_E4)
    central_pawns = board.pieces_mask(chess.PAWN, not color) & far_center
    knights = board.pieces_mask(chess.KNIGHT, color)
    bishops = board.pieces_mask(chess.BISHOP, not color)
    queens = board.pieces_mask(chess.QUEEN, color)
    if not central_pawns or not bishops or not queens:
        return
    for move in board.generate_legal_moves(from_mask=knights, to_mask=near_center):
        landing = move.to_square
        pawn = landing + forward
        if not chess.BB_SQUARES[pawn] & central_pawns:
            continue
        attacked_bishops = chess.BB_KNIGHT_ATTACKS[landing] & bishops
        if not attacked_bishops:
            continue
        child = context.child(move)
        for queen in child.attackers(color, landing) & queens:
            if (chess.square_file(queen) == chess.square_file(landing)
                    or chess.square_rank(queen) == chess.square_rank(landing)):
                continue
            yield Explanation(
                move, "supported_knight_attacks_bishop_in_center",
                ("A queen on a diagonal backs the knight on a central square.",
                 "The knight blocks the opposing pawn ahead and attacks a bishop."),
                bindings=(("knight", landing), ("queen", queen), ("opposing_pawn", pawn),
                          ("bishop", chess.lsb(attacked_bishops))),
                lines=((move,),),
            )


# Tested-by: test_reasoning.MechanicsTests.test_absolute_pin_distinguishes_geometry_from_legal_recapture
def captures_against_pinned_defenders(context):
    board = context.board
    for move in board.generate_legal_captures():
        if board.piece_type_at(move.to_square) not in (chess.KNIGHT, chess.BISHOP, chess.ROOK):
            continue
        if board.piece_type_at(move.from_square) not in (chess.PAWN, chess.KNIGHT, chess.BISHOP, chess.ROOK):
            continue
        child = context.child(move)
        if child.is_check():
            continue
        target = chess.BB_SQUARES[move.to_square]
        defenders = [
            reply.from_square for reply in child.generate_pseudo_legal_captures(to_mask=target)
            if child.is_pinned(child.turn, reply.from_square)
        ]
        if defenders:
            roles = tuple(("pinned_defender", square) for square in sorted(set(defenders)))
            squares = ", ".join(chess.square_name(square) for _, square in roles)
            yield Explanation(move, "pinned_piece_attacks_capture_square",
                              (f"The apparent defenders on {squares} are pinned to their king.",),
                              bindings=roles)
            if any(child.generate_legal_captures(to_mask=target)):
                continue
            yield Explanation(
                move, "capture_against_pin",
                (f"The apparent defenders on {squares} are pinned to their king.",
                 "There is no legal recapture on the destination."),
                ((move,),), Strength.NO_IMMEDIATE_RECAPTURE,
                roles,
            )
