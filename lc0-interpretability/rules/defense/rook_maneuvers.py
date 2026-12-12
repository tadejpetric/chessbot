"""Rook maneuvers."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import moves_by
from ..registry import rule


@rule(moves=moves_by(chess.ROOK))
def rook_lifts_to_guard_pawn_attacked_by_knight(context, moves):
    board = context.board
    color = board.turn
    pawns = board.pieces_mask(chess.PAWN, color)
    knights = board.pieces_mask(chess.KNIGHT, not color)
    forward = 8 if color else -8
    if not knights or pawns.bit_count() < 3:
        return
    for move in moves:
        source, target = move.from_square, move.to_square
        if chess.square_file(source) != chess.square_file(target) or (target - source) * forward <= 0:
            continue
        ahead = target + forward
        if not 0 <= ahead < 64 or not pawns & chess.BB_SQUARES[ahead]:
            continue
        side_pawns = pawns & chess.BB_KING_ATTACKS[target] & chess.BB_RANKS[chess.square_rank(target)]
        if side_pawns.bit_count() != 2:
            continue
        undefended = chess.SquareSet(pawn for pawn in chess.scan_forward(side_pawns)
                                    if not board.attackers_mask(color, pawn))
        child = context.child(move)
        for take in child.generate_legal_captures(from_mask=knights, to_mask=int(undefended)):
            reply = chess.Move(target, take.to_square)
            if reply in play(child, take).legal_moves:
                yield Explanation(
                    move, "rook_lifts_to_guard_pawn_attacked_by_knight",
                    ("The rook guards the attacked pawn from the side while staying behind its own file's pawn.",),
                    bindings=(("rook", target), ("pawn", take.to_square), ("attacking_knight", take.from_square)),
                    lines=((move, take, reply),),
                )


@rule(moves=moves_by(chess.ROOK))
def rook_lifts_to_cover_knight_on_screened_file(context, moves):
    board = context.board
    color = board.turn
    rooks = board.pieces_mask(chess.ROOK, color)
    pawns = board.pieces_mask(chess.PAWN, color)
    knights = board.pieces_mask(chess.KNIGHT, color)
    bishops = board.pieces_mask(chess.BISHOP, color)
    enemy_rooks = board.pieces_mask(chess.ROOK, not color)
    enemy_knights = board.pieces_mask(chess.KNIGHT, not color)
    if not all((rooks, pawns, knights, enemy_rooks, enemy_knights)):
        return
    forward = 8 if color else -8
    for move in moves:
        source, landing = move.from_square, move.to_square
        if landing - source != forward or board.is_capture(move):
            continue
        child = context.child(move)
        line = child.attacks_mask(landing)
        if not (line & pawns & chess.BB_FILES[chess.square_file(landing)]):
            continue
        for knight in chess.scan_forward(line & knights & chess.BB_RANKS[chess.square_rank(landing)]):
            file = chess.BB_FILES[chess.square_file(knight)]
            for rook in chess.scan_forward(enemy_rooks & file):
                screen = chess.between(rook, knight) & board.occupied
                if screen.bit_count() != 1 or not screen & pawns:
                    continue
                pawn = chess.lsb(screen)
                if not board.attackers_mask(not color, pawn) & enemy_knights:
                    continue
                if context.captures_on_landing(move):
                    continue
                yield Explanation(
                    move, "rook_lifts_to_cover_knight_on_screened_file",
                    ("The rook stays behind its pawn and covers the knight behind the contested pawn screen.",),
                    bindings=(("rook", landing), ("knight", knight), ("screen", pawn), ("opposing_rook", rook)),
                    lines=((move,),),
                )
                for exchange in child.generate_legal_captures(from_mask=enemy_knights, to_mask=bishops):
                    after_exchange = play(child, exchange)
                    recapture = chess.Move(pawn, exchange.to_square)
                    if recapture not in after_exchange.legal_moves:
                        continue
                    rook_capture = chess.Move(rook, knight)
                    if rook_capture in play(after_exchange, recapture).legal_moves:
                        yield Explanation(
                            move, "rook_covers_knight_before_bishop_exchange_opens_file",
                            ("The rook adds a defender to a knight that would come under attack if the pawn "
                             "left its file to recapture after a bishop exchange.",),
                            lines=((move, exchange, recapture, rook_capture),),
                        )


@rule()
def rook_retreats_from_bishop_along_contested_file(context):
    board = context.board
    color = board.turn
    rooks = board.pieces_mask(chess.ROOK, color)
    bishops = board.pieces_mask(chess.BISHOP, not color)
    knights = board.pieces_mask(chess.KNIGHT, color)
    pawns = board.pieces_mask(chess.PAWN, not color)
    if rooks.bit_count() < 2 or not all((bishops, knights, pawns)) or board.is_check():
        return
    attacks = {rook: [] for rook in chess.scan_forward(rooks)
               if board.attackers_mask(not color, rook) & bishops}
    opponent = board.copy(stack=False)
    opponent.turn = not color
    opponent.ep_square = None
    for threat in opponent.generate_legal_moves(from_mask=bishops):
        if not opponent.is_capture(threat):
            for rook in play(opponent, threat).attacks(threat.to_square) & rooks:
                attacks.setdefault(rook, []).append(threat)
    for source, threats in attacks.items():
        file = chess.BB_FILES[chess.square_file(source)]
        retreats = sorted(board.generate_legal_moves(from_mask=chess.BB_SQUARES[source], to_mask=file),
                          key=lambda move: move.to_square, reverse=not color)
        for move in retreats:
            landing = move.to_square
            if (landing > source) == color or board.is_capture(move):
                continue
            child = context.child(move)
            backing = child.attackers_mask(color, landing) & rooks & ~chess.BB_SQUARES[source]
            landing_mask = chess.BB_SQUARES[landing]
            if not backing or any(child.generate_legal_captures(to_mask=landing_mask)):
                continue
            if any(threat in child.legal_moves and play(child, threat).attacks_mask(threat.to_square) & landing_mask
                   for threat in threats):
                continue
            targets = child.attacks_mask(landing) & file & pawns
            pawn = next((pawn for pawn in chess.scan_forward(targets)
                         if child.attackers_mask(color, pawn) & knights), None)
            if pawn is not None:
                yield Explanation(
                    move, "rook_retreats_from_bishop_along_contested_file",
                    ("The rook steps out of the bishop's reach or preempts its attack.",
                     "The other rook covers the retreat and pressure remains on the pawn attacked by the knight."),
                    bindings=(("rook", landing), ("supporting_rook", chess.lsb(backing)), ("pawn", pawn)),
                    lines=((move,),),
                )
                break
