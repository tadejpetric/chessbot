"""Lateral rook moves that draw a knight off a file and pressure the shelter."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import EDGE_FILES, moves_by
from ..registry import rule


def fifth_rank_rooks(board, color):
    rank = chess.BB_RANK_5 if color else chess.BB_RANK_4
    return board.pieces_mask(chess.ROOK, color) & rank


def knight_in_front_of_queen(board, rook, color):
    file = chess.BB_FILES[chess.square_file(rook)]
    knights = board.attacks_mask(rook) & file & board.pieces_mask(chess.KNIGHT, not color)
    for knight in chess.scan_forward(knights):
        for queen in chess.scan_forward(file & board.pieces_mask(chess.QUEEN, not color)):
            if chess.between(rook, queen) & board.occupied == chess.BB_SQUARES[knight]:
                yield knight, queen


@rule(moves=moves_by(chess.ROOK, capture=False))
def chased_rook_swings(context, moves):
    board = context.board
    us = board.turn
    rooks = fifth_rank_rooks(board, us)
    if not rooks:
        return
    for move in moves:
        start, end = move.from_square, move.to_square
        if not chess.BB_SQUARES[start] & rooks or chess.square_rank(start) != chess.square_rank(end):
            continue
        threats = board.attackers_mask(not us, start)
        if not threats & (board.pawns | board.knights) or context.captures_on_landing(move):
            continue
        child = context.child(move)
        if threats & board.pawns:
            for knight, queen in knight_in_front_of_queen(child, end, us):
                if child.attackers_mask(us, knight) & board.bishops:
                    yield Explanation(move, "rook_escapes_pawn_to_join_bishop_against_knight_in_front_of_queen",
                                      ("The rook evades the pawn and joins a bishop in attacking a knight in front of its queen.",),
                                      bindings=(("knight", knight), ("queen", queen)))
        if threats & board.knights:
            file = chess.BB_FILES[chess.square_file(end)]
            pawns = child.attacks_mask(end) & file & board.pieces_mask(chess.PAWN, not us)
            if pawns and file & board.pieces_mask(chess.KING, not us):
                yield Explanation(move, "rook_escapes_knight_to_attack_pawn_on_king_file",
                                  ("The rook evades the knight on the fifth rank and attacks a pawn on the king's file.",),
                                  bindings=(("pawn", chess.lsb(pawns)),))


@rule(moves=moves_by(chess.KNIGHT, capture=False))
def knight_and_rook_on_fifth(context, moves):
    board = context.board
    us = board.turn
    rooks = fifth_rank_rooks(board, not us)
    if not rooks:
        return
    for move in moves:
        start, end = move.from_square, move.to_square
        posts = chess.BB_KNIGHT_ATTACKS[end]
        for rook in chess.scan_forward(rooks):
            if chess.BB_SQUARES[rook] & posts:
                for knight, queen in knight_in_front_of_queen(board, rook, not us):
                    if knight != start and not context.captures_on_landing(move):
                        yield Explanation(move, "second_knight_chases_rook_pinning_knight_to_queen",
                                          ("The other knight chases the rook that lines up a knight and queen.",),
                                          bindings=(("rook", rook), ("knight", knight), ("queen", queen)))
            entry = rook + (-8 if us else 8)
            if not posts & chess.BB_SQUARES[entry] or chess.BB_SQUARES[end] & chess.BB_BACKRANKS:
                continue
            # A knight beside the attacked pawn already covers the
            # adjacent break square. T1 then favors bringing the rook over.
            if (chess.BB_SQUARES[entry] & board.pieces_mask(chess.PAWN, us)
                    and chess.BB_KING_ATTACKS[entry] & board.pieces_mask(chess.KNIGHT, us) & ~chess.BB_SQUARES[start]):
                continue
            child = context.child(move)
            for queen in chess.scan_forward(board.pieces_mask(chess.QUEEN, us)):
                opened = child.attacks_mask(queen) & ~board.attacks_mask(queen) & board.pieces_mask(chess.PAWN, not us)
                for pawn in chess.scan_forward(opened):
                    if child.is_attacked_by(not us, pawn) or exchange_on(child, end)[0]:
                        continue
                    if exposes_capture(board, child, start):
                        continue
                    yield Explanation(move, "knight_covers_rook_entry_and_uncovers_queen_attack_on_loose_pawn",
                                      ("The knight covers the rook's next step while uncovering an attack on a loose pawn.",),
                                      bindings=(("entry", entry), ("pawn", pawn)))


def exposes_capture(board, child, vacated):
    """Would an opened enemy diagonal win a pawn or piece, including by a second attacker?"""
    us = board.turn
    for bishop in board.pieces(chess.BISHOP, not us):
        exposed = child.attacks_mask(bishop) & ~board.attacks_mask(bishop) & child.occupied_co[us]
        for target in chess.scan_forward(exposed):
            if chess.between(bishop, target) & chess.BB_SQUARES[vacated] and exchange_on(child, target)[0]:
                return True
    return False


@rule(moves=moves_by(chess.PAWN, from_mask=EDGE_FILES, capture=False))
def pawn_joins_rook_break(context, moves):
    board = context.board
    us = board.turn
    rooks = fifth_rank_rooks(board, us)
    if not rooks:
        return
    for move in moves:
        end = move.to_square
        next_square = end + (8 if us else -8)
        if move.promotion or not chess.BB_KING_ATTACKS[next_square] & rooks:
            continue
        ready = play(context.child(move), chess.Move.null())
        push = chess.Move(end, next_square)
        if not ready.is_legal(push):
            continue
        after = play(ready, push)
        for rook in chess.scan_forward(rooks):
            targets = after.attacks_mask(rook) & chess.BB_PAWN_ATTACKS[us][next_square]
            for pawn in chess.scan_forward(targets & board.pieces_mask(chess.PAWN, not us)):
                take = chess.Move(pawn, next_square)
                back = chess.Move(rook, next_square)
                if after.is_legal(take) and play(after, take).is_legal(back):
                    yield Explanation(move, "outside_pawn_prepares_break_beside_fifth_rank_rook",
                                      ("A second push beside the rook would attack its pawn target. The rook could recapture there.",),
                                      bindings=(("rook", rook), ("target", pawn), ("break", next_square)))


@rule(moves=moves_by(chess.PAWN, capture=False, from_mask=chess.BB_FILE_B | chess.BB_FILE_G))
def prepare_supported_bishop_chase(context, moves):
    board = context.board
    us = board.turn
    bishops = board.pieces_mask(chess.BISHOP, us) & chess.BB_BACKRANKS
    queens = board.pieces_mask(chess.QUEEN, not us)
    if not bishops or not queens:
        return
    for move in moves:
        end = move.to_square
        child = context.child(move)
        if context.captures_on_landing(move) and exchange_on(child, end)[0]:
            continue
        for queen in chess.scan_forward(queens):
            # A bishop tempo would be less convincing if the opposing
            # queen could simply take an undefended pawn elsewhere.
            targets = child.attacks_mask(queen) & board.pieces_mask(chess.PAWN, us) & ~chess.BB_SQUARES[move.from_square]
            if not any(child.attackers_mask(us, pawn) & child.queens for pawn in chess.scan_forward(targets)):
                continue
            posts = child.attacks_mask(queen) & chess.BB_PAWN_ATTACKS[us][end] & ~child.occupied
            for post in chess.scan_forward(posts):
                dev = child.attackers_mask(us, post) & bishops
                if dev and chess.between(queen, end) & chess.BB_SQUARES[post]:
                    yield Explanation(move, "flank_pawn_supports_bishop_development_against_queen_on_diagonal",
                                      ("The pawn supports a bishop attack on the opposing queen. Our queen covers another pawn on its escape route.",),
                                      bindings=(("bishop", chess.lsb(dev)), ("post", post), ("queen", queen)))
