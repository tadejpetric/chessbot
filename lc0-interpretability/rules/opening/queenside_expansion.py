"""Queenside space gains against a bishop and subsequent development."""

import chess

from ..core import Context, Explanation
from ..geometry import exchange_on, material_gain, play
from ..queries import CENTER, EDGE_FILES, double_pawn_advances, moves_by
from ..registry import rule


@rule(when=double_pawn_advances)
def supported_flank_tempo(context):
    board = context.board
    us = board.turn
    for end, move in context.query(double_pawn_advances).items():
        targets = chess.BB_PAWN_ATTACKS[us][end] & board.pieces_mask(chess.BISHOP, not us)
        if targets and board.attackers_mask(us, end) & board.pawns and chess.BB_SQUARES[end] & chess.BB_FILE_B:
            yield Explanation(move, "supported_flank_push_chases_bishop",
                              ("A two-square flank push attacks a bishop under pawn protection.",),
                              bindings=(("bishop", chess.lsb(targets)),))


@rule(moves=moves_by(chess.BISHOP, capture=False))
def chased_bishop_returns_to_center(context, moves):
    board = context.board
    us = board.turn
    third = chess.BB_RANK_3 if us else chess.BB_RANK_6
    for move in moves:
        start, end = move.from_square, move.to_square
        if (not chess.BB_SQUARES[end] & third & (chess.BB_FILE_D | chess.BB_FILE_E)
                or context.captures_on_landing(move)):
            continue
        target = context.child(move).attacks_mask(end) & board.pieces_mask(chess.PAWN, not us)
        if not target & (chess.BB_FILE_H | chess.BB_FILE_A):
            continue
        if board.attackers_mask(not us, start) & (board.pawns | board.knights):
            yield Explanation(move, "chased_bishop_retreats_toward_shelter_pawn",
                              ("The bishop evades a pawn or knight and keeps a diagonal to an enemy edge pawn.",),
                              bindings=(("bishop", end),))


@rule(moves=moves_by(chess.PAWN, capture=False, from_mask=chess.BB_FILE_A))
def edge_pawn_reinforces_expansion(context, moves):
    board = context.board
    us = board.turn
    fourth = chess.BB_RANK_4 if us else chess.BB_RANK_5
    for move in moves:
        backed = chess.BB_PAWN_ATTACKS[us][move.to_square] & board.pieces_mask(chess.PAWN, us) & fourth
        if backed and board.attackers_mask(us, chess.lsb(backed)) & board.pawns:
            yield Explanation(move, "edge_pawn_adds_second_support_to_expansion",
                              ("The a-pawn adds a second pawn defender to the advanced b-pawn.",),
                              bindings=(("pawn", chess.lsb(backed)),))


@rule(moves=moves_by(chess.BISHOP, from_mask=chess.BB_BACKRANKS, capture=False))
def bishop_develops_behind_expansion(context, moves):
    board = context.board
    us = board.turn
    fourth = chess.BB_RANK_4 if us else chess.BB_RANK_5
    advanced = board.pieces_mask(chess.PAWN, us) & fourth & chess.BB_FILE_B
    if not advanced or not board.attackers_mask(not us, chess.lsb(advanced)) & board.pawns:
        return
    for move in moves:
        if chess.BB_SQUARES[move.to_square] & chess.BB_FILE_B & (chess.BB_RANK_2 if us else chess.BB_RANK_7):
            yield Explanation(move, "bishop_develops_behind_contested_b_pawn",
                              ("The bishop uses the square vacated by a b-pawn under pawn pressure.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.PAWN, capture=False, to_mask=CENTER))
def build_center_with_tempo_threat(context, moves):
    board = context.board
    us = board.turn
    forward = 8 if us else -8
    for move in moves:
        end = move.to_square
        if end - move.from_square != forward or board.piece_at(end + forward):
            continue
        if any(board.attackers_mask(not us, pawn) & board.pawns
               for pawn in chess.scan_forward(board.pieces_mask(chess.PAWN, us))):
            continue
        if not board.attackers_mask(us, end) & board.bishops:
            continue
        knights = chess.BB_PAWN_ATTACKS[us][end + forward] & board.pieces_mask(chess.KNIGHT, not us)
        if knights and board.pieces_mask(chess.PAWN, us) & CENTER & chess.BB_RANKS[chess.square_rank(end)]:
            yield Explanation(move, "bishop_backs_center_pair_threatening_knight",
                              ("With no pawn clashes elsewhere, the bishop backs a central pair threatening a further push against a knight.",),
                              bindings=(("knight", chess.lsb(knights)),))


@rule()
def castle_away_from_wing_clash(context):
    board = context.board
    us = board.turn
    for move in board.generate_castling_moves():
        if not board.is_kingside_castling(move):
            continue
        child = context.child(move)
        for pawn in chess.scan_forward(board.pieces_mask(chess.PAWN, not us) & chess.BB_FILE_B):
            if not board.attackers_mask(us, pawn) & board.pawns & chess.BB_FILE_A:
                continue
            for push in child.generate_legal_moves(from_mask=chess.BB_SQUARES[pawn]):
                if child.is_capture(push):
                    continue
                targets = chess.BB_PAWN_ATTACKS[not us][push.to_square] & board.pieces_mask(chess.KNIGHT, us)
                if targets:
                    yield Explanation(move, "castles_away_from_queenside_pawn_clash",
                                      ("The king castles away from a queenside clash where the b-pawn can chase a knight.",),
                                      bindings=(("knight", chess.lsb(targets)),), lines=((move, push),))


def supported_edge_break(context):
    """Expand on a contested rook file with enough cover for the exchanges."""
    board = context.board
    us = board.turn
    for end, move in context.query(double_pawn_advances).items():
        if not chess.BB_SQUARES[end] & EDGE_FILES:
            continue
        adjacent = end + (1 if chess.square_file(end) == 0 else -1)
        if board.piece_at(adjacent) != chess.Piece(chess.PAWN, us):
            continue
        child = context.child(move)
        file = chess.BB_FILES[chess.square_file(end)]
        cover = child.attackers_mask(us, end)
        if not (cover & file & board.rooks and cover & board.queens & chess.BB_DIAG_ATTACKS[end][0]):
            continue
        if exchange_on(child, end)[0]:
            continue
        for take in child.generate_legal_captures(from_mask=child.rooks & file, to_mask=chess.BB_SQUARES[end]):
            after = play(child, take)
            for back in after.generate_legal_captures(from_mask=after.rooks & file, to_mask=chess.BB_SQUARES[end]):
                cost, replies = exchange_on(play(after, back), end)
                if material_gain(after, back) - cost > material_gain(child, take):
                    yield move, take, back, *replies


@rule(when=double_pawn_advances)
def rook_and_queen_cover_edge_push(context):
    for line in supported_edge_break(context):
        yield Explanation(line[0], "rook_and_queen_cover_edge_expansion_on_contested_file",
                          ("The edge pawn joins its neighbor abreast. Both rook and queen"
                           " cover it, so taking it with the opposing rook loses material.",),
                          lines=(line,))


@rule(moves=moves_by(chess.PAWN, capture=True))
def choose_recapture_preserving_rook_file(context, moves):
    for outside in moves:
        if not chess.BB_SQUARES[outside.from_square] & EDGE_FILES:
            continue
        for inside in moves:
            if inside == outside or inside.to_square != outside.to_square:
                continue
            for line in supported_edge_break(Context(context.child(outside))):
                if chess.square_file(line[0].to_square) == chess.square_file(outside.from_square):
                    yield Explanation(inside, "inside_pawn_recaptures_avoiding_opposing_rook_pawn_expansion",
                                      ("Both pawns can recapture. Moving the outer pawn opens a rook file"
                                       " where the opposing pawn pair can advance under rook and queen cover.",),
                                      lines=((inside,), (outside, *line)))
