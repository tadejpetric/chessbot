"""King safety."""

import chess

from .center_support import pawn_challenges_piece_in_own_center
from ..core import Explanation
from ..geometry import play
from ..queries import CENTER
from ..registry import rule


@rule()
def castles_behind_pawn_shelter(context):
    board = context.board
    color = board.turn
    shelter_ranks = (chess.BB_RANK_2 | chess.BB_RANK_3) if color else (chess.BB_RANK_6 | chess.BB_RANK_7)
    shelter = board.pieces_mask(chess.PAWN, color) & shelter_ranks
    for move in board.generate_castling_moves():
        child = context.child(move)
        king = child.king(color)
        file = chess.square_file(king)
        if not board.is_check():
            passed = play(board, chess.Move.null())
            knights = board.pieces_mask(chess.KNIGHT, not color)
            for entry in passed.generate_legal_moves(from_mask=knights):
                if passed.gives_check(entry) and not any(
                        child.gives_check(reply) for reply in child.generate_legal_moves(from_mask=knights)):
                    yield Explanation(
                        move, "castling_takes_king_out_of_knight_check",
                        ("Castling moves the king away from an opposing knight's available checks.",),
                        bindings=(("king", king), ("knight", entry.from_square)),
                        lines=((move,),),
                    )
        if board.is_queenside_castling(move) and board.has_kingside_castling_rights(color):
            rook = king + 1
            rook_file = chess.BB_FILES[chess.square_file(rook)]
            queen_line = child.attacks_mask(rook) & child.pieces_mask(chess.QUEEN, color) & rook_file
            opposed = board.pieces_mask(chess.QUEEN, not color) & rook_file
            if shelter & chess.BB_FILES[file - 1] and queen_line and opposed:
                yield Explanation(
                    move, "queenside_castling_connects_rook_and_queen",
                    ("Long castling keeps the b-pawn shelter and places the rook behind the queen on a contested file.",),
                    bindings=(("rook", rook), ("queen", chess.lsb(queen_line)), ("opposing_queen", chess.lsb(opposed))),
                    lines=((move,),),
                )
        if all(shelter & chess.BB_FILES[nearby] for nearby in range(file - 1, file + 2)):
            yield Explanation(
                move, "castles_behind_pawn_shelter",
                ("Castling brings the king behind nearby friendly pawns on its file and both adjoining files.",),
                bindings=(("king", king),),
                lines=((move,),),
            )
            pawns = board.pieces_mask(chess.PAWN, color)
            enemy_pawns = board.pieces_mask(chess.PAWN, not color)
            for take in child.generate_legal_captures(from_mask=enemy_pawns, to_mask=pawns & CENTER):
                replied = play(child, take)
                for recapture in replied.generate_legal_captures(
                        from_mask=pawns, to_mask=chess.BB_SQUARES[take.to_square]):
                    yield Explanation(
                        move, "castling_keeps_pawn_recapture_in_center",
                        ("The king can castle while a friendly pawn remains able to recapture in the center.",),
                        bindings=(("king", king), ("central_pawn", take.to_square)),
                        lines=((move, take, recapture),),
                    )
            supported_capture = next(
                (match for match in pawn_challenges_piece_in_own_center(context)
                 if match.rule == "knight_backs_capture_in_own_center"), None
            )
            if supported_capture:
                yield Explanation(
                    move, "castling_leaves_supported_center_capture",
                    ("Castling postpones an immediate pawn capture in the center that a knight supports.",),
                    bindings=(("king", king), ("alternative_capture", supported_capture.move.to_square)),
                    lines=((move,), *supported_capture.lines),
                )


@rule()
def king_steps_behind_pawn_to_open_rook_lane(context):
    board = context.board
    color = board.turn
    king = board.king(color)
    if king is None or board.is_check():
        return
    home = chess.BB_RANK_1 if color else chess.BB_RANK_8
    if not chess.BB_SQUARES[king] & home:
        return
    rooks = board.pieces_mask(chess.ROOK, color) & home
    pawns = board.pieces_mask(chess.PAWN, color)
    queens = board.pieces(chess.QUEEN, not color)
    if rooks.bit_count() < 2:
        return
    forward = 8 if color else -8
    king_file = chess.BB_FILES[chess.square_file(king)]
    retreat = chess.Move(king, king + forward)
    if retreat not in board.legal_moves or not pawns & chess.BB_SQUARES[retreat.to_square + forward]:
        return
    child = context.child(retreat)
    for queen in queens:
        file = chess.BB_FILES[chess.square_file(queen)]
        if file & king_file:
            continue
        square = chess.lsb(file & home)
        if square not in child.attacks(queen):
            continue
        for rook in chess.scan_forward(child.attackers_mask(color, square) & rooks):
            if chess.between(rook, square) & board.occupied == chess.BB_SQUARES[king]:
                yield Explanation(
                    retreat, "king_steps_behind_pawn_to_open_rook_lane",
                    ("The king steps behind its pawn and frees a rook to contest the opposing queen's file.",),
                    bindings=(("king", retreat.to_square), ("rook", rook), ("entry_square", square)),
                    lines=((retreat,),),
                )


@rule()
def castles_with_central_knight(context):
    board = context.board
    knights = board.knights & CENTER
    if not knights:
        return
    for move in board.generate_castling_moves():
        if not board.pawns & chess.BB_FILE_E:
            yield Explanation(move, "castles_with_central_knight_on_open_king_file",
                              ("With a knight in the center and the king file cleared of central pawns, the king castles.",),
                              bindings=(("knight", chess.lsb(knights)),), lines=((move,),))
