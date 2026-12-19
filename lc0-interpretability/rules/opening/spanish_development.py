"""Development around opposed king pawns and the knight defending them."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import CENTER, double_pawn_advances, moves_by
from ..registry import rule
from .spanish_center import contested_pawn_defenders


def opposed_king_pawns(context):
    board = context.board
    return (board.piece_at(chess.E4) == chess.Piece(chess.PAWN, chess.WHITE)
            and board.piece_at(chess.E5) == chess.Piece(chess.PAWN, chess.BLACK))


@rule(when=opposed_king_pawns)
def castle_in_knight_tension(context):
    board = context.board
    us = board.turn
    pawn = chess.E4 if us else chess.E5
    attackers = board.attackers_mask(not us, pawn) & board.knights
    if not attackers:
        return
    for move in board.generate_castling_moves():
        if not board.is_kingside_castling(move):
            continue
        child = context.child(move)
        for take in child.generate_legal_captures(from_mask=attackers, to_mask=chess.BB_SQUARES[pawn]):
            after = play(child, take)
            rook = child.king(us) - 1
            attack = chess.Move(rook, move.from_square)
            if (after.is_legal(attack) and not after.is_capture(attack)
                    and pawn in play(after, attack).attacks(attack.to_square)):
                yield Explanation(move, "castle_to_chase_knight_taking_king_pawn",
                                  ("After the knight takes the king pawn, the castling rook can attack it on the file.",),
                                  lines=((move, take, attack),))
        for target, knight in contested_pawn_defenders(board, not us):
            if (board.attackers_mask(us, knight) & board.bishops
                    and board.attackers_mask(us, pawn) & board.queens):
                yield Explanation(move, "castle_with_queen_guarding_center_and_bishop_on_defender",
                                  ("The queen guards the king pawn while the bishop pressures the other pawn's defender.",),
                                  bindings=(("defender", knight), ("target", target)))
        f_pawn = chess.F2 if us else chess.F7
        if (board.piece_at(f_pawn) == chess.Piece(chess.PAWN, us)
                and board.attackers_mask(not us, f_pawn) & board.bishops):
            yield Explanation(move, "castle_to_add_rook_cover_against_bishop_on_f_pawn",
                              ("The castling rook joins the king in guarding the f-pawn against the bishop.",),
                              bindings=(("pawn", f_pawn),))


@rule(when=opposed_king_pawns)
def bishop_development_against_queen_defense(context):
    board = context.board
    us = board.turn
    enemy_pawn = chess.E5 if us else chess.E4
    if not (board.attackers_mask(not us, enemy_pawn) & board.queens
            and board.attackers_mask(us, enemy_pawn) & board.knights):
        return
    for pawn, knight in contested_pawn_defenders(board, us):
        if not board.attackers_mask(not us, knight) & board.bishops:
            continue
        for move in context.query(moves_by(chess.BISHOP, capture=False, from_mask=chess.BB_BACKRANKS)):
            if context.captures_on_landing(move):
                continue
            child = context.child(move)
            attacks = child.attacks_mask(move.to_square)
            f_pawn = chess.F7 if us else chess.F2
            if (attacks & chess.BB_SQUARES[f_pawn] and board.piece_at(f_pawn) == chess.Piece(chess.PAWN, not us)
                    and attacks & CENTER):
                yield Explanation(move, "develop_bishop_against_f_pawn_when_queen_guards_king_pawn",
                                  ("The opposing queen covers the knight capture. The bishop takes aim through the center at f7 or f2.",),
                                  bindings=(("target", f_pawn), ("knight", knight)))
            if attacks & chess.BB_SQUARES[pawn]:
                yield Explanation(move, "develop_bishop_as_second_guard_of_contested_king_pawn",
                                  ("The new bishop backs the knight's defense of the king pawn.",),
                                  bindings=(("knight", knight), ("pawn", pawn)))
                for square, push in context.query(double_pawn_advances).items():
                    attacks = chess.BB_PAWN_ATTACKS[us][square] & board.pieces_mask(chess.BISHOP, not us)
                    if (attacks and board.attackers_mask(us, square) & board.pawns
                            and any(knight in board.attacks(b) for b in chess.scan_forward(attacks))):
                        yield Explanation(move, "bishop_guards_king_pawn_with_supported_chase_available",
                                          ("The bishop reinforces the center while a supported pawn push can chase the attacker.",),
                                          lines=((move,), (push,)))


@rule(moves=moves_by(chess.BISHOP, capture=False))
def chased_bishop_on_king_pawn_diagonals(context, moves):
    board = context.board
    us = board.turn
    enemy_f = chess.F7 if us else chess.F2
    for move in moves:
        chasers = board.attackers_mask(not us, move.from_square)
        if not chasers & (board.pawns | board.knights) or context.captures_on_landing(move):
            continue
        child = context.child(move)
        attacks = child.attacks_mask(move.to_square)
        if (chasers & board.pawns and attacks & chess.BB_SQUARES[enemy_f]
                and board.piece_at(enemy_f) == chess.Piece(chess.PAWN, not us)):
            yield Explanation(move, "bishop_evades_pawn_to_attack_f_pawn",
                              ("The bishop evades a pawn and takes aim at the f-pawn.",),
                              bindings=(("target", enemy_f),))
        for pawn in chess.scan_forward(attacks & CENTER & board.pieces_mask(chess.PAWN, us)):
            knights = board.attackers_mask(not us, pawn) & board.knights
            if knights and chasers & board.knights:
                yield Explanation(move, "bishop_evades_knight_to_cover_contested_center_pawn",
                                  ("The bishop escapes a knight and covers a central pawn attacked by a knight.",),
                                  bindings=(("pawn", pawn), ("attacker", chess.lsb(knights))))


@rule(moves=moves_by(chess.BISHOP, target=chess.KNIGHT))
def bishop_removes_sole_defender(context, moves):
    board = context.board
    us = board.turn
    for pawn, knight in contested_pawn_defenders(board, not us):
        for move in moves:
            if move.to_square != knight or not board.attackers_mask(not us, move.from_square) & board.pawns:
                continue
            takes = context.captures_on_landing(move)
            file = chess.BB_FILES[chess.square_file(knight)]
            if (takes and file & board.pieces_mask(chess.PAWN, not us)
                    and all(board.piece_type_at(m.from_square) == chess.PAWN for m in takes)):
                yield Explanation(move, "chased_bishop_removes_sole_center_defender_doubling_pawns",
                                  ("The chased bishop takes the sole defender. All recaptures double pawns.",),
                                  lines=tuple((move, m) for m in takes), bindings=(("pawn", pawn),))


@rule(when=opposed_king_pawns)
def pawn_breaks_with_queen_behind_king_pawn(context):
    board = context.board
    us = board.turn
    pawn = chess.E4 if us else chess.E5
    queens = board.attackers_mask(us, pawn) & board.queens & chess.BB_FILE_E
    if not queens:
        return
    for square, move in context.query(double_pawn_advances).items():
        if chess.BB_SQUARES[square] & chess.BB_FILE_A:
            target = chess.BB_PAWN_ATTACKS[us][square] & board.pieces_mask(chess.PAWN, not us)
            if (target and board.attackers_mask(us, chess.lsb(target)) & queens
                    and board.attackers_mask(not us, chess.lsb(target)) & board.pawns & chess.BB_FILE_A):
                yield Explanation(move, "edge_break_joins_queen_against_defended_b_pawn",
                                  ("The a-pawn joins the queen's diagonal attack on a pawn defended by the opposing a-pawn.",),
                                  bindings=(("target", chess.lsb(target)), ("queen", chess.lsb(queens))))
        if not chess.BB_SQUARES[square] & chess.BB_FILE_D:
            continue
        for take in context.captures_on_landing(move):
            if board.piece_type_at(take.from_square) != chess.PAWN:
                continue
            after = play(context.child(move), take)
            for retake in after.generate_legal_captures(from_mask=board.pawns & chess.BB_FILE_C,
                                                        to_mask=chess.BB_SQUARES[square]):
                yield Explanation(move, "d_pawn_break_with_c_pawn_recapture_and_queen_guarding_e_pawn",
                                  ("The c-pawn can replace the d-pawn while the queen guards its neighbor.",),
                                  lines=((move, take, retake),))


@rule(when=opposed_king_pawns)
def rook_faces_queen_behind_king_pawns(context):
    board = context.board
    us = board.turn
    enemy = chess.E5 if us else chess.E4
    if not board.attackers_mask(not us, enemy) & board.queens & chess.BB_FILE_E:
        return
    for move in context.query(moves_by(chess.ROOK, capture=False, from_mask=chess.BB_FILE_F,
                                       to_mask=chess.BB_FILE_E & chess.BB_BACKRANKS)):
        child = context.child(move)
        for bishop in chess.scan_forward(child.attacks_mask(move.to_square) & board.bishops & chess.BB_FILE_E):
            retreat = chess.Move(bishop, move.from_square)
            ready = play(child, chess.Move.null())
            if ready.is_legal(retreat) and retreat_uncovers_rook_support(ready, retreat, move.to_square):
                yield Explanation(move, "rook_faces_queen_freeing_bishop_retreat_behind_center",
                                  ("The rook faces the opposing queen and frees a bishop retreat exposing rook support for the e-pawn.",),
                                  bindings=(("bishop", bishop), ("retreat", move.from_square)), lines=((move,),))


def retreat_uncovers_rook_support(ready, retreat, rook):
    after = play(ready, retreat)
    return after.attacks_mask(rook) & after.pieces_mask(chess.PAWN, ready.turn) & CENTER & chess.BB_FILE_E


@rule(moves=moves_by(chess.PAWN, target=chess.PAWN, to_mask=CENTER))
def exchanges_on_queen_files(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        child = context.child(move)
        if chess.BB_FILE_E & chess.BB_SQUARES[move.from_square]:
            bishops = board.pieces_mask(chess.BISHOP, us)
            for take in context.captures_on_landing(move):
                if not chess.BB_SQUARES[take.from_square] & board.pawns & chess.BB_FILE_C:
                    continue
                after = play(child, take)
                for bishop in chess.scan_forward(bishops & (chess.BB_B2 if us else chess.BB_B7)):
                    for pawn in chess.scan_forward(after.pieces_mask(chess.PAWN, not us) & CENTER & chess.BB_FILE_E):
                        screen = chess.between(bishop, pawn) & after.occupied
                        if not screen & ~after.pieces_mask(chess.KNIGHT, us):
                            yield Explanation(move, "e_pawn_exchange_leaves_center_on_fianchetto_diagonal",
                                              ("After the c-pawn recaptures, at most a friendly knight screens the bishop from the e-pawn.",),
                                              bindings=(("bishop", bishop), ("pawn", pawn)), lines=((move, take),))
            continue
        if not chess.BB_SQUARES[move.from_square] & chess.BB_FILE_D:
            continue
        replies = context.captures_on_landing(move)
        for take in replies:
            if (board.piece_type_at(take.from_square) != chess.PAWN
                    or any(board.piece_type_at(m.from_square) == chess.KNIGHT for m in replies)):
                continue
            after = play(child, take)
            if after.occupied & chess.BB_FILE_D & ~chess.BB_BACKRANKS:
                continue
            queens = after.pieces_mask(chess.QUEEN, not us) & chess.BB_FILE_D
            for rook in after.generate_legal_moves(from_mask=after.rooks, to_mask=chess.BB_FILE_D):
                if queens & play(after, rook).attacks_mask(rook.to_square):
                    yield Explanation(move, "central_exchange_exposes_queen_on_open_d_file",
                                      ("After the pawn exchange a rook can attack the opposing queen on the open file.",),
                                      lines=((move, take, rook),))
        if (child.attackers_mask(us, move.to_square) & board.rooks & chess.BB_FILE_E
                and board.attackers_mask(not us, move.to_square) & board.knights
                and not child.occupied & chess.BB_FILE_D & ~chess.BB_BACKRANKS):
            yield Explanation(move, "d_pawn_recovers_center_with_rook_cover_opening_file",
                              ("The pawn takes under rook cover and clears the d-file.",), lines=((move,),))
