"""Open Sicilian patterns around the center, queenside castling and the fianchetto."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import CENTER, moves_by
from ..registry import rule


@rule(moves=moves_by(chess.KNIGHT, from_mask=chess.BB_BACKRANKS, capture=False))
def knight_pressure_on_center_pair(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        if not chess.BB_SQUARES[end] & (chess.BB_RANK_3 if us else chess.BB_RANK_6):
            continue
        for pawn in chess.scan_forward(chess.BB_KNIGHT_ATTACKS[end] & CENTER & board.pawns):
            color = board.color_at(pawn)
            if board.is_attacked_by(color, pawn):
                continue
            pair = board.pieces_mask(chess.PAWN, color) & CENTER & chess.BB_RANKS[chess.square_rank(pawn)]
            for neighbor in chess.scan_forward(pair & ~chess.BB_SQUARES[pawn]):
                pressure = board.attackers_mask(not color, neighbor) & board.pawns
                advance = pawn + (8 if color else -8)
                if (color != us and pressure and not context.captures_on_landing(move)
                        and board.attackers_mask(us, advance) & board.pawns):
                    yield Explanation(move, "knight_attacks_loose_half_of_pawn_pair",
                                      ("The knight attacks a loose central pawn. Friendly pawns cover its advance and attack its neighbor.",),
                                      bindings=(("target", pawn), ("neighbor", neighbor)))
                if (color == us and pressure and board.attackers_mask(not us, pawn) & board.knights
                        and context.child(move).attackers_mask(us, neighbor) & board.queens):
                    yield Explanation(move, "knight_saves_center_pawn_preserving_queen_defense_of_neighbor",
                                      ("The knight guards a central pawn without blocking the queen's defense of its neighbor.",),
                                      bindings=(("pawn", pawn), ("neighbor", neighbor)))


@rule(moves=moves_by(chess.PAWN, from_mask=chess.BB_FILE_A, capture=False))
def edge_pawn_denies_two_minor_pieces(context, moves):
    board = context.board
    us = board.turn
    home = chess.BB_RANK_1 if us else chess.BB_RANK_8
    if not (board.pieces_mask(chess.KNIGHT, us) & home & chess.BB_FILE_B
            and board.pieces_mask(chess.BISHOP, us) & home & chess.BB_FILE_F):
        return
    for move in moves:
        end = move.to_square
        if abs(end - move.from_square) != 8:
            continue
        for entry in chess.scan_forward(chess.BB_PAWN_ATTACKS[us][end]):
            visitors = board.attackers_mask(not us, entry)
            if visitors & board.knights & CENTER and visitors & board.bishops:
                yield Explanation(move, "a_pawn_denies_bishop_and_central_knight_entry",
                                  ("Before developing the queenside knight, the a-pawn denies a shared bishop and knight entry.",),
                                  bindings=(("entry", entry), ("knight", chess.lsb(visitors & board.knights & CENTER))))


@rule(moves=moves_by(chess.BISHOP, from_mask=chess.BB_BACKRANKS & chess.BB_FILE_C, capture=False))
def queen_bishop_development(context, moves):
    board = context.board
    us = board.turn
    third = chess.BB_RANK_3 if us else chess.BB_RANK_6
    enemy_third = chess.BB_RANK_6 if us else chess.BB_RANK_3
    for move in moves:
        end = move.to_square
        if not chess.BB_SQUARES[end] & third & chess.BB_FILE_E or context.captures_on_landing(move):
            continue
        child = context.child(move)
        if (board.pieces_mask(chess.PAWN, not us) & enemy_third & chess.BB_FILE_G
                and child.attacks_mask(end) & board.pieces_mask(chess.KNIGHT, us) & CENTER):
            yield Explanation(move, "queen_bishop_defends_center_knight_against_fianchetto",
                              ("The queen bishop develops to protect the central knight against a kingside fianchetto.",),
                              lines=((move,),))
        targets = child.attacks_mask(end) & board.pieces_mask(chess.KNIGHT, not us) & enemy_third
        if targets and board.pieces_mask(chess.BISHOP, us) & chess.BB_FILE_G:
            yield Explanation(move, "queen_bishop_attacks_knight_opposite_fianchetto",
                              ("With the king bishop fianchettoed, the queen bishop develops with a threat against a knight.",),
                              bindings=(("knight", chess.lsb(targets)),))


@rule(moves=moves_by(chess.QUEEN, from_mask=chess.BB_BACKRANKS, capture=False))
def queen_behind_bishop_against_fianchetto(context, moves):
    board = context.board
    us = board.turn
    if not board.has_queenside_castling_rights(us):
        return
    target = chess.H6 if us else chess.H3
    far = chess.G7 if us else chess.G2
    if not chess.BB_SQUARES[far] & board.pieces_mask(chess.BISHOP, not us):
        return
    for move in moves:
        end = move.to_square
        if chess.square_file(end) != chess.square_file(move.from_square):
            continue
        child = context.child(move)
        if chess.between(board.king(us), chess.A1 if us else chess.A8) & child.occupied:
            continue
        screen = chess.between(end, target) & child.occupied
        if (chess.popcount(screen) == 1 and screen & board.pieces_mask(chess.BISHOP, us)
                and board.attacks_mask(chess.lsb(screen)) & chess.BB_SQUARES[target]):
            yield Explanation(move, "queen_clears_long_castling_behind_bishop_against_fianchetto",
                              ("The queen clears the way to castle long and supports a bishop challenge to the fianchetto.",),
                              bindings=(("entry", target), ("bishop", chess.lsb(screen))))


@rule()
def long_castling_with_advanced_f_pawn(context):
    board = context.board
    us = board.turn
    third = chess.BB_RANK_3 if us else chess.BB_RANK_6
    if not board.pieces_mask(chess.PAWN, us) & chess.BB_FILE_F & third:
        return
    for move in board.generate_castling_moves():
        if not board.is_queenside_castling(move):
            continue
        child = context.child(move)
        rook = child.king(us) + 1
        if (chess.BB_SQUARES[rook] & child.rooks and child.attacks_mask(rook) & board.queens & chess.BB_FILE_D
                and board.pieces_mask(chess.KING, not us) & (chess.BB_FILE_G | chess.BB_FILE_H)):
            yield Explanation(move, "castle_long_to_back_queen_away_from_advanced_f_pawn",
                              ("With the f-pawn advanced, long castling backs the queen and places the kings on opposite wings.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.BISHOP, target=chess.BISHOP))
def exchange_fianchetto_bishops(context, moves):
    board = context.board
    us = board.turn
    near = chess.G2 if us else chess.G7
    wing = chess.H3 if us else chess.H6
    for move in moves:
        if move.from_square == near and move.to_square == wing and chess.square_distance(near, board.king(us)) == 1:
            child = context.child(move)
            for reply in context.captures_on_landing(move):
                if child.piece_type_at(reply.from_square) == chess.QUEEN:
                    yield Explanation(move, "fianchetto_bishop_exchanges_for_queen_backed_challenger",
                                      ("The king's bishop exchanges for the opposing bishop supported by the queen.",),
                                      lines=((move, reply),))


@rule(moves=moves_by(chess.KING, target=chess.BISHOP))
def king_recovers_fianchetto_bishop(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        if (chess.BB_SQUARES[move.to_square] & chess.BB_FILE_G
                and board.attacks_mask(move.to_square) & board.pieces_mask(chess.ROOK, us)):
            yield Explanation(move, "king_removes_bishop_attacking_rook_on_fianchetto_square",
                              ("The king takes the intruding bishop to save its rook.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.BISHOP, from_mask=chess.BB_BACKRANKS, capture=False))
def bishop_occupies_square_inside_advanced_edge_pawn(context, moves):
    board = context.board
    us = board.turn
    advanced = chess.BB_RANK_5 if us else chess.BB_RANK_4
    enemy_edge = board.pieces_mask(chess.PAWN, not us) & chess.BB_FILE_A & advanced
    if not enemy_edge or chess.BB_PAWN_ATTACKS[not us][chess.lsb(enemy_edge)] & board.pieces_mask(chess.PAWN, us):
        return
    for move in moves:
        end = move.to_square
        if not chess.BB_SQUARES[end] & advanced & chess.BB_FILE_B or context.captures_on_landing(move):
            continue
        targets = context.child(move).attacks_mask(end) & board.pieces_mask(chess.KNIGHT, not us)
        if targets:
            yield Explanation(move, "bishop_develops_inside_advanced_a_pawn_attacking_knight",
                              ("The bishop attacks a knight from a square the advanced a-pawn can no longer cover.",),
                              bindings=(("knight", chess.lsb(targets)),))


@rule(moves=moves_by(chess.PAWN, from_mask=chess.BB_FILE_A, capture=False))
def advance_against_knight(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        if not board.attackers_mask(us, move.from_square) & board.rooks & chess.BB_FILE_A:
            continue
        targets = chess.BB_PAWN_ATTACKS[us][end] & board.pieces_mask(chess.KNIGHT, not us)
        if not targets:
            continue
        child = context.child(move)
        for reply in context.captures_on_landing(move):
            if child.piece_type_at(reply.from_square) != chess.KNIGHT:
                continue
            after = play(child, reply)
            for back in after.generate_legal_captures(from_mask=after.rooks & chess.BB_FILE_A,
                                                       to_mask=chess.BB_SQUARES[end]):
                yield Explanation(move, "rook_backed_a_pawn_chases_knight",
                                  ("A rook-backed a-pawn chases one knight. Taking with the other knight loses it to the rook.",),
                                  bindings=(("knight", chess.lsb(targets)),), lines=((move, reply, back),))


@rule(moves=moves_by(chess.KNIGHT, from_mask=chess.BB_FILE_B, to_mask=CENTER, capture=False))
def knight_preempts_edge_pawn(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        start, end = move.from_square, move.to_square
        if (not chess.BB_KNIGHT_ATTACKS[end] & board.pieces_mask(chess.BISHOP, not us)
                or not board.attackers_mask(us, end) & board.queens):
            continue
        child = context.child(move)
        for push in child.generate_legal_moves(from_mask=board.pawns & chess.BB_FILE_A,
                                               to_mask=chess.BB_PAWN_ATTACKS[us][start]):
            if not child.is_capture(push):
                yield Explanation(move, "knight_preempts_edge_pawn_by_attacking_bishop_from_center",
                                  ("The knight leaves before a pawn can chase it and attacks a bishop from the center.",),
                                  lines=((move, push),))


@rule(moves=moves_by(chess.BISHOP, target=chess.KNIGHT))
def bishop_takes_knight_attacking_queen(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        targets = chess.BB_KNIGHT_ATTACKS[move.to_square] & board.pieces_mask(chess.QUEEN, us)
        if not targets:
            continue
        for reply in context.captures_on_landing(move):
            if board.piece_type_at(reply.from_square) == chess.BISHOP:
                yield Explanation(move, "bishop_trades_for_knight_threatening_queen",
                                  ("The bishop trades for the attacking knight, leaving the queen in place.",),
                                  lines=((move, reply),))


@rule(moves=moves_by(chess.BISHOP, target=chess.BISHOP))
def bishop_retakes_on_queenside(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        if (not context.captures_on_landing(move) and board.move_stack and board.peek().to_square == end
                and context.child(move).attacks_mask(end) & CENTER):
            yield Explanation(move, "bishop_recaptures_bishop_covering_center",
                              ("The bishop recaptures on a safe square overlooking the center.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.PAWN, to_mask=CENTER, capture=False))
def challenge_knight_beside_locked_center(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        if (chess.BB_SQUARES[end + (8 if us else -8)] & board.pieces_mask(chess.PAWN, not us)
                and board.attackers_mask(us, end) & board.pawns
                and chess.BB_PAWN_ATTACKS[us][end] & board.pieces_mask(chess.KNIGHT, not us) & CENTER):
            yield Explanation(move, "pawn_locks_center_with_tempo_on_central_knight",
                              ("A supported pawn locks the center with tempo against a centralized knight.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.PAWN, target=chess.PAWN, to_mask=CENTER))
def knight_supported_center_exchanges(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        pair = board.pieces_mask(chess.PAWN, not us) & CENTER & chess.BB_RANKS[chess.square_rank(end)]
        if (chess.popcount(pair) == 2 and not chess.BB_SQUARES[move.from_square] & CENTER
                and all(board.attackers_mask(not us, pawn) & board.knights for pawn in chess.scan_forward(pair))
                and chess.BB_PAWN_ATTACKS[us][end] & board.pieces_mask(chess.KNIGHT, not us)):
            yield Explanation(move, "flank_pawn_takes_from_center_pair_defended_by_both_knights",
                              ("The flank pawn captures with tempo after both central pawns have knight support.",),
                              lines=((move,),))
        file = chess.BB_FILES[chess.square_file(end)]
        defended = board.attackers_mask(us, end)
        if (chess.BB_SQUARES[move.from_square] & CENTER and defended & board.knights
                and defended & board.queens & file and board.attackers_mask(not us, end) & board.queens & file):
            yield Explanation(move, "pawn_captures_between_queens_under_knight_cover",
                              ("The pawn takes between opposing queens on the same file with knight support.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.PAWN, to_mask=CENTER, capture=False))
def evade_queen_and_knight_by_forming_center_pair(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        start, end = move.from_square, move.to_square
        attackers = board.attackers_mask(not us, start)
        pair = board.pieces_mask(chess.PAWN, us) & CENTER & chess.BB_RANKS[chess.square_rank(end)]
        if (pair and attackers & board.queens and attackers & board.knights
                and board.attackers_mask(us, end) & board.knights):
            yield Explanation(move, "pawn_leaves_queen_and_knight_attack_to_form_center_pair",
                              ("A pawn escapes a queen and knight attack by forming a knight-supported central pawn pair.",),
                              lines=((move,),))
