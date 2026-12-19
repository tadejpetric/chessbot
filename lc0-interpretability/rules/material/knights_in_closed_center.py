"""Knight maneuvers and pawn exchanges beside a locked center."""

import chess

from ..core import Explanation
from ..geometry import play
from ..queries import CENTER, EDGE_FILES, moves_by
from ..registry import rule
from ..opening.spanish_development import opposed_king_pawns


@rule(when=opposed_king_pawns)
def knights_around_open_queen_file(context):
    board = context.board
    us = board.turn
    if board.pawns & chess.BB_FILE_D:
        return
    ours = board.pieces_mask(chess.PAWN, us)
    theirs = board.pieces_mask(chess.PAWN, not us)
    knights = board.pieces_mask(chess.KNIGHT, not us)
    for move in context.query(moves_by(chess.ROOK, capture=False, to_mask=chess.BB_FILE_D)):
        child = context.child(move)
        queens = child.attacks_mask(move.to_square) & board.pieces_mask(chess.QUEEN, not us) & chess.BB_FILE_D
        # A knight on c4 could answer Rd1 with ...Nd6 attacking e4.
        if queens and not any(chess.BB_KNIGHT_ATTACKS[block.to_square] & ours & CENTER
                              for block in child.generate_legal_moves(from_mask=knights,
                                                                      to_mask=chess.BB_FILE_D)):
            for take in context.captures_on_landing(move):
                if not chess.BB_SQUARES[take.from_square] & queens:
                    continue
                after = play(child, take)
                for recapture in after.generate_legal_captures(from_mask=after.bishops,
                                                               to_mask=chess.BB_SQUARES[move.to_square]):
                    yield Explanation(move, "rook_attacks_queen_without_knight_block_against_center",
                                      ("The bishop backs the rook attack. No knight can interpose with pressure on the center.",),
                                      lines=((move, take, recapture),))
    for move in context.query(moves_by(chess.KNIGHT, capture=False)):
        start, end = move.from_square, move.to_square
        attacks = chess.BB_KNIGHT_ATTACKS[end]
        if chess.BB_SQUARES[start] & EDGE_FILES:
            targets = attacks & theirs & (chess.BB_RANK_7 if us else chess.BB_RANK_2)
            if (targets and not board.is_attacked_by(not us, chess.lsb(targets))
                    and board.attackers_mask(us, end) & board.pawns):
                yield Explanation(move, "rim_knight_attacks_home_pawn_under_pawn_cover",
                                  ("A pawn covers the knight's entry from the edge against a loose pawn on its home rank.",),
                                  bindings=(("pawn", chess.lsb(targets)),))
        if (board.attackers_mask(not us, start) & board.pawns and attacks & theirs & CENTER
                and chess.BB_SQUARES[end] & chess.BB_FILE_D and not context.captures_on_landing(move)):
            yield Explanation(move, "chased_knight_retreats_to_attack_center_from_open_file",
                              ("The knight escapes a pawn and attacks the locked center from the open d-file.",),
                              bindings=(("pawn", chess.lsb(attacks & theirs & CENTER)),))
        if chess.BB_SQUARES[start] & chess.BB_BACKRANKS and chess.BB_SQUARES[end] & chess.BB_FILE_D:
            for pawn in chess.scan_forward(attacks & ours & CENTER):
                attackers = board.attackers_mask(not us, pawn) & knights
                if attacks & knights or chess.popcount(attackers) >= 2:
                    yield Explanation(move, "knight_develops_to_contest_knight_or_meet_double_pressure",
                                      ("The knight develops to guard the center against two knights or challenge one directly.",),
                                      bindings=(("pawn", pawn),))
        if (chess.BB_SQUARES[start] & chess.BB_FILE_D and chess.BB_SQUARES[end] & chess.BB_BACKRANKS
                and not context.captures_on_landing(move)):
            yield from clear_file_for_rook(context, move)


def clear_file_for_rook(context, move):
    board = context.board
    us = board.turn
    child = context.child(move)
    rooks = board.attackers_mask(us, move.from_square) & board.rooks & chess.BB_FILE_D
    for rook in chess.scan_forward(rooks):
        if not child.attacks_mask(rook) & chess.BB_FILE_D & (chess.BB_RANK_8 if us else chess.BB_RANK_1):
            continue
        ready = play(child, chess.Move.null())
        for step in ready.generate_legal_moves(from_mask=chess.BB_SQUARES[move.to_square]):
            if (chess.BB_KNIGHT_ATTACKS[step.to_square] & board.pieces_mask(chess.PAWN, us) & CENTER
                    and step.to_square != move.from_square and not ready.is_capture(step) and not ready.is_attacked_by(not us, step.to_square)):
                yield Explanation(move, "knight_clears_entire_rook_file_with_route_back_to_center_defense",
                                  ("The knight clears the file for the rook and can return to defending the center in one hop.",),
                                  bindings=(("rook", rook), ("route", step.to_square)))


@rule(when=opposed_king_pawns)
def queenside_pawn_contacts(context):
    board = context.board
    us = board.turn
    pushed = board.pieces_mask(chess.PAWN, not us) & chess.BB_FILE_B & (chess.BB_RANK_5 if us else chess.BB_RANK_4)
    if not pushed or board.pawns & chess.BB_FILE_D:
        return
    for move in context.query(moves_by(chess.PAWN, capture=False)):
        end = move.to_square
        if (chess.BB_SQUARES[end] & chess.BB_FILE_C and chess.BB_PAWN_ATTACKS[us][end] & pushed
                and board.attackers_mask(us, end) & board.pawns
                and not board.attackers_mask(not us, end) & board.queens):
            for take in context.captures_on_landing(move):
                if board.piece_type_at(take.from_square) != chess.KNIGHT:
                    continue
                after = play(context.child(move), take)
                for retake in after.generate_legal_captures(from_mask=after.pawns, to_mask=chess.BB_SQUARES[end]):
                    yield Explanation(move, "c_pawn_challenges_b_pawn_with_recapture_against_knight",
                                      ("The c-pawn challenges the advanced b-pawn. A knight capture allows a pawn recapture.",),
                                      lines=((move, take, retake),))
        if end + (8 if us else -8) != chess.lsb(pushed):
            continue
        child = context.child(move)
        for take in child.generate_legal_captures(from_mask=pushed, to_mask=child.pawns & EDGE_FILES):
            after = play(child, take)
            for bishop in after.generate_legal_captures(from_mask=after.bishops, to_mask=chess.BB_SQUARES[take.to_square]):
                if chess.BB_SQUARES[move.from_square] & chess.between(bishop.from_square, bishop.to_square):
                    yield Explanation(move, "lock_b_pawns_clearing_bishop_recapture_on_edge",
                                      ("The b-pawn locks its counterpart and clears the bishop's recapture on the a-file.",),
                                      lines=((move, take, bishop),))


@rule(moves=moves_by(chess.QUEEN, capture=False))
def queen_leaves_pin_and_guards_knight(context, moves):
    if not context.query(opposed_king_pawns):
        return
    board = context.board
    us = board.turn
    for move in moves:
        start, end = move.from_square, move.to_square
        child = context.child(move)
        targets = child.attacks_mask(end) & board.pieces_mask(chess.PAWN, not us) & EDGE_FILES
        if (not targets or context.captures_on_landing(move)
                or not child.attacks_mask(end) & board.pieces_mask(chess.PAWN, us) & CENTER):
            continue
        if any(chess.BB_KNIGHT_ATTACKS[m.to_square] & chess.BB_SQUARES[end]
               for m in child.generate_legal_moves(from_mask=child.knights)):
            continue
        for knight in chess.scan_forward(child.attacks_mask(end) & board.pieces_mask(chess.KNIGHT, us)):
            for bishop in chess.scan_forward(board.attackers_mask(not us, knight) & board.bishops):
                if (chess.between(start, bishop) & board.occupied == chess.BB_SQUARES[knight]
                        and not chess.between(end, bishop) & chess.BB_SQUARES[knight]):
                    yield Explanation(move, "queen_unpins_knight_and_targets_edge_pawn",
                                      ("The queen steps off the bishop pin without inviting a knight attack, still covers the knight and attacks an edge pawn.",),
                                      bindings=(("knight", knight), ("target", chess.lsb(targets))))
