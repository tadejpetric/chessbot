"""Chases, forks and counterattacks around a rook on a central file."""

import chess

from ..core import Explanation
from ..geometry import PIECE_VALUES, exchange_on, material_gain, play
from ..queries import CENTER, EDGE_FILES, moves_by
from ..registry import rule


@rule(moves=moves_by(chess.KNIGHT, to_mask=EDGE_FILES, capture=False))
def knight_finds_edge_shelter(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        start, end = move.from_square, move.to_square
        attackers = board.attackers_mask(not us, start)
        if not attackers or not board.attackers_mask(us, end) & board.pawns or context.captures_on_landing(move):
            continue
        if attackers & board.pawns:
            block = chess.BB_SQUARES[end + (8 if us else -8)] if 8 <= end < 56 else 0
            if block & board.pieces_mask(chess.PAWN, not us):
                yield Explanation(move, "knight_evades_pawn_by_blockading_edge_pawn",
                                  ("A pawn-backed knight retreat blocks the advance of the neighboring edge pawn.",),
                                  lines=((move,),))
        if attackers & board.rooks and chess.BB_KNIGHT_ATTACKS[end] & attackers & board.bishops:
            yield Explanation(move, "knight_escapes_rook_and_bishop_with_counterattack",
                              ("The knight leaves a double attack and attacks the bishop from a pawn-protected square.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.QUEEN, capture=False))
def queen_joins_bishop_attack_on_knight(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        file = chess.BB_FILES[chess.square_file(end)]
        advanced = chess.BB_RANK_4 if us else chess.BB_RANK_5
        targets = context.child(move).attacks_mask(end) & board.pieces_mask(chess.KNIGHT, not us) & file & advanced
        for knight in chess.scan_forward(targets):
            if (chess.square_distance(knight, end) == 1 and board.attackers_mask(us, knight) & board.bishops
                    and not context.captures_on_landing(move)):
                yield Explanation(move, "queen_joins_bishop_against_knight_from_adjacent_file_square",
                                  ("The queen joins a bishop in attacking an advanced knight from the knight's own file.",),
                                  bindings=(("knight", knight),))


@rule(moves=moves_by(chess.BISHOP, target=chess.PAWN, to_mask=CENTER))
def bishop_recovers_center_pawn_with_rook(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        support = board.attackers_mask(us, move.to_square)
        if support & board.queens and support & board.rooks and support & board.knights:
            child = context.child(move)
            for take in context.captures_on_landing(move):
                if child.piece_type_at(take.from_square) == chess.KNIGHT:
                    after = play(child, take)
                    for back in after.generate_legal_captures(from_mask=after.rooks, to_mask=chess.BB_SQUARES[move.to_square]):
                        yield Explanation(move, "bishop_takes_center_pawn_with_rook_replacement",
                                              ("The bishop captures a central pawn. If a knight takes, a rook can replace it under queen and knight cover.",),
                                              lines=((move, take, back),))


@rule(moves=moves_by(chess.KNIGHT, from_mask=EDGE_FILES, capture=False))
def knight_fork_from_edge(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        targets = chess.BB_KNIGHT_ATTACKS[end] & board.occupied_co[not us]
        if targets & board.rooks and targets & board.pawns & CENTER:
            bindings = (("rook", chess.lsb(targets & board.rooks)), ("pawn", chess.lsb(targets & CENTER & board.pawns)))
            captures = context.captures_on_landing(move)
            if not captures:
                yield Explanation(move, "edge_knight_forks_rook_and_center_pawn",
                                  ("A knight leaves the edge to fork a rook and central pawn without being taken.",),
                                  bindings=bindings, lines=((move,),))
            else:
                lines = []
                for take in captures:
                    after = play(context.child(move), take)
                    for queen in after.pieces(chess.QUEEN, not us):
                        gain, line = exchange_on(after, queen)
                        if (gain > PIECE_VALUES[chess.KNIGHT] and chess.BB_SQUARES[take.from_square]
                                & chess.between(line[0].from_square, queen)):
                            lines.append((move, take, *line))
                            break
                    else:
                        break
                else:
                    yield Explanation(move, "edge_knight_fork_deflects_screen_in_front_of_queen",
                                      ("The knight forks a rook and a central pawn. Every capture of the knight"
                                       " opens a line to the queen with a gain worth more than a knight.",),
                                      bindings=bindings, lines=tuple(lines))
        if targets & board.queens and not context.captures_on_landing(move):
            yield Explanation(move, "edge_knight_returns_with_tempo_on_queen",
                              ("The knight returns from the rim with a safe attack on the queen.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.ROOK, target=chess.KNIGHT, to_mask=CENTER))
def rook_takes_beside_queen(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        support = board.attackers_mask(us, end)
        attacked = context.child(move).attacks_mask(end) & board.pieces_mask(chess.QUEEN, not us)
        if support & board.queens and support & board.knights and attacked:
            yield Explanation(move, "rook_takes_knight_attacking_queen_under_double_cover",
                              ("The rook takes a knight and attacks the opposing queen with queen and knight support.",),
                              bindings=(("queen", chess.lsb(attacked)),))


@rule(moves=moves_by(chess.QUEEN, capture=False))
def queen_escapes_rook_hitting_knight_and_pawn(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        if not board.attackers_mask(not us, move.from_square) & board.rooks or context.captures_on_landing(move):
            continue
        targets = context.child(move).attacks_mask(move.to_square) & board.occupied_co[not us]
        if targets & board.knights and targets & board.pawns & CENTER:
            yield Explanation(move, "queen_escapes_rook_pressing_knight_and_center_pawn",
                              ("The queen escapes a rook with attacks on a knight and a central pawn.",),
                              lines=((move,),))


@rule(moves=moves_by(chess.PAWN, from_mask=chess.BB_FILE_F, capture=False))
def reinforce_center_with_rook_pawn(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        if not board.attackers_mask(us, move.from_square) & board.rooks & chess.BB_FILE_F:
            continue
        targets = chess.BB_PAWN_ATTACKS[us][end]
        if (targets & CENTER & board.pieces_mask(chess.PAWN, us)
                and targets & chess.BB_FILE_G & board.pieces_mask(chess.PAWN, not us)):
            yield Explanation(move, "rook_backed_f_pawn_backs_center_and_challenges_g_pawn",
                              ("The f-pawn reinforces the center and challenges the advanced g-pawn with a rook behind it.",),
                              lines=((move,),))


def winning_fork_replies(board, queen, other):
    """Track both targets even when one moves away with check or a capture."""
    results = []
    for reply in board.legal_moves:
        after = play(board, reply)
        cost = material_gain(board, reply)
        for target in (queen, other):
            square = reply.to_square if reply.from_square == target else target
            gain, line = exchange_on(after, square)
            if gain - cost >= PIECE_VALUES[chess.KNIGHT]:
                results.append((reply, *line))
                break
        else:
            return ()
    return tuple(results)


@rule(moves=moves_by(chess.ROOK, target=chess.ROOK))
def rook_trade_clears_winning_knight_fork(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        start = move.from_square
        knights = board.attackers_mask(us, start) & board.knights
        if not knights or not chess.BB_KNIGHT_ATTACKS[start] & board.pieces_mask(chess.QUEEN, not us):
            continue
        child = context.child(move)
        for back in context.captures_on_landing(move):
            after = play(child, back)
            targets = chess.BB_KNIGHT_ATTACKS[start] & after.occupied_co[not us]
            others = targets & (after.bishops | after.knights | after.rooks)
            for queen in chess.scan_forward(targets & after.queens):
                for piece in chess.scan_forward(others):
                    for fork in after.generate_legal_moves(from_mask=knights, to_mask=chess.BB_SQUARES[start]):
                        lines = winning_fork_replies(play(after, fork), queen, piece)
                        if lines:
                            yield Explanation(move, "rook_trade_clears_knight_fork_with_material_gain_after_every_reply",
                                              ("After this recapture a knight can fork the queen and another piece"
                                               " from the rook's old square. Every answer to the fork permits a local"
                                               " exchange gaining at least a minor piece, counting the reply's capture.",),
                                              bindings=(("fork", start), ("queen", queen), ("piece", piece)),
                                              lines=tuple((move, back, fork, *line) for line in lines))


@rule(moves=moves_by(chess.KNIGHT, target=chess.KNIGHT, to_mask=CENTER))
def knight_eliminates_fork_of_queen(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        start, end = move.from_square, move.to_square
        threats = chess.BB_KNIGHT_ATTACKS[end] & board.occupied_co[us]
        if not (threats & board.queens and threats & chess.BB_SQUARES[start]):
            continue
        cost, line = exchange_on(context.child(move), end)
        if cost <= PIECE_VALUES[chess.KNIGHT]:
            yield Explanation(move, "knight_takes_central_knight_forking_it_and_queen",
                              ("A knight takes its attacker, also removing the threat to the queen."
                               " Further captures on that square cost at most the knight.",),
                              lines=((move, *line),))


def knight_limits_rook(child, rook):
    """Test safe central knight attacks that leave the rook no safe rank move."""
    mask = chess.BB_SQUARES[rook]
    rank = chess.BB_RANKS[chess.square_rank(rook)]
    for jump in child.generate_legal_moves(from_mask=child.knights, to_mask=CENTER & chess.BB_KNIGHT_ATTACKS[rook]):
        if child.is_capture(jump):
            continue
        chased = play(child, jump)
        if chased.is_pinned(child.turn, jump.to_square) or exchange_on(chased, jump.to_square)[0]:
            continue
        if not any(chased.generate_legal_moves(from_mask=mask)):
            continue
        for slide in chased.generate_legal_moves(from_mask=mask, to_mask=rank):
            if exchange_on(play(chased, slide), slide.to_square)[0] <= material_gain(chased, slide):
                break
        else:
            yield jump


@rule(moves=moves_by(chess.PAWN, target=chess.BISHOP))
def pawn_capture_spares_rook_tempo(context, moves):
    board = context.board
    for move in moves:
        end = move.to_square
        if exchange_on(context.child(move), end)[0]:
            continue
        for take in board.generate_legal_captures(from_mask=board.rooks, to_mask=chess.BB_SQUARES[end]):
            for jump in knight_limits_rook(context.child(take), end):
                yield Explanation(move, "pawn_captures_bishop_avoiding_knight_tempo_on_restricted_rook",
                                  ("A rook capture lets a knight centralize with tempo. The rook"
                                   " would have no safe move along its rank. The pawn can take instead.",),
                                  lines=((move,), (take, jump)))


@rule(moves=moves_by(chess.KNIGHT, capture=False, to_mask=CENTER))
def knight_chases_restricted_rook(context, moves):
    board = context.board
    for rook in board.pieces(chess.ROOK, not board.turn):
        for move in knight_limits_rook(board, rook):
            yield Explanation(move, "knight_centralizes_against_rook_with_no_safe_sideways_move",
                              ("The knight attacks the rook from a safe central square."
                               " The rook cannot shift sideways without a local loss.",),
                              lines=((move,),), bindings=(("rook", rook),))
