"""Attacks on minor pieces near a passed pawn and the king."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import moves_by, passed_pawns
from ..registry import rule


@rule(moves=moves_by(chess.KNIGHT, capture=False))
def escape_to_cover_blockade(context, moves):
    board = context.board
    us = board.turn
    if board.queens or not board.pieces_mask(chess.BISHOP, us):
        return
    for move in moves:
        start, end = move.from_square, move.to_square
        attackers = board.attackers_mask(not us, start)
        if not (attackers & board.rooks and attackers & board.knights) or context.captures_on_landing(move):
            continue
        child = context.child(move)
        for pawn in passed_pawns(board, not us):
            stop = pawn + (-8 if us else 8)
            if (not chess.BB_KNIGHT_ATTACKS[end] & chess.BB_SQUARES[stop]
                    or board.piece_at(stop) is not None):
                continue
            for jump in child.generate_legal_moves(from_mask=attackers & board.knights, to_mask=chess.BB_SQUARES[stop]):
                after = play(child, jump)
                for take in after.generate_legal_captures(from_mask=after.bishops, to_mask=chess.BB_SQUARES[stop]):
                    taken = play(after, take)
                    for back in taken.generate_legal_captures(from_mask=taken.bishops, to_mask=chess.BB_SQUARES[stop]):
                        retake = chess.Move(end, stop)
                        traded = play(taken, back)
                        if traded.is_legal(retake) and not exchange_on(play(traded, retake), stop)[0]:
                            yield Explanation(move, "knight_escapes_double_attack_supporting_blockade_exchange",
                                              ("The knight escapes a rook and knight attack. If the attacking"
                                               " knight goes in front of its passed pawn, our knight can finish"
                                               " a bishop exchange there.",),
                                              lines=((move, jump, take, back, retake),))


@rule(moves=moves_by(chess.ROOK, capture=False))
def rook_beside_minors(context, moves):
    board = context.board
    us = board.turn
    if board.queens:
        return
    king = board.king(not us)
    shields = board.pieces_mask(chess.KNIGHT, not us) & chess.BB_KING_ATTACKS[king]
    if not shields:
        return
    for move in moves:
        end = move.to_square
        child = context.child(move)
        if child.is_check() or context.captures_on_landing(move):
            continue
        for bishop in chess.scan_forward(child.attacks_mask(end) & board.pieces_mask(chess.BISHOP, not us)):
            if child.is_attacked_by(not us, bishop):
                continue
            for knight in chess.scan_forward(shields):
                if chess.between(bishop, king) != chess.BB_SQUARES[knight]:
                    continue
                rank = chess.BB_RANKS[chess.square_rank(king)]
                if rank & chess.BB_SQUARES[bishop] and not rank & chess.BB_SQUARES[end]:
                    yield Explanation(move, "rook_attacks_loose_bishop_beside_knight_screening_king",
                                      ("The rook attacks a loose bishop. Taking it would line up the rook"
                                       " with a knight shielding the king along the rank.",),
                                      bindings=(("bishop", bishop), ("knight", knight)), lines=((move,),))


def aligned_minors(board, us):
    """Candidate rook entries on the same file as a knight screening a bishop."""
    our_rank = chess.BB_RANK_7 if us else chess.BB_RANK_2
    for knight in board.pieces(chess.KNIGHT, not us):
        file = chess.BB_FILES[chess.square_file(knight)]
        entry = chess.lsb(file & our_rank)
        if board.piece_at(entry) or chess.between(entry, knight) & board.occupied:
            continue
        for bishop in chess.scan_forward(file & board.pieces_mask(chess.BISHOP, not us)):
            if chess.between(entry, bishop) & board.occupied == chess.BB_SQUARES[knight]:
                yield entry, knight, bishop


def attack_pair(board, entry, knight, bishop):
    """Find a safe rook move and a knight exit exposing the bishop."""
    for attack in board.generate_legal_moves(from_mask=board.rooks, to_mask=chess.BB_SQUARES[entry]):
        child = play(board, attack)
        if exchange_on(child, entry)[0]:
            continue
        take = chess.Move(entry, bishop)
        for jump in child.generate_legal_moves(from_mask=chess.BB_SQUARES[knight]):
            if child.is_capture(jump) or exchange_on(play(child, jump), jump.to_square)[0]:
                continue
            after = play(child, jump)
            if after.is_legal(take) and not exchange_on(play(after, take), bishop)[0]:
                yield attack, jump, take
                break


def knight_check_route(board, knight, *, forced=True):
    """Bring the knight to a checking square supporting the rook's entry."""
    king = board.king(not board.turn)
    for entry, front, rear in aligned_minors(board, board.turn):
        posts = chess.BB_KNIGHT_ATTACKS[king] & chess.BB_KNIGHT_ATTACKS[entry]
        for check in board.generate_legal_moves(from_mask=chess.BB_SQUARES[knight], to_mask=posts):
            child = play(board, check)
            replies = tuple(child.legal_moves)
            if forced and len(replies) != 1:
                continue
            for reply in replies:
                if reply.from_square == king:
                    for line in attack_pair(play(child, reply), entry, front, rear):
                        yield (check, reply, *line)


@rule(moves=moves_by(chess.ROOK, capture=False))
def hit_pair(context, moves):
    board = context.board
    if board.queens:
        return
    for entry, front, rear in aligned_minors(board, board.turn):
        for line in attack_pair(board, entry, front, rear):
            yield Explanation(line[0], "rook_on_seventh_attacks_knight_screening_bishop",
                              ("The rook attacks a knight on the bishop's file. A knight retreat can"
                               " leave the bishop to the rook.",), lines=(line,))


@rule(moves=moves_by(chess.KNIGHT, capture=False))
def drive_king_before_attacking_pair(context, moves):
    board = context.board
    us = board.turn
    if board.queens or not board.pieces_mask(chess.ROOK, us) or not any(aligned_minors(board, us)):
        return
    for knight in board.pieces(chess.KNIGHT, us):
        for line in knight_check_route(board, knight):
            yield Explanation(line[0], "knight_check_forces_king_away_and_supports_rook_attack_on_minors",
                              ("The knight checks with only one legal king flight and covers the rook's"
                               " entry against a knight and bishop on the same file.",), lines=(line,))
    for move in moves:
        end = move.to_square
        targets = chess.BB_KNIGHT_ATTACKS[end] & board.pieces_mask(chess.ROOK, not us)
        if not targets or context.captures_on_landing(move):
            continue
        child = context.child(move)
        escapes = child.generate_legal_moves(from_mask=targets)
        for escape in sorted(escapes, key=lambda m: chess.square_distance(m.from_square, m.to_square)):
            if child.is_capture(escape):
                continue
            after = play(child, escape)
            if exchange_on(after, escape.to_square)[0]:
                continue
            if line := next(knight_check_route(after, end), None):
                yield Explanation(move, "knight_chases_rook_before_check_supporting_file_attack",
                                  ("The knight attacks a rook. After a rook retreat, the knight can check"
                                   " with a single reply and support an attack on both minor pieces.",),
                                  lines=((move, escape, *line),))
                break


@rule(moves=moves_by(chess.ROOK, capture=False))
def retreat_behind_passer(context, moves):
    board = context.board
    us = board.turn
    if board.queens or not board.pieces_mask(chess.ROOK, not us):
        return
    for move in moves:
        start, end = move.from_square, move.to_square
        if not board.attackers_mask(not us, start) & board.knights or context.captures_on_landing(move):
            continue
        child = context.child(move)
        file = chess.BB_FILES[chess.square_file(end)]
        for pawn in passed_pawns(board, not us):
            if (not child.attacks_mask(end) & file & chess.BB_SQUARES[pawn]
                    or (pawn > end) != (not us)):
                continue
            guards = child.attackers_mask(not us, pawn) & file & board.rooks
            if not guards:
                continue
            for push in child.generate_legal_moves(from_mask=chess.BB_SQUARES[pawn], to_mask=file):
                for line in abandon_passer(play(child, push), guards, end, push.to_square):
                    yield Explanation(move, "rook_evades_knight_behind_passer_whose_guard_can_invade",
                                      ("The rook leaves the knight's attack and gets behind a passer."
                                       " After a pawn advance and counterattack, a check and rook"
                                       " invasion can leave the passer open to capture.",),
                                      lines=((move, push, *line),))


def abandon_passer(board, guards, rook, pawn):
    """The rook guarding the passer may leave to attack a pair of minor pieces."""
    for counter in board.generate_legal_moves(from_mask=board.pawns, to_mask=~board.occupied):
        defended = play(board, counter)
        if not defended.attacks_mask(counter.to_square) & defended.pieces_mask(chess.BISHOP, defended.turn):
            continue
        for knight in defended.pieces(chess.KNIGHT, defended.turn):
            routes = knight_check_route(defended, knight, forced=False)
            for check, reply, invasion, *_ in routes:
                if not chess.BB_SQUARES[invasion.from_square] & guards:
                    continue
                position = play(play(play(defended, check), reply), invasion)
                capture = chess.Move(rook, pawn)
                if position.is_legal(capture) and not exchange_on(play(position, capture), pawn)[0]:
                    yield counter, check, reply, invasion, capture
