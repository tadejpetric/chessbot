"""When opposing c-pawns trade for a d-pawn and knights contest the open file."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import CENTER, double_pawn_advances, moves_by
from ..registry import rule
from .english import facing_c_pawns
from .open_d_file import exchanged_c_for_d


@rule(when=facing_c_pawns)
def break_with_knight_recovery(context):
    board = context.board
    us = board.turn
    third = chess.BB_RANK_6 if us else chess.BB_RANK_3
    if not board.pieces_mask(chess.PAWN, not us) & third & chess.BB_FILE_G:
        return
    for end, move in context.query(double_pawn_advances).items():
        target = chess.BB_SQUARES[end]
        if not (target & CENTER & chess.BB_FILE_D and board.attackers_mask(not us, end) & board.knights):
            continue
        child = context.child(move)
        for take in child.generate_legal_captures(from_mask=child.pawns & chess.BB_FILE_C, to_mask=target):
            after = play(child, take)
            for back in after.generate_legal_captures(from_mask=after.knights, to_mask=target):
                recovered = play(after, back)
                if recovered.attackers_mask(us, end) & board.queens and not exchange_on(recovered, end)[0]:
                    yield Explanation(move, "d_pawn_break_with_queen_backed_knight_against_fianchetto",
                                      ("After the c-pawn captures, a knight can take its place"
                                       " with queen support despite the opposing knight.",),
                                      lines=((move, take, back),))


@rule(moves=moves_by(chess.BISHOP, from_mask=chess.BB_BACKRANKS, capture=False, check=False))
def develop_against_central_knight(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        if not chess.BB_SQUARES[end] & (chess.BB_FILE_B | chess.BB_FILE_G):
            continue
        child = context.child(move)
        for knight in chess.scan_forward(child.attacks_mask(end) & CENTER & board.pieces_mask(chess.KNIGHT, not us)):
            if (board.attackers_mask(us, knight) & board.knights and not context.captures_on_landing(move)
                    and not exchange_on(board, knight)[0] and exchange_on(play(child, chess.Move.null()), knight)[0]):
                yield Explanation(move, "fianchetto_joins_knight_to_overload_defense_of_central_knight",
                                  ("Developing the bishop adds a second attack to the central knight."
                                   " If ignored, the exchanges on that square now win material.",),
                                  bindings=(("knight", knight),))


@rule(moves=moves_by(chess.KNIGHT, from_mask=CENTER, capture=False))
def retreat_from_double_attack(context, moves):
    board = context.board
    us = board.turn
    if board.is_check():
        return
    ignored = play(board, chess.Move.null())
    for move in moves:
        start, end = move.from_square, move.to_square
        rooks = chess.BB_KNIGHT_ATTACKS[end] & board.pieces_mask(chess.ROOK, us) & chess.BB_CORNERS
        pressure = board.attackers_mask(not us, start)
        if (not rooks or not pressure & board.bishops or not exchange_on(ignored, start)[0]
                or exchange_on(context.child(move), end)[0]):
            continue
        for trade in board.generate_legal_captures(from_mask=chess.BB_SQUARES[start], to_mask=pressure & board.knights):
            child = context.child(trade)
            replies = tuple(child.generate_legal_captures(from_mask=child.pawns, to_mask=chess.BB_SQUARES[trade.to_square]))
            if len(replies) == 2:
                yield Explanation(move, "central_knight_retreat_covers_rook_instead_of_trading_on_double_pawn_cover",
                                  ("A bishop and knight could win the central knight. Either neighboring pawn"
                                   " could recapture in a knight trade. The retreat covers the corner rook.",),
                                  lines=((move,), *((trade, back) for back in replies)),
                                  bindings=(("rook", chess.lsb(rooks)),))


@rule(when=exchanged_c_for_d)
def short_push_before_center_clash(context):
    board = context.board
    for target, long in context.query(double_pawn_advances).items():
        if not chess.BB_SQUARES[target] & chess.BB_FILE_D:
            continue
        short = chess.Move(long.from_square, (long.from_square + target) // 2)
        if not board.is_legal(short) or exchange_on(context.child(short), short.to_square)[0]:
            continue
        if not board.attackers_mask(board.turn, long.from_square) & board.bishops:
            continue
        child = context.child(long)
        for take in child.generate_legal_captures(from_mask=child.pawns & chess.BB_FILE_C, to_mask=chess.BB_SQUARES[target]):
            after = play(child, take)
            if not exchange_on(after, target)[0]:
                yield Explanation(short, "short_d_pawn_push_avoids_losing_pawn_to_c_file_capture",
                                  ("The short push releases the bishop. After a double push the c-pawn"
                                   " could capture without losing material in the local exchanges.",),
                                  lines=((short,), (long, take)))


@rule(moves=moves_by(chess.KNIGHT, from_mask=chess.BB_BACKRANKS, capture=False))
def develop_before_center_push(context, moves):
    board = context.board
    for target, push in context.query(double_pawn_advances).items():
        if not chess.BB_SQUARES[target] & CENTER:
            continue
        child = context.child(push)
        for take in child.generate_legal_captures(from_mask=child.knights, to_mask=chess.BB_SQUARES[target]):
            if exchange_on(play(child, take), target)[0]:
                continue
            for move in moves:
                covered = chess.BB_KNIGHT_ATTACKS[move.to_square] & CENTER
                if (covered.bit_count() == 2 and covered & chess.BB_SQUARES[target]
                        and not context.captures_on_landing(move)):
                    yield Explanation(move, "knight_covers_center_push_and_contests_other_central_file",
                                      ("An immediate advance loses a pawn to a knight. Development"
                                       " covers that advance and contests the other central file.",),
                                      lines=((move,), (push, take)))


@rule(moves=moves_by(chess.BISHOP, from_mask=chess.BB_BACKRANKS, capture=False))
def unpin_with_discovered_attack(context, moves):
    board = context.board
    us = board.turn
    for knight in board.pieces(chess.KNIGHT, us):
        if not board.is_pinned(us, knight):
            continue
        for queen in chess.scan_forward(board.attackers_mask(not us, knight) & board.queens):
            for move in moves:
                child = context.child(move)
                if child.is_pinned(us, knight) or exchange_on(child, move.to_square)[0]:
                    continue
                if chess.between(queen, move.to_square) & child.occupied != chess.BB_SQUARES[knight]:
                    continue
                if chess.BB_DIAG_ATTACKS[queen][0] & chess.BB_SQUARES[move.to_square]:
                    yield Explanation(move, "bishop_unpins_knight_with_discovered_attack_on_pinning_queen",
                                      ("The bishop steps between the knight and king."
                                       " Moving the knight can now expose an attack on the pinning queen.",),
                                      bindings=(("knight", knight), ("queen", queen)))
