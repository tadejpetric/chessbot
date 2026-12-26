"""When pressure along a long diagonal is worth more than a minor-piece trade."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import CENTER, moves_by
from ..registry import rule


@rule(moves=moves_by(chess.KNIGHT, capture=False))
def knight_covers_loose_bishop_target(context, moves):
    board = context.board
    us = board.turn
    bishops = board.pieces_mask(chess.BISHOP, not us)
    if not bishops:
        return
    for move in moves:
        end = move.to_square
        cover = chess.BB_KNIGHT_ATTACKS[end]
        if not cover & CENTER:
            continue
        for pawn in chess.scan_forward(cover & board.pieces_mask(chess.PAWN, us)):
            if board.is_attacked_by(us, pawn) or not board.attackers_mask(not us, pawn) & bishops:
                continue
            child = context.child(move)
            if exchange_on(child, end)[0]:
                continue
            for take in child.generate_legal_captures(from_mask=bishops, to_mask=chess.BB_SQUARES[pawn]):
                after = play(child, take)
                back = chess.Move(end, pawn)
                if after.is_legal(back) and not exchange_on(play(after, back), pawn)[0]:
                    yield Explanation(move, "knight_covers_loose_pawn_against_bishop_and_contests_center",
                                      ("The knight gains central influence and guards a loose pawn."
                                       " Taking the pawn would now lose the bishop.",),
                                      lines=((move, take, back),))


@rule(moves=moves_by(chess.BISHOP, target=chess.KNIGHT, check=False,
                     from_mask=chess.BB_FILE_B | chess.BB_FILE_G))
def trade_fianchetto_bishop(context, moves):
    board = context.board
    us = board.turn
    home = chess.BB_RANK_2 if us else chess.BB_RANK_7
    third = chess.BB_RANK_6 if us else chess.BB_RANK_3
    for move in moves:
        end = move.to_square
        if not chess.BB_SQUARES[move.from_square] & home or not chess.BB_SQUARES[end] & third:
            continue
        child = context.child(move)
        file = chess.BB_FILES[chess.square_file(end)]
        # A rook can enter the file. A pawn coming towards the center is
        # attractive only if the original pawn has already left the file.
        origins = child.rooks & file
        if not child.pieces_mask(chess.PAWN, not us) & file:
            origins |= child.pawns & (chess.BB_FILE_B | chess.BB_FILE_G)
        for reply in child.generate_legal_captures(from_mask=origins, to_mask=chess.BB_SQUARES[end]):
            if exchange_on(play(child, reply), end)[0]:
                continue
            if child.piece_type_at(reply.from_square) == chess.ROOK:
                yield Explanation(move, "fianchetto_exchange_activates_opposing_rook_on_knight_file",
                                  ("Trading the long-diagonal bishop lets a rook recapture"
                                   " safely down the file on the knight's square.",),
                                  lines=((move, reply),))
            else:
                yield Explanation(move, "fianchetto_exchange_allows_inward_recapture_without_doubled_pawns",
                                  ("Trading the long-diagonal bishop brings an opposing pawn"
                                   " toward the center without doubling pawns.",),
                                  lines=((move, reply),))


def rook_and_bishop_captures(board, rook, target):
    """The rook takes first and the bishop covers the opposing rook's reply."""
    take = chess.Move(rook, target)
    if not board.is_legal(take):
        return
    after = play(board, take)
    square = chess.BB_SQUARES[target]
    for back in after.generate_legal_captures(from_mask=after.rooks, to_mask=square):
        traded = play(after, back)
        for finish in traded.generate_legal_captures(from_mask=traded.bishops, to_mask=square):
            final = play(traded, finish)
            if not exchange_on(final, target)[0]:
                yield (take, back, finish), final


def cleared_rook_files(board, move, take, after):
    """The capturing pawn and the attacked knight both leave the rook's file."""
    us = board.turn
    end = move.to_square
    file = chess.BB_FILES[chess.square_file(take.from_square)]
    targets = file & board.pieces_mask(chess.KNIGHT, not us)
    chased = chess.BB_PAWN_ATTACKS[not us][end] & board.pieces_mask(chess.KNIGHT, us) & file
    if not (targets and chased and file & board.pieces_mask(chess.ROOK, us)):
        return
    if exchange_on(after, end)[0]:
        return
    # Cover the pawn's new square while getting out of its attack.
    retreats = chess.BB_KNIGHT_ATTACKS[end] & ~after.occupied
    for jump in after.generate_legal_moves(from_mask=chased, to_mask=retreats):
        clear = play(after, jump)
        if exchange_on(clear, jump.to_square)[0]:
            continue
        blockers = chess.BB_SQUARES[take.from_square] | chess.BB_SQUARES[jump.from_square]
        for target in chess.scan_forward(targets):
            attacks = clear.attackers_mask(us, target)
            if not attacks & clear.bishops:
                continue
            for rook in chess.scan_forward(attacks & file & clear.rooks):
                if chess.between(rook, target) & board.occupied == blockers:
                    yield jump, clear, rook, target


@rule(moves=moves_by(chess.PAWN, to_mask=CENTER, capture=False))
def pawn_break_uncovers_file(context, moves):
    board = context.board
    us = board.turn
    if not board.pieces_mask(chess.ROOK, us) or not board.pieces_mask(chess.BISHOP, us):
        return
    for move in moves:
        end = move.to_square
        if not board.attackers_mask(us, end) & board.pawns:
            continue
        for take in context.captures_on_landing(move):
            if board.piece_type_at(take.from_square) != chess.PAWN:
                continue
            after = play(context.child(move), take)
            for jump, clear, rook, target in cleared_rook_files(board, move, take, after):
                push = chess.Move(end, end - 8 if us else end + 8)
                if not clear.is_legal(push):
                    continue
                for line, final in rook_and_bishop_captures(play(clear, push), rook, target):
                    witness = (move, take, jump, push, *line)
                    yield Explanation(move, "center_break_and_knight_escape_open_rook_file_for_bishop",
                                      ("After the pawn capture the attacked knight can leave the file"
                                       " while covering the contested square. If the pawn advances,"
                                       " rook and bishop can take the opposing knight together.",),
                                      lines=(witness,), bindings=(("rook", rook), ("knight", target)))
                    attacked = final.attacks_mask(target) & final.pieces_mask(chess.ROOK, not us)
                    if attacked:
                        yield Explanation(move, "bishop_finishes_file_exchange_with_tempo_on_second_rook",
                                          ("After the exchanges on the cleared file, the bishop attacks"
                                           " the other rook from the knight's former square.",),
                                          lines=(witness,), bindings=(("second_rook", chess.lsb(attacked)),))


@rule(moves=moves_by(chess.ROOK, from_mask=chess.BB_CORNERS, to_mask=chess.BB_BACKRANKS, capture=False))
def corner_rook_behind_knight(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        end = move.to_square
        file = chess.BB_FILES[chess.square_file(end)]
        if (file & board.pieces_mask(chess.PAWN, us) or not file & board.pieces_mask(chess.ROOK, not us)
                or context.captures_on_landing(move)):
            continue
        child = context.child(move)
        targets = file & child.attacks_mask(end) & board.pieces_mask(chess.KNIGHT, us)
        for take in child.generate_legal_captures(from_mask=child.bishops, to_mask=targets):
            after = play(child, take)
            back = chess.Move(end, take.to_square)
            if after.is_legal(back) and not exchange_on(play(after, back), take.to_square)[0]:
                yield Explanation(move, "corner_rook_joins_opposing_rook_file_behind_bishop_target",
                                  ("The corner rook meets the opposing rook on a half-open file."
                                   " It can recapture if the opposing bishop takes the knight.",),
                                  lines=((move, take, back),))
