"""Attacks down a doubled rook file and the defense of its last pawn."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import moves_by
from ..registry import rule


@rule(moves=moves_by(chess.ROOK, from_mask=chess.BB_CORNERS, capture=False, to_mask=chess.BB_BACKRANKS))
def double_rooks_against_shelter(context, moves):
    board = context.board
    us = board.turn
    shelter = chess.BB_KING_ATTACKS[board.king(not us)] & board.pieces_mask(chess.PAWN, not us)
    if not shelter or board.pieces_mask(chess.ROOK, us).bit_count() < 2:
        return
    for move in moves:
        end = move.to_square
        file = chess.BB_FILES[chess.square_file(end)]
        if not shelter & file or context.captures_on_landing(move):
            continue
        child = context.child(move)
        for rook in chess.scan_forward(child.attacks_mask(end) & board.pieces_mask(chess.ROOK, us) & file):
            if child.attacks_mask(rook) & shelter & file:
                yield Explanation(move, "corner_rook_doubles_against_shelter_pawn",
                                  ("The rook crosses the back rank to double against a pawn beside the king.",),
                                  bindings=(("front", rook), ("pawn", chess.lsb(shelter & file))), lines=((move,),))


@rule(moves=moves_by(chess.ROOK, capture=False))
def invading_rook_returns_to_defend_shelter(context, moves):
    board = context.board
    us = board.turn
    second, seventh = (chess.BB_RANK_2, chess.BB_RANK_7) if us else (chess.BB_RANK_7, chess.BB_RANK_2)
    if board.pieces_mask(chess.ROOK, not us).bit_count() < 2:
        return
    pawns = chess.BB_KING_ATTACKS[board.king(us)] & board.pieces_mask(chess.PAWN, us) & second
    for move in moves:
        start, end = move.from_square, move.to_square
        if not (chess.BB_SQUARES[start] & seventh and chess.BB_SQUARES[end] & second
                and not context.captures_on_landing(move)):
            continue
        child = context.child(move)
        for pawn in chess.scan_forward(child.attacks_mask(end) & pawns):
            file = chess.BB_FILES[chess.square_file(pawn)]
            for take in child.generate_legal_captures(from_mask=child.rooks & file, to_mask=chess.BB_SQUARES[pawn]):
                if not child.attackers_mask(not us, take.from_square) & child.rooks & file:
                    continue
                after = play(child, take)
                back = chess.Move(end, pawn)
                if after.is_legal(back) and exchange_on(child, pawn)[0] == 0:
                    yield Explanation(move, "seventh_rank_rook_returns_to_defend_pawn_against_doubled_rooks",
                                      ("The invading rook returns to the second rank and can recapture"
                                       " if the opposing doubled rooks take a shelter pawn.",), lines=((move, take, back),))


@rule(moves=moves_by(chess.ROOK, target=chess.PAWN))
def rook_enters_with_queen_mate_threat(context, moves):
    board = context.board
    us = board.turn
    king = board.king(not us)
    if not board.pieces_mask(chess.QUEEN, us):
        return
    for move in moves:
        end = move.to_square
        if (not chess.BB_KING_ATTACKS[king] & chess.BB_SQUARES[end] or context.captures_on_landing(move)
                or move in context.checking_moves):
            continue
        child = context.child(move)
        targets = child.attacks_mask(end) & chess.BB_KING_ATTACKS[king]
        passed = play(child, chess.Move.null())
        for check in passed.generate_legal_captures(from_mask=passed.queens, to_mask=targets):
            if play(passed, check).is_checkmate():
                yield Explanation(move, "rook_takes_shelter_pawn_supporting_queen_mate",
                                  ("The rook takes a shelter pawn safely. A pass would allow the queen"
                                   " to capture beside it with mate.",),
                                  bindings=(("mate", check.to_square),), lines=((move,),))


@rule(moves=moves_by(chess.QUEEN, capture=False))
def queen_offers_trade_to_defend_mate(context, moves):
    board = context.board
    us = board.turn
    if board.is_check() or not board.pieces_mask(chess.QUEEN, not us):
        return
    shelter = chess.BB_KING_ATTACKS[board.king(us)] & board.pieces_mask(chess.PAWN, us)
    if not chess.BB_KING_ATTACKS[board.king(us)] & board.pieces_mask(chess.ROOK, not us):
        return
    rival = play(board, chess.Move.null())
    for mate in rival.generate_legal_captures(from_mask=rival.queens, to_mask=shelter):
        if not play(rival, mate).is_checkmate():
            continue
        for move in moves:
            end = move.to_square
            if not board.attackers_mask(us, end) & board.pawns:
                continue
            child = context.child(move)
            take = chess.Move(mate.from_square, end)
            if not (child.is_legal(take) and child.is_legal(mate)
                    and child.attacks_mask(end) & chess.BB_SQUARES[mate.from_square]):
                continue
            defend = chess.Move(end, mate.to_square)
            if not play(child, mate).is_legal(defend):
                continue
            after = play(child, take)
            for back in after.generate_legal_captures(from_mask=after.pawns, to_mask=chess.BB_SQUARES[end]):
                yield Explanation(move, "pawn_backed_queen_trade_prevents_rook_supported_mate",
                                  ("The queen attacks the opposing queen under pawn cover."
                                   " It can also take that queen on the threatened mating square.",),
                                  lines=((move, mate, defend), (move, take, back)))


@rule(moves=moves_by(chess.ROOK, capture=False))
def use_pinned_pawn_against_queen(context, moves):
    board = context.board
    us = board.turn
    home = chess.BB_RANK_1 if us else chess.BB_RANK_8
    rear = board.pieces_mask(chess.ROOK, us) & home
    if not rear or not board.pieces_mask(chess.ROOK, us) & ~home:
        return
    for move in moves:
        if chess.BB_SQUARES[move.from_square] & home:
            continue
        end = move.to_square
        pawns = board.attackers_mask(not us, end) & board.pawns
        if not pawns:
            continue
        child = context.child(move)
        for take in context.captures_on_landing(move):
            if not (child.piece_type_at(take.from_square) == chess.QUEEN
                    and child.attacks_mask(end) & chess.BB_SQUARES[take.from_square]):
                continue
            after = play(child, take)
            for back in after.generate_legal_captures(from_mask=rear, to_mask=chess.BB_SQUARES[end]):
                recaptured = play(after, back)
                for pawn in chess.scan_forward(pawns):
                    if recaptured.is_pinned(not us, pawn) and not recaptured.is_legal(chess.Move(pawn, end)):
                        yield Explanation(move, "rook_attacks_queen_on_square_covered_by_pinned_pawn",
                                          ("The front rook attacks a queen, keeping its partner on the back rank."
                                           " If the queen takes and the rear rook recaptures,"
                                           " the pawn cannot take the rook because it is pinned.",),
                                          bindings=(("pawn", pawn),), lines=((move, take, back),))


@rule(moves=moves_by(chess.ROOK, capture=False, to_mask=chess.BB_BACKRANKS))
def rook_returns_to_guard_attacked_rook(context, moves):
    board = context.board
    us = board.turn
    seventh = chess.BB_RANK_7 if us else chess.BB_RANK_2
    for move in moves:
        end = move.to_square
        if not chess.BB_SQUARES[move.from_square] & seventh or context.captures_on_landing(move):
            continue
        child = context.child(move)
        rooks = child.attacks_mask(end) & board.pieces_mask(chess.ROOK, us) & chess.BB_BACKRANKS
        for take in child.generate_legal_captures(from_mask=child.queens, to_mask=rooks):
            back = chess.Move(end, take.to_square)
            if child.gives_check(take) and play(child, take).is_legal(back):
                yield Explanation(move, "rook_returns_from_seventh_to_meet_checking_queen_capture",
                                  ("The invading rook returns to the back rank. It can recapture if the queen"
                                   " takes its partner with check.",), lines=((move, take, back),))
