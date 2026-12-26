"""Recovering a wing pawn by queen and contesting the long diagonal."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import CENTER, EDGE_FILES, moves_by
from ..registry import rule


@rule(moves=moves_by(chess.KNIGHT, from_mask=chess.BB_BACKRANKS, capture=False))
def develop_behind_supported_center(context, moves):
    board = context.board
    us = board.turn
    own = board.pieces_mask(chess.PAWN, us)
    for move in moves:
        for pawn in chess.scan_forward(chess.BB_KNIGHT_ATTACKS[move.to_square] & own & CENTER):
            if not board.attackers_mask(us, pawn) & own:
                continue
            child = context.child(move)
            for take in child.generate_legal_captures(from_mask=child.pawns, to_mask=chess.BB_SQUARES[pawn]):
                back = chess.Move(move.to_square, pawn)
                after = play(child, take)
                if after.is_legal(back) and not exchange_on(play(after, back), pawn)[0]:
                    yield Explanation(move, "develop_knight_with_alternative_to_pawn_recapture_in_center",
                                      ("A pawn already guards the center. Developing the knight gives"
                                       " a safe recapture that keeps the supporting pawn in place.",),
                                      lines=((move, take, back),))


@rule(moves=moves_by(chess.BISHOP, from_mask=chess.BB_BACKRANKS, check=True, capture=False))
def developing_check_obstructs_knight(context, moves):
    board = context.board
    them = not board.turn
    if not board.has_castling_rights(them):
        return
    knights = board.pieces_mask(chess.KNIGHT, them) & chess.BB_BACKRANKS
    for move in moves:
        child = context.child(move)
        if exchange_on(child, move.to_square)[0]:
            continue
        for block in child.generate_legal_moves(from_mask=child.bishops & chess.BB_BACKRANKS):
            if child.is_capture(block) or not chess.BB_KNIGHT_ATTACKS[block.to_square] & knights:
                continue
            if (not child.attackers_mask(them, block.to_square) & child.knights & ~chess.BB_BACKRANKS
                    or not child.attacks_mask(move.to_square) & chess.BB_SQUARES[block.to_square]):
                continue
            after = play(child, block)
            for retreat in after.generate_legal_moves(from_mask=chess.BB_SQUARES[move.to_square]):
                if after.is_capture(retreat) or not board.attacks_mask(move.from_square) & chess.BB_SQUARES[retreat.to_square]:
                    continue
                ready = play(after, retreat)
                if (not exchange_on(ready, retreat.to_square)[0]
                        and any(play(ready, chess.Move.null()).generate_castling_moves())):
                    yield Explanation(move, "bishop_check_draws_bishop_onto_knight_development_square",
                                      ("The opposing bishop can block on a square shared by both knights."
                                       " The checking bishop can then retreat and leave castling available.",),
                                      lines=((move, block, retreat),))
                    break


def queen_recovery(board, target):
    """The queen approaches a loose pawn on its file, also targeting the king's shelter."""
    king = board.king(not board.turn)
    if king is None:
        return
    shelter = chess.BB_KING_ATTACKS[king] & board.pieces_mask(chess.PAWN, not board.turn)
    for move in board.generate_legal_moves(from_mask=board.queens, to_mask=chess.BB_FILES[chess.square_file(target)]):
        if board.is_capture(move):
            continue
        child = play(board, move)
        attacks = child.attacks_mask(move.to_square)
        if attacks & chess.BB_SQUARES[target] and attacks & shelter and not exchange_on(child, move.to_square)[0]:
            yield move


@rule(moves=moves_by(chess.PAWN, from_mask=CENTER, target=chess.PAWN))
def opening_the_long_diagonal(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        if context.captures_on_landing(move) or chess.BB_SQUARES[move.to_square] & CENTER:
            continue
        child = context.child(move)
        for approach in queen_recovery(child, move.to_square):
            after = play(child, approach)
            for push in after.generate_legal_moves(from_mask=after.pawns):
                if abs(push.from_square - push.to_square) != 16:
                    continue
                if not chess.BB_PAWN_ATTACKS[us][push.to_square] & chess.BB_SQUARES[move.to_square]:
                    continue
                for bishop in chess.scan_forward(board.pieces_mask(chess.BISHOP, us) & chess.BB_BACKRANKS):
                    if board.attacks_mask(bishop) & chess.BB_SQUARES[push.from_square]:
                        yield Explanation(move, "take_flank_pawn_with_double_push_to_hold_it",
                                          ("The opponent can pursue the pawn by queen on the open file."
                                           " A double push can cover it and free a home bishop.",),
                                          lines=((move, approach, push),))


@rule(moves=moves_by(chess.QUEEN, capture=False))
def attack_on_open_file(context, moves):
    board = context.board
    us = board.turn
    enemy = board.pieces_mask(chess.PAWN, not us)
    files = {chess.square_file(move.to_square) for move in moves}
    for pawn in chess.scan_forward(enemy & ~(CENTER | chess.BB_BACKRANKS)):
        if chess.square_file(pawn) not in files:
            continue
        if board.is_attacked_by(not us, pawn) or board.is_attacked_by(us, pawn):
            continue
        for move in queen_recovery(board, pawn):
            yield Explanation(move, "queen_targets_loose_pawn_on_file_and_king_shelter",
                              ("The queen attacks a loose pawn down its file and a pawn next to the king.",),
                              bindings=(("pawn", pawn),), lines=((move,),))


def vacates_bishop_diagonal(board, move):
    home = board.pieces_mask(chess.BISHOP, board.turn) & chess.BB_BACKRANKS
    return board.attackers_mask(board.turn, move.from_square) & home


def covered_chases(board, queen, guard):
    for push in board.generate_legal_moves(from_mask=board.pawns):
        if (abs(push.from_square - push.to_square) == 16
                and chess.BB_PAWN_ATTACKS[board.turn][push.to_square] & chess.BB_SQUARES[queen]
                and board.attackers_mask(board.turn, push.to_square) & guard
                and vacates_bishop_diagonal(board, push)):
            yield push


@rule(moves=moves_by(chess.PAWN, capture=False))
def queen_chase(context, moves):
    board = context.board
    us = board.turn
    queens = board.pieces_mask(chess.QUEEN, not us)
    if not queens:
        return
    pawns = board.pieces_mask(chess.PAWN, us)
    for queen in chess.scan_forward(queens):
        for push in covered_chases(board, queen, pawns):
            if not exchange_on(context.child(push), push.to_square)[0]:
                yield Explanation(push, "supported_double_push_chases_queen_freeing_bishop",
                                  ("A pawn-backed double push attacks the queen and clears a bishop diagonal.",),
                                  lines=((push,),))
        targets = board.attacks_mask(queen) & pawns
        if not targets:
            continue
        for move in moves:
            if abs(move.from_square - move.to_square) != 8:
                continue
            child = context.child(move)
            for take in child.generate_legal_captures(from_mask=chess.BB_SQUARES[queen], to_mask=targets):
                after = play(child, take)
                for push in covered_chases(after, take.to_square, chess.BB_SQUARES[move.to_square]):
                    chased = play(after, push)
                    if board.attackers_mask(us, push.to_square) & pawns or exchange_on(chased, push.to_square)[0]:
                        continue
                    # The chasing pawn itself can screen its guard from the queen.
                    if chased.attacks_mask(take.to_square) & chess.BB_SQUARES[move.to_square]:
                        continue
                    yield Explanation(move, "prepare_supported_double_push_after_queen_takes_pawn",
                                      ("If the queen takes the pawn, the advance supports a double push"
                                       " that chases her and frees a bishop.",), lines=((move, take, push),))


@rule(moves=moves_by(chess.PAWN, from_mask=EDGE_FILES, capture=False))
def prevent_queen_chase(context, moves):
    """The edge lever makes a recapture expose the rook behind the pawn."""
    board = context.board
    us = board.turn
    if not board.pieces_mask(chess.QUEEN, us):
        return
    for move in moves:
        if abs(move.from_square - move.to_square) != 16:
            continue
        file = chess.BB_FILES[chess.square_file(move.to_square)]
        rooks = board.pieces_mask(chess.ROOK, us) & file
        targets = board.pieces_mask(chess.ROOK, not us) & file
        if not rooks or not targets:
            continue
        for take in board.generate_legal_captures(from_mask=board.queens, to_mask=board.pawns):
            for chase in covered_chases(play(board, take), take.to_square, board.pawns & file):
                child = context.child(move)
                if not child.is_legal(chase):
                    continue
                attacked = play(child, chase)
                lever = chess.Move(move.to_square, chase.to_square)
                if not attacked.is_legal(lever):
                    continue
                after = play(attacked, lever)
                for back in after.generate_legal_captures(from_mask=after.pawns & file,
                                                          to_mask=chess.BB_SQUARES[chase.to_square]):
                    opened = play(after, back)
                    for win in opened.generate_legal_captures(from_mask=rooks, to_mask=targets):
                        if not exchange_on(play(opened, win), win.to_square)[0]:
                            yield Explanation(move, "edge_lever_preempts_queen_chase_by_exposing_rook",
                                              ("Taking now allows a supported pawn chase. Pushing the edge pawn"
                                               " first can open a winning rook capture if the pawns trade.",),
                                              lines=((take, chase), (move, chase, lever, back, win)))


@rule(moves=moves_by(chess.KING, capture=False))
def castle_before_blocking_file(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        if not board.is_castling(move):
            continue
        child = context.child(move)
        for take in child.generate_legal_captures(from_mask=child.pawns & CENTER, to_mask=child.pawns & ~CENTER):
            after = play(child, take)
            for approach in queen_recovery(after, take.to_square):
                screen = chess.between(approach.to_square, take.to_square)
                for knight in board.generate_legal_moves(from_mask=board.knights & chess.BB_BACKRANKS, to_mask=screen):
                    yield Explanation(move, "castle_preserving_queen_route_to_gambit_pawn",
                                      ("Castling leaves a queen route to pursue the pawn after the capture."
                                       " Developing the knight would block the file.",),
                                      lines=((move, take, approach), (knight,)))


@rule(moves=moves_by(chess.QUEEN, capture=False))
def queen_file_retreat(context, moves):
    board = context.board
    us = board.turn
    enemy = board.pieces_mask(chess.PAWN, not us)
    for move in moves:
        if not board.attackers_mask(not us, move.from_square) & (board.pawns | board.knights):
            continue
        end = move.to_square
        file = chess.BB_FILES[chess.square_file(end)]
        child = context.child(move)
        target = child.attacks_mask(end) & enemy & file
        if not target or exchange_on(child, end)[0]:
            continue
        king = child.king(not us)
        if king is not None and child.attacks_mask(end) & chess.BB_KING_ATTACKS[king] & enemy:
            yield Explanation(move, "queen_retreat_attacks_file_pawn_and_shelter",
                              ("The queen escapes and attacks both a pawn down the file and one next to the king.",),
                              bindings=(("pawn", chess.lsb(target)),), lines=((move,),))
        guard = child.attacks_mask(end) & child.pieces_mask(chess.BISHOP, us)
        guard &= ~(file | chess.BB_BACKRANKS)
        if guard and file & chess.BB_SQUARES[move.from_square] and chess.BB_BACKRANKS & chess.BB_SQUARES[end]:
            yield Explanation(move, "queen_retreat_keeps_file_and_covers_developed_bishop",
                              ("The queen returns along the file, keeping pressure on the pawn"
                               " and covering a bishop off the file.",),
                              bindings=(("bishop", chess.lsb(guard)),), lines=((move,),))


@rule(moves=moves_by(chess.KNIGHT, capture=False))
def knight_blocks_file_with_tempo_route(context, moves):
    board = context.board
    us = board.turn
    queens = board.pieces_mask(chess.QUEEN, not us)
    if not queens:
        return
    for move in moves:
        end = move.to_square
        if not board.attackers_mask(us, end) & board.bishops:
            continue
        child = context.child(move)
        if exchange_on(child, end)[0]:
            continue
        for queen in chess.scan_forward(queens):
            file = chess.BB_FILES[chess.square_file(queen)]
            pawn = (board.attacks_mask(queen) | child.attacks_mask(queen)) & file & board.pieces_mask(chess.PAWN, us)
            if not pawn:
                continue
            if (not pawn & child.attacks_mask(queen)
                    and chess.BB_KNIGHT_ATTACKS[end] & CENTER & board.pieces_mask(chess.PAWN, not us)):
                ready = play(child, chess.Move.null())
                chase = chess.BB_KNIGHT_ATTACKS[queen] & ~board.occupied
                if any(not exchange_on(play(ready, step), step.to_square)[0]
                       for step in ready.generate_legal_moves(from_mask=chess.BB_SQUARES[end], to_mask=chase)):
                    yield Explanation(move, "knight_screens_pawn_on_queen_file_with_chase_available",
                                      ("Under bishop cover the knight interrupts a queen's attack on a pawn,"
                                       " attacks the center and can jump again to chase the queen.",),
                                      lines=((move,),))
            if (chess.BB_KNIGHT_ATTACKS[end] & queens and chess.BB_KNIGHT_ATTACKS[end] & CENTER
                    and child.attacks_mask(queen) & pawn):
                yield Explanation(move, "bishop_supported_knight_chases_queen_off_pawn_file",
                                  ("A bishop supports the knight's attack on the queen."
                                   " The queen is attacking a pawn on its file.",), lines=((move,),))


@rule(moves=moves_by(chess.BISHOP, capture=False, from_mask=chess.BB_BACKRANKS))
def bishop_covers_knight_chase(context, moves):
    board = context.board
    us = board.turn
    queen = board.pieces_mask(chess.QUEEN, us)
    if not queen:
        return
    for q in chess.scan_forward(queen):
        file = chess.BB_FILES[chess.square_file(q)]
        pawn = board.attacks_mask(q) & file & board.pieces_mask(chess.PAWN, not us)
        if not pawn:
            continue
        for move in moves:
            child = context.child(move)
            chase = child.attacks_mask(move.to_square) & chess.BB_KNIGHT_ATTACKS[q] & ~child.occupied
            if not chase or exchange_on(child, move.to_square)[0]:
                continue
            between = chess.between(q, chess.lsb(pawn))
            for develop in child.generate_legal_moves(from_mask=child.knights & chess.BB_BACKRANKS, to_mask=between):
                via = develop.to_square
                covers = child.attackers_mask(not us, via) & child.bishops
                if covers and chess.BB_KNIGHT_ATTACKS[via] & chase:
                    yield Explanation(move, "bishop_develops_covering_knight_chase_from_queen_file",
                                      ("A knight can develop on the queen's file under bishop cover."
                                       " The developing bishop guards a square it could use to chase the queen.",),
                                      bindings=(("chase", chess.lsb(chess.BB_KNIGHT_ATTACKS[via] & chase)),),
                                      lines=((move, develop),))


@rule(moves=moves_by(chess.KNIGHT, target=chess.BISHOP))
def exchange_before_queen_can_recapture(context, moves):
    board = context.board
    them = not board.turn
    queens = board.pieces_mask(chess.QUEEN, them)
    for move in moves:
        end = move.to_square
        replies = context.captures_on_landing(move)
        if not replies or any(board.piece_type_at(reply.from_square) != chess.PAWN for reply in replies):
            continue
        for queen in chess.scan_forward(queens):
            screen = chess.between(queen, end) & board.occupied
            if screen.bit_count() != 1 or not screen & board.pieces_mask(chess.KNIGHT, them):
                continue
            child = context.child(move)
            for reply in replies:
                after = play(child, reply)
                file = chess.BB_FILES[chess.square_file(end)]
                if (after.pieces_mask(chess.PAWN, them) & file).bit_count() >= 2:
                    yield Explanation(move, "take_bishop_doubling_pawns_while_knight_blocks_queen",
                                      ("Only pawns can recapture the knight. A knight obstructs the queen's"
                                       " line, so the pawn recapture doubles pawns.",),
                                      bindings=(("screen", chess.lsb(screen)),), lines=((move, reply),))
