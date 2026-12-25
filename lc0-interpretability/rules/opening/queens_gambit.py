"""The c-pawn offer, bishop placement and who can recapture on the long diagonal."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, play
from ..queries import CENTER, moves_by
from ..registry import rule


@rule(moves=moves_by(chess.PAWN, target=chess.PAWN, from_mask=CENTER, to_mask=chess.BB_FILE_C))
def accept_before_c_pawn_break(context, moves):
    board = context.board
    us = board.turn
    for move in moves:
        if context.captures_on_landing(move):
            continue
        # The other central pawn can answer by releasing the king bishop
        # but a knight already controls its two-step advance.
        center = move.to_square + 2
        if not board.attackers_mask(us, center) & board.knights:
            continue
        child = context.child(move)
        step = 8 if us else -8
        develop = chess.Move(center + 2 * step, center + step)
        if child.piece_type_at(develop.from_square) != chess.PAWN or not child.is_legal(develop):
            continue
        after = play(child, develop)
        challenge = chess.Move(move.to_square - 3 * step, move.to_square - step)
        if after.piece_type_at(challenge.from_square) != chess.PAWN or not after.is_legal(challenge):
            continue
        counter = play(after, challenge)
        for back in counter.generate_legal_captures(from_mask=counter.bishops, to_mask=chess.BB_SQUARES[move.to_square]):
            take = chess.Move(challenge.to_square, move.to_square + 1)
            if (play(counter, back).is_legal(take) and board.piece_type_at(take.to_square) == chess.PAWN):
                yield Explanation(move, "accept_c_pawn_with_knight_restraining_center_and_c_pawn_break",
                                  ("A knight controls the opposing e-pawn's two-step advance."
                                   " If that pawn frees the bishop to recover the c-pawn,"
                                   " our own c-pawn can challenge the d-pawn first.",),
                                  bindings=(("center", center),), lines=((move, develop, challenge, back, take),))


@rule(moves=moves_by(chess.PAWN, capture=False, from_mask=chess.BB_FILE_G))
def fianchetto_with_bishop_interposition(context, moves):
    board = context.board
    us = board.turn
    home = 0 if us else 7
    step = 8 if us else -8
    bishop = chess.square(5, home)
    if not (board.piece_at(bishop) == chess.Piece(chess.BISHOP, us)
            and board.piece_at(chess.square(2, home)) == chess.Piece(chess.BISHOP, us)):
        return
    for move in moves:
        if move.from_square != bishop + 1 + step or move.to_square != move.from_square + step:
            continue
        child = context.child(move)
        for capture in child.generate_legal_captures(from_mask=board.pawns & CENTER, to_mask=board.pawns & chess.BB_FILE_C):
            # The d-pawn is under knight cover. The c-pawn can be
            # pursued by a queen check instead of the king bishop.
            center = capture.to_square + 1
            if (board.piece_at(center) != chess.Piece(chess.PAWN, us)
                    or not board.attackers_mask(us, center) & board.knights):
                continue
            taken = play(child, capture)
            checks = tuple(check for check in taken.generate_legal_moves(from_mask=taken.queens)
                           if taken.gives_check(check)
                           and play(taken, check).attacks_mask(check.to_square) & chess.BB_SQUARES[capture.to_square])
            if not checks:
                continue
            for check in child.generate_legal_moves(from_mask=child.bishops & chess.BB_BACKRANKS):
                if not child.gives_check(check):
                    continue
                block = chess.Move(bishop - 3, bishop - 2 + step)
                checked = play(child, check)
                if checked.is_legal(block) and not checked.is_capture(block):
                    yield Explanation(move, "prepare_fianchetto_with_queen_check_and_bishop_interposition",
                                      ("The g-pawn opens the king bishop's diagonal."
                                       " The other bishop can meet a check and the queen can chase"
                                       " the captured c-pawn with check.",),
                                      lines=((move, check, block), (move, capture, checks[0])))


@rule(moves=moves_by(chess.BISHOP, capture=False, from_mask=chess.BB_FILE_C & chess.BB_BACKRANKS))
def bishop_and_knight_on_c_pawn(context, moves):
    board = context.board
    us = board.turn
    pawns = board.pieces_mask(chess.PAWN, not us) & chess.BB_FILE_C & (chess.BB_RANK_7 if us else chess.BB_RANK_2)
    if not pawns:
        return
    for move in moves:
        child = context.child(move)
        if not child.attacks_mask(move.to_square) & pawns or context.captures_on_landing(move):
            continue
        for pawn in chess.scan_forward(pawns):
            landing = chess.BB_KNIGHT_ATTACKS[pawn] & chess.BB_FILE_B
            ready = play(child, chess.Move.null())
            posts = [jump.to_square for jump in ready.generate_legal_moves(from_mask=ready.knights, to_mask=landing)
                     if not exchange_on(play(ready, jump), jump.to_square)[0]]
            reached = landing & board.pieces_mask(chess.KNIGHT, us)
            for post in (*posts, *chess.scan_forward(reached)):
                yield Explanation(move, "bishop_develops_with_knight_route_to_double_pressure_on_c_pawn",
                                  ("The bishop develops against the enemy c-pawn."
                                   " A knight can join the attack from the b-file.",),
                                  bindings=(("pawn", pawn), ("post", post)), lines=((move,),))


@rule(moves=moves_by(chess.KNIGHT, from_mask=chess.BB_BACKRANKS, capture=False))
def develop_under_diagonal_cover(context, moves):
    """Distinguish a ready knight jump from one that needs bishop support first."""
    board = context.board
    us = board.turn
    own = board.pieces_mask(chess.PAWN, us)
    for move in moves:
        end = move.to_square
        targets = chess.BB_KNIGHT_ATTACKS[end] & CENTER & board.pieces_mask(chess.PAWN, not us)
        if not any(board.attackers_mask(us, target) & own for target in chess.scan_forward(targets)):
            continue
        direct = context.child(move)
        loss, line = exchange_on(direct, end)
        if not loss:
            yield Explanation(move, "knight_develops_to_join_pawn_attack_on_center",
                              ("A knight can safely join a pawn's attack on a central pawn.",),
                              lines=((move, *line),))
            continue
        take = line[0]
        if board.piece_type_at(take.from_square) != chess.KNIGHT:
            continue
        for develop in context.query(moves_by(chess.BISHOP, from_mask=chess.BB_BACKRANKS, capture=False)):
            child = context.child(develop)
            if (not child.attacks_mask(develop.to_square) & chess.BB_SQUARES[end]
                    or context.captures_on_landing(develop)):
                continue
            # Verify the recapture after the opponent completes development.
            # Other replies can also leave this plan available.
            for castle in child.generate_castling_moves():
                ready = play(child, castle)
                if not ready.is_legal(move):
                    continue
                jumped = play(ready, move)
                back = chess.Move(develop.to_square, end)
                if jumped.is_legal(take) and play(jumped, take).is_legal(back):
                    yield Explanation(develop, "bishop_prepares_knight_development_against_central_knight",
                                      ("Immediate development loses the knight. The bishop prepares to"
                                       " recapture on its destination after the opposing king castles.",),
                                      lines=((develop, castle, move, take, back), (move, take)))


@rule(moves=moves_by(chess.PAWN, from_mask=chess.BB_FILE_C, capture=False))
def prepare_d_pawn_advance(context, moves):
    """Support d5 while retaining the option to bring the c8 bishop out."""
    board = context.board
    us = board.turn
    step = 8 if us else -8
    back = chess.BB_RANK_1 if us else chess.BB_RANK_8
    bishops = board.pieces_mask(chess.BISHOP, us) & back & chess.BB_FILE_C
    if not bishops:
        return
    for move in moves:
        if move.from_square != chess.lsb(bishops) + step or move.to_square != move.from_square + step:
            continue
        target = move.to_square + step + 1
        advance = chess.Move(move.from_square + 1, target)
        opponent = target + step
        enemy = board.pieces_mask(chess.PAWN, not us)
        attacks = board.attackers_mask(not us, target)
        if (not board.is_legal(advance) or not board.piece_type_at(advance.from_square) == chess.PAWN
                or not chess.BB_SQUARES[opponent] & enemy
                or not attacks & enemy & chess.BB_FILE_C
                or not board.attackers_mask(us, target) & board.knights
                or (attacks | board.attackers_mask(not us, opponent)) & board.knights):
            continue
        # The e-pawn can reinforce the opposing center. After our
        # counteradvance the c-pawn can take back and the bishop is free.
        child = context.child(move)
        reinforce = chess.Move(opponent + 2 * step + 1, opponent + step + 1)
        if not child.is_legal(reinforce) or child.piece_type_at(reinforce.from_square) != chess.PAWN:
            continue
        ready = play(child, reinforce)
        if not ready.is_legal(advance):
            continue
        after = play(ready, advance)
        if not after.attacks_mask(chess.lsb(bishops)) & chess.BB_SQUARES[target + 2]:
            continue
        for take in after.generate_legal_captures(from_mask=enemy & chess.BB_FILE_C, to_mask=chess.BB_SQUARES[target]):
            back_move = chess.Move(move.to_square, target)
            if play(after, take).is_legal(back_move):
                yield Explanation(move, "c_pawn_prepares_contested_d_pawn_advance_before_knight_development",
                                  ("The c-pawn prepares to recapture on the contested d-file before the"
                                   " opposing knights can reinforce the center. The queen bishop keeps an"
                                   " open diagonal once the d-pawn advances.",),
                                  lines=((move, reinforce, advance, take, back_move),))
