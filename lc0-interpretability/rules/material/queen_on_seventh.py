"""When a knight screens a queen from a fight on the second rank."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, material_gain, play
from ..queries import moves_by
from ..registry import rule


def invaded_rank(context):
    board = context.board
    us = board.turn
    second = chess.BB_RANK_2 if us else chess.BB_RANK_7
    if board.pieces_mask(chess.QUEEN, not us) & second:
        return second
    return chess.BB_EMPTY


@rule(when=invaded_rank)
def knight_connects_rooks_and_knights(context):
    board = context.board
    us = board.turn
    knights = context.query(invaded_rank) & board.pieces_mask(chess.KNIGHT, us)
    corners = board.pieces_mask(chess.ROOK, us) & chess.BB_CORNERS
    if not knights or not corners:
        return
    for move in context.query(moves_by(chess.KNIGHT, from_mask=chess.BB_BACKRANKS, capture=False)):
        guarded = chess.BB_KNIGHT_ATTACKS[move.to_square] & knights
        if not guarded:
            continue
        child = context.child(move)
        for seize in child.generate_legal_captures(from_mask=child.queens, to_mask=corners):
            after = play(child, seize)
            corner = chess.BB_SQUARES[seize.to_square]
            for retake in after.generate_legal_captures(from_mask=after.rooks, to_mask=corner):
                if not chess.between(retake.from_square, seize.to_square) & chess.BB_SQUARES[move.from_square]:
                    continue
                for take in child.generate_legal_captures(from_mask=child.rooks, to_mask=guarded):
                    back = chess.Move(move.to_square, take.to_square)
                    if play(child, take).is_legal(back):
                        yield Explanation(move, "knight_links_rooks_and_backs_knight_on_invaded_rank",
                                          ("The knight clears a rook recapture in the corner."
                                           " It can also replace the other knight if the rook takes it.",),
                                          lines=((move, seize, retake), (move, take, back)))


def queen_takes_attacker(board, capture):
    """Can the queen take the rook attacking her without a recapture?"""
    return (board.piece_type_at(capture.from_square) == chess.QUEEN
            and board.piece_type_at(capture.to_square) == chess.ROOK
            and board.attacks_mask(capture.to_square) & chess.BB_SQUARES[capture.from_square]
            and not any(play(board, capture).generate_legal_captures(to_mask=chess.BB_SQUARES[capture.to_square])))


@rule(moves=moves_by(chess.ROOK, target=chess.KNIGHT))
def rook_exposes_queen_capture(context, moves):
    board = context.board
    for move in moves:
        end = move.to_square
        if not board.attackers_mask(board.turn, end) & board.queens:
            continue
        for take in context.captures_on_landing(move):
            if board.piece_type_at(take.from_square) != chess.ROOK:
                continue
            after = play(context.child(move), take)
            for back in after.generate_legal_captures(from_mask=after.queens, to_mask=chess.BB_SQUARES[end]):
                if queen_takes_attacker(after, back) and not exchange_on(context.child(move), end)[0]:
                    yield Explanation(move, "rook_takes_knight_with_safe_queen_recapture_against_rook",
                                      ("After the rook takes a knight, a rook recapture attacks the queen."
                                       " The queen can take that rook without a further recapture.",),
                                      lines=((move, take, back),))


@rule(moves=moves_by(chess.QUEEN, target=chess.ROOK))
def queen_chooses_rook(context, moves):
    board = context.board
    if len(moves) < 2:
        return
    for move in moves:
        if queen_takes_attacker(board, move):
            yield Explanation(move, "queen_takes_attacking_rook_safely_in_preference_to_other_rook",
                              ("Of two available rooks, this one attacks the queen and can be taken"
                               " without a recapture.",), lines=((move,),))


def queen_replies(child, captures, queens, targets):
    """Require a profitable local exchange after every capture of the knight."""
    lines = []
    for take in captures:
        after = play(child, take)
        for back in after.generate_legal_captures(from_mask=queens, to_mask=targets):
            loss, rest = exchange_on(play(after, back), back.to_square)
            if material_gain(after, back) - loss > material_gain(child, take):
                lines.append((take, back, *rest))
                break
        else:
            return ()
    return tuple(lines)


@rule(when=invaded_rank)
def knight_unmasks_queen(context):
    board = context.board
    us = board.turn
    rank = context.query(invaded_rank)
    queens = board.pieces_mask(chess.QUEEN, us) & rank
    enemy = rank & board.occupied_co[not us]
    if not queens:
        return
    for move in context.query(moves_by(chess.KNIGHT, from_mask=rank, capture=False)):
        start, end = move.from_square, move.to_square
        child = context.child(move)
        attacks = chess.BB_KNIGHT_ATTACKS[end]
        for target in chess.scan_forward(enemy & (board.rooks | board.queens)):
            opened = child.attackers_mask(us, target) & queens & ~board.attackers_mask(us, target)
            if not opened or not chess.between(chess.lsb(opened), target) & chess.BB_SQUARES[start]:
                continue
            if (chess.BB_SQUARES[target] & board.rooks and attacks & enemy & board.queens
                    and board.attackers_mask(us, target) & board.rooks):
                lines = queen_replies(child, context.captures_on_landing(move), opened,
                                      chess.BB_SQUARES[target] | (attacks & enemy & board.queens))
                if lines:
                    yield Explanation(move, "knight_attacks_queen_and_uncovers_queen_attack_on_rook",
                                      ("The knight attacks the queen and uncovers an attack on the rook."
                                       " Each capture of the knight permits a profitable queen capture.",),
                                      bindings=(("rook", target), ("queen", chess.lsb(opened))),
                                      lines=tuple((move, *line) for line in lines))
            if (chess.BB_SQUARES[target] & board.queens and chess.BB_SQUARES[end] & chess.BB_BACKRANKS
                    and attacks & board.pieces_mask(chess.BISHOP, us) and not context.captures_on_landing(move)):
                take = chess.Move(target, chess.lsb(opened))
                if not child.is_legal(take):
                    continue
                after = play(child, take)
                for back in after.generate_legal_captures(from_mask=after.kings, to_mask=opened):
                    yield Explanation(move, "knight_retreat_guards_bishop_offering_queen_exchange",
                                      ("The knight retreats to cover the bishop and opens a queen trade."
                                       " The king can recapture.",), lines=((move, take, back),))


def queen_or_rook_on_seventh(context):
    board = context.board
    us = board.turn
    seventh = chess.BB_RANK_7 if us else chess.BB_RANK_2
    return board.occupied_co[us] & (board.queens | board.rooks) & seventh


@rule(when=queen_or_rook_on_seventh)
def reinforce_invasion_file(context):
    board = context.board
    us = board.turn
    queens = context.query(queen_or_rook_on_seventh) & board.queens
    home = chess.BB_RANK_1 if us else chess.BB_RANK_8
    seventh = chess.BB_RANK_7 if us else chess.BB_RANK_2
    if not queens:
        return
    for move in context.query(moves_by(chess.ROOK, from_mask=home, capture=False)):
        start, end = move.from_square, move.to_square
        file = chess.BB_FILES[chess.square_file(end)]
        if file & board.pawns or context.captures_on_landing(move):
            continue
        child = context.child(move)
        targets = child.attacks_mask(end) & file
        # Either bring the second rook across or lift the first rook
        # along its file so that the second rook can follow it.
        if chess.BB_SQUARES[end] & home:
            front = targets & board.pieces_mask(chess.ROOK, us)
            pressure = targets & queens
            if front:
                pressure = (child.attacks_mask(chess.lsb(front)) & file & seventh
                            & board.pieces_mask(chess.KNIGHT, not us))
            if pressure and not board.attackers_mask(not us, chess.lsb(queens)) & board.rooks:
                yield Explanation(move, "rook_supports_heavy_piece_on_open_invasion_file",
                                  ("The rook takes an open file behind the queen on the seventh"
                                   " or behind a rook pressing a knight there.",),
                                  bindings=(("target", chess.lsb(pressure)),), lines=((move,),))
        elif chess.BB_SQUARES[start] & file and child.attackers_mask(us, start) & board.rooks & ~chess.BB_SQUARES[end]:
            front = chess.BB_SQUARES[end]
        else:
            continue
        if not front:
            continue
        attacks = child.attacks_mask(chess.lsb(front))
        knights = attacks & file & seventh & board.pieces_mask(chess.KNIGHT, not us)
        protected = attacks & board.pieces_mask(chess.PAWN, us) & (chess.BB_FILE_D | chess.BB_FILE_E)
        if not knights or not protected:
            continue
        knight = chess.lsb(knights)
        defenders = board.attackers_mask(not us, knight)
        if (defenders & board.rooks and defenders & board.queens
                and board.attackers_mask(us, knight) & queens and not exchange_on(board, knight)[0]):
            yield Explanation(move, "prepare_or_double_rooks_against_doubly_defended_knight",
                              ("A rook and queen defend the knight. The rooks can double against it"
                               " while the front rook covers a central pawn.",),
                              bindings=(("knight", knight), ("pawn", chess.lsb(protected))), lines=((move,),))


@rule(when=queen_or_rook_on_seventh)
def queen_pressures_minor_pair(context):
    board = context.board
    us = board.turn
    third = chess.BB_RANK_6 if us else chess.BB_RANK_3
    enemy = board.occupied_co[not us]
    bishops = enemy & board.bishops & third
    rooks = board.pieces_mask(chess.ROOK, us)
    if not bishops or not rooks:
        return
    for move in context.query(moves_by(chess.QUEEN, to_mask=third, capture=False)):
        end = move.to_square
        child = context.child(move)
        attacks = child.attacks_mask(end)
        if (not attacks & bishops or not attacks & enemy & board.knights
                or not attacks & enemy & board.pawns & chess.BB_FILE_D or context.captures_on_landing(move)):
            continue
        # A rook on the open file controls the square beside the queen,
        # or is already there.
        links = attacks & third & chess.BB_KING_ATTACKS[end]
        if not any((child.attackers_mask(us, sq) | chess.BB_SQUARES[sq]) & rooks for sq in chess.scan_forward(links)):
            continue
        yield Explanation(move, "queen_attacks_both_minors_and_d_pawn_beside_rook_file",
                          ("The queen attacks both minor pieces and the d-pawn next to the rook's file.",),
                          bindings=(("bishop", chess.lsb(attacks & bishops)),
                                    ("knight", chess.lsb(attacks & enemy & board.knights))), lines=((move,),))
        if (chess.BB_SQUARES[move.from_square] & context.query(queen_or_rook_on_seventh)
                and child.attackers_mask(us, move.from_square) & rooks):
            yield Explanation(move, "queen_attacks_minor_pair_clearing_seventh_for_rook",
                              ("The queen attacks both minors while clearing its square"
                               " on the seventh for the rook.",), lines=((move,),))
        for queen in chess.scan_forward(enemy & board.queens & third):
            screen = chess.between(end, queen) & child.occupied
            if chess.popcount(screen) != 1 or not screen & bishops:
                continue
            for rook in chess.scan_forward(rooks & context.query(queen_or_rook_on_seventh)):
                targets = child.attacks_mask(rook) & enemy & board.pawns
                if targets & chess.BB_FILE_A and targets & chess.BB_FILE_H:
                    yield Explanation(move, "queen_pins_bishop_while_rook_attacks_both_edge_pawns",
                                      ("The bishop screens its queen from the invading queen."
                                       " The rook attacks both edge pawns.",),
                                      bindings=(("pinned", chess.lsb(screen)), ("rook", rook)), lines=((move,),))


@rule(when=queen_or_rook_on_seventh)
def exchange_invading_rook(context):
    board = context.board
    us = board.turn
    rooks = context.query(queen_or_rook_on_seventh) & board.rooks
    enemy_home = chess.BB_RANK_8 if us else chess.BB_RANK_1
    if not rooks or chess.popcount(board.rooks) != 2:
        return
    for move in context.query(moves_by(chess.ROOK, target=chess.ROOK, to_mask=enemy_home)):
        if not chess.BB_SQUARES[move.from_square] & rooks:
            continue
        for take in context.captures_on_landing(move):
            if board.piece_type_at(take.from_square) == chess.BISHOP:
                yield Explanation(move, "last_rook_trade_draws_bishop_to_back_rank",
                                  ("The invading rook exchanges for the last opposing rook."
                                   " A bishop recapture takes the bishop back to its home rank.",),
                                  lines=((move, take),))
