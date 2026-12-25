"""When it matters which piece vacates a file or recaptures on it."""

import chess

from ..core import Explanation
from ..geometry import exchange_on, material_gain, play
from ..queries import CENTER, moves_by
from ..registry import rule


@rule(moves=moves_by(chess.QUEEN, target=chess.ROOK))
def sidestep_rook(context, moves):
    board = context.board
    us = board.turn
    for direct in moves:
        start, end = direct.from_square, direct.to_square
        file = chess.BB_FILES[chess.square_file(start)]
        if (not file & chess.BB_SQUARES[end] or file & board.pawns
                or not board.attacks_mask(end) & chess.BB_SQUARES[start]):
            continue
        rooks = board.attackers_mask(us, start) & board.rooks & file
        if not rooks:
            continue
        # The rook is protected even when the queen takes with check.
        loss, refutation = exchange_on(context.child(direct), end)
        if loss <= material_gain(board, direct):
            continue
        for move in context.query(moves_by(chess.QUEEN, capture=False)):
            if move.from_square != start or file & chess.BB_SQUARES[move.to_square]:
                continue
            child = context.child(move)
            if not child.attackers_mask(us, end) & rooks or context.captures_on_landing(move):
                continue
            # Keep the knight in view while covering its route onto the
            # contested file. Sliding further along the same diagonal
            # can lose that second contact.
            attacks = child.attacks_mask(move.to_square)
            knights = attacks & board.attacks_mask(start) & board.pieces_mask(chess.KNIGHT, not us)
            for knight in chess.scan_forward(knights):
                entries = attacks & file & chess.BB_KNIGHT_ATTACKS[knight] & ~child.occupied
                if entries:
                    yield Explanation(move, "queen_clears_rook_file_keeping_knight_and_entry_in_view",
                                      ("Taking the rook would lose material. Stepping off the file opens"
                                       " a rook attack on it while the queen attacks the knight and covers"
                                       " its entry on the same file.",),
                                      lines=((move,), (direct, *refutation)),
                                      bindings=(("knight", knight), ("entry", chess.lsb(entries))))


def rook_entry(board, rook):
    """Pawn-supported post on the way to a minor piece, next to an enemy center pawn."""
    us = board.color_at(rook)
    file = chess.BB_FILES[chess.square_file(rook)]
    reach = board.attacks_mask(rook) & file
    if file & board.pawns or not reach & board.occupied_co[not us] & (board.bishops | board.knights):
        return
    for post in chess.scan_forward(reach & ~board.occupied):
        if not board.attackers_mask(us, post) & board.pawns:
            continue
        targets = chess.BB_RANK_ATTACKS[post][0] & CENTER & board.pieces_mask(chess.PAWN, not us)
        for pawn in chess.scan_forward(targets):
            if not board.occupied & chess.between(post, pawn):
                yield (("entry", post), ("pawn", pawn))


@rule(moves=moves_by(chess.ROOK, capture=False, to_mask=chess.BB_BACKRANKS))
def rook_aims_at_center(context, moves):
    for move in moves:
        if context.captures_on_landing(move):
            continue
        for binding in rook_entry(context.child(move), move.to_square):
            yield Explanation(move, "rook_takes_open_file_with_supported_entry_beside_center_pawn",
                              ("The rook faces a minor piece down the open file."
                               " A pawn supports an entry attacking the center from the side.",),
                              lines=((move,),), bindings=binding)


@rule(moves=moves_by(chess.ROOK, target=chess.ROOK))
def replace_exchanged_rook(context, moves):
    board = context.board
    for move in moves:
        start, end = move.from_square, move.to_square
        file = chess.BB_FILES[chess.square_file(end)]
        if (file & board.pawns or not chess.BB_SQUARES[start] & file
                or exchange_on(context.child(move), end)[0] > material_gain(board, move)):
            continue
        for back in context.captures_on_landing(move):
            if board.piece_type_at(back.from_square) not in (chess.BISHOP, chess.KNIGHT):
                continue
            after = play(context.child(move), back)
            for replace in after.generate_legal_moves(from_mask=after.rooks, to_mask=file & chess.BB_BACKRANKS):
                child = play(after, replace)
                if exchange_on(child, replace.to_square)[0]:
                    continue
                for binding in rook_entry(child, replace.to_square):
                    yield Explanation(move, "trade_rooks_to_reoccupy_file_with_supported_entry",
                                      ("After a minor piece recaptures, a second rook can take over"
                                       " the file with a supported route to attack the center.",),
                                      lines=((move, back, replace),), bindings=binding)


@rule(moves=moves_by(chess.ROOK, target=chess.ROOK))
def choose_recapturing_piece(context, moves):
    board = context.board
    us = board.turn
    for rook in moves:
        end = rook.to_square
        if context.captures_on_landing(rook):
            continue
        for move in board.generate_legal_captures(from_mask=board.bishops, to_mask=chess.BB_SQUARES[end]):
            if context.captures_on_landing(move):
                continue
            child = context.child(move)
            guard = rook.from_square
            opened = child.attacks_mask(guard) & ~board.attacks_mask(guard) & board.pieces_mask(chess.PAWN, us)
            other = context.child(rook)
            for take in other.generate_legal_captures(from_mask=other.queens, to_mask=opened):
                if exchange_on(play(other, take), take.to_square)[0] or not child.is_legal(take):
                    continue
                back = chess.Move(guard, take.to_square)
                taken = play(child, take)
                if taken.is_legal(back):
                    yield Explanation(move, "bishop_capture_uncovers_rook_guard_against_queen_raid",
                                      ("Moving the bishop opens the rook's line to a pawn."
                                       " Taking with the rook instead lets the enemy queen win that pawn.",),
                                      lines=((move, take, back), (rook, take)))
            file = chess.BB_FILES[chess.square_file(end)]
            if (not file & board.pawns and chess.BB_SQUARES[end] & chess.BB_BACKRANKS
                    and not chess.BB_SQUARES[move.from_square] & chess.BB_BACKRANKS
                    and not other.is_attacked_by(not us, move.from_square)):
                yield Explanation(rook, "rook_recaptures_on_open_file_keeping_bishop_advanced",
                                  ("Recapturing with the rook occupies an open file and leaves"
                                   " the bishop away from the back rank.",),
                                  lines=((rook,), (move,)))


@rule(moves=moves_by(chess.BISHOP, capture=False, from_mask=chess.BB_BACKRANKS))
def allow_queen_raid(context, moves):
    board = context.board
    us = board.turn
    rooks = board.pieces_mask(chess.ROOK, not us)
    if not rooks or not board.pieces_mask(chess.KNIGHT, us):
        return
    for move in moves:
        end = move.to_square
        child = context.child(move)
        if context.captures_on_landing(move):
            continue
        blocked = chess.BB_FILES[chess.square_file(end)]
        pawns = board.pieces_mask(chess.PAWN, us) & blocked
        for pawn in chess.scan_forward(pawns):
            if (not board.attackers_mask(us, pawn) & blocked & board.rooks
                    or child.is_attacked_by(us, pawn)):
                continue
            for take in child.generate_legal_captures(from_mask=child.queens, to_mask=chess.BB_SQUARES[pawn]):
                guarded = board.attacks_mask(take.from_square) & board.pieces_mask(chess.PAWN, not us)
                taken = play(child, take)
                for raid in taken.generate_legal_captures(from_mask=taken.knights, to_mask=guarded):
                    if (chess.BB_KNIGHT_ATTACKS[raid.to_square] & rooks
                            and not exchange_on(play(taken, raid), raid.to_square)[0]):
                        yield Explanation(move, "bishop_blocks_rook_with_knight_counterraid_against_rook",
                                          ("The bishop blocks its own rook's defense of a pawn."
                                           " If the queen takes, it abandons another pawn the knight can"
                                           " capture with tempo against a rook.",),
                                          lines=((move, take, raid),))
