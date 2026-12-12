"""Test whether moving a blocker changes what reaches c2 from f2."""

import json

import chess

from dataloader import replay
from experiment import edge_patch, edit_pieces
from network import Network, encode, oriented
from predictor import probabilities


def probe(model, ply, queen_off_rank=False):
    board = replay(f"master-00021:{ply}")
    planes = encode(board, repeat_fen=True)
    if queen_off_rank:
        board, planes = edit_pieces(board, planes, {"f2": None, "g3": "Q"})
    donor, edited = edit_pieces(board, planes, {"d2": None, "f3": "N"})
    moves = ("c6c2", "f8c8") if ply == 39 else ("b2c2", "b2a1")
    capture, rival = map(chess.Move.from_uci, moves)
    if not all(b.is_legal(m) for b in (board, donor) for m in (capture, rival)):
        raise ValueError(f"Illegal comparison at ply {ply}")

    def margin(output):
        logits = output.legal_logits(board)
        return round(float(logits[capture] - logits[rival]), 4)

    # Block 2, head 3. Use the network's Black-to-move orientation.
    index, head = 1, 3
    target = oriented(chess.C2, board.turn)
    result = {"ply": ply, "moves": moves, "queen_off_rank": queen_off_rank}
    blocked = model.forward(planes, capture=True)
    opened = model.forward(edited, capture=True)
    for name, position, run, other in (("blocked", board, blocked, opened), ("open", donor, opened, blocked)):
        output, states, traces = run
        logits = output.legal_logits(position)
        priors = dict(zip(logits, probabilities(list(logits.values())), strict=True))
        values = {"capture_prior": round(priors[capture], 4), "margin": margin(output)}
        trace = traces[index]
        alternate = other[2][index]
        for square in (chess.F2, chess.D2):
            source = oriented(square, board.turn)
            changed = edge_patch(model, states[index], index, head, source, target, trace, alternate)
            values[chess.square_name(square)] = {
                "attention": round(float(trace.probabilities[head, target, source]), 4),
                "patched_margin": margin(changed),
            }

        def replace_head(_, mixed):
            mixed[head, target] = alternate.probabilities[head, target] @ alternate.values[head]

        values["head_at_c2"] = margin(model.forward_from(states[index], index, message_patch=(index, replace_head)))
        residual = states[index + 1].copy()
        residual[target] = other[1][index + 1][target]
        values["residual_at_c2"] = margin(model.forward_from(residual, index + 1))
        result[name] = values
    return result


if __name__ == "__main__":
    network = Network()
    for ply in (39, 41):
        for off_rank in (False, True):
            print(json.dumps(probe(network, ply, off_rank)))
