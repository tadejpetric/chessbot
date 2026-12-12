"""Intervene on the future checking square in Carlsen–Johansen, game 16."""

import json

import chess

from dataloader import replay
from experiment import edge_patch, edit_pieces
from network import Network, encode


# All positions in the probe are White to play. Trace indices start at zero.
EARLY = (1, 4, chess.F5, chess.D7)
LATE = (9, 0, chess.D7, chess.C5)
OPEN_DIAGONAL = {"e6": None, "e5": "p"}


def probe(model, ply, control):
    board = replay(f"master-00016:{ply}")
    board, planes = edit_pieces(board, encode(board, repeat_fen=True), control)
    donor, edited = edit_pieces(board, planes, OPEN_DIAGONAL)
    moves = ("e4c5", "e4g5") if ply == 58 else ("e8d7", "e8f8")
    target, rival = map(chess.Move.from_uci, moves)
    if not all(position.is_legal(move) for position in (board, donor) for move in (target, rival)):
        raise ValueError(f"Illegal comparison in control {control}")

    def margin(output):
        scores = output.legal_logits(board)
        return round(float(scores[target] - scores[rival]), 4)

    original = model.forward(planes, capture=True)
    opened = model.forward(edited, capture=True)
    result = {"ply": ply, "control": control, "moves": moves}
    for name, run, other in (("original", original, opened), ("edited", opened, original)):
        out, states, traces = run
        values = {"margin": margin(out)}
        for label, (index, head, src, dst) in (("early", EARLY), ("late", LATE)):
            if ply == 60 and label == "late":
                continue
            trace = traces[index]
            patch = {"attention": round(float(trace.probabilities[head, dst, src]), 4)}
            for part in ("both", "probability", "value"):
                changed = edge_patch(model, states[index], index, head, src, dst, trace, other[2][index], part)
                patch[part] = margin(changed)
            values[label] = patch
        if ply == 58:
            # Follow just the change in the late message caused by replacing the early one.
            i, head, src, dst = EARLY
            _, altered_states, altered_traces = edge_patch(
                model, states[i], i, head, src, dst, traces[i], other[2][i], capture=True,
            )
            j, head, src, dst = LATE
            values["late_from_early_only"] = margin(edge_patch(
                model, states[j], j, head, src, dst, traces[j], altered_traces[j - i],
            ))
            values["restore_late_after_early"] = margin(edge_patch(
                model, altered_states[j - i], j, head, src, dst, altered_traces[j - i], traces[j],
            ))
        result[name] = values
    return result


def main():
    model = Network()
    for ply in (58, 60):
        controls = [{}, {"f5": None, "g6": "b"}]
        if ply == 58:
            controls.extend(({"a4": None, "a3": "q"}, {"e8": None, "h5": "Q"}))
        for control in controls:
            print(json.dumps(probe(model, ply, control)))


if __name__ == "__main__":
    main()
