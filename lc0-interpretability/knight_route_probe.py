"""Measure how a prospective fork square contributes to Ne1 versus Nh4."""

import json

import chess

from dataloader import replay
from experiment import edge_patch, edit_pieces
from network import Network, encode


def probe(net, ply):
    board = replay(f"master-00022:{ply}")
    planes = encode(board, repeat_fen=True)
    first, rival = board.parse_san("Ne1"), board.parse_san("Nh4")

    def margin(output):
        logits = output.legal_logits(board)
        return round(float(logits[first] - logits[rival]), 4)

    original, states, traces = net.forward(planes, capture=True)
    result = {"ply": ply, "margin": margin(original)}
    for label, edits in (
        ("bishop_off_fork", {"c5": None, "a7": "b"}),
        ("pawn_off_fork", {"b4": None, "b5": "p"}),
        ("blocked", {"d3": "P"}),
        ("control", {"h3": None, "h2": "P"}),
    ):
        donor, edited = edit_pieces(board, planes, edits)
        if not donor.is_legal(first) or not donor.is_legal(rival):
            raise ValueError(f"Illegal comparison at {ply} with {label}")
        output, alternate, other = net.forward(edited, capture=True)
        values = {"edited": margin(output)}
        # The candidate squares are e1 and h4. The eventual fork is on d3.
        for square in (chess.D3, chess.E1, chess.H4):
            residual = states[9].copy()
            residual[square] = alternate[9][square]
            values[chess.square_name(square)] = margin(net.forward_from(residual, 9))
        patch = edge_patch(net, states[9], 9, 0, chess.D3, chess.E1, traces[9], other[9])
        values["d3_to_e1"] = margin(patch)
        result[label] = values
    return result


if __name__ == "__main__":
    network = Network()
    for ply in (50, 52, 54, 56):
        print(json.dumps(probe(network, ply)))
