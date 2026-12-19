"""Hold the fork available while changing who can take or defend the knight."""

import chess

from dataloader import replay
from experiment import edge_patch, edit_pieces
from network import Network, encode, oriented
from predictor import Features, load_readout
from rules import analyze


def probe(net, model):
    board = replay("master-00023:23")
    planes = encode(board, repeat_fen=True)
    first, second = board.parse_san("Nxf2"), board.parse_san("exd4")
    src, dst = (oriented(square, board.turn) for square in (chess.D1, chess.G4))

    def margin(output):
        logits = output.legal_logits(board)
        return float(logits[first] - logits[second])

    _, states, traces = net.forward(planes, capture=True)
    for name, edits in (
        ("original", {}),
        ("Qh1", {"d1": None, "h1": "Q"}),
        ("block e2", {"e2": "P"}),
        ("d6", {"d7": None, "d6": "p"}),
        ("d6 and Bb7", {"d7": None, "d6": "p", "c8": None, "b7": "b"}),
    ):
        donor, edited = edit_pieces(board, planes, edits)
        result, _, other = net.forward(edited, capture=True)
        assert donor.is_legal(first) and donor.is_legal(second)
        patch = edge_patch(net, states[1], 1, 4, src, dst, traces[1], other[1])
        analysis = analyze(donor)
        prediction = model.predict((m.uci() for m in analysis.moves), Features.from_analysis(analysis))
        logits = result.legal_logits(donor)
        print(f"{name:12} T1 {donor.san(max(logits, key=logits.get)):6} Python {prediction.best_move} "
              f"margin {margin(result):+.3f} patched {margin(patch):+.3f}")


if __name__ == "__main__":
    probe(Network(), load_readout("results/queue-readout.json"))
