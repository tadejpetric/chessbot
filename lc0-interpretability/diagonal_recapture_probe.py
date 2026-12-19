"""Follow a bishop's contribution to both sides of a possible queen trade."""

import chess

from dataloader import replay
from experiment import edge_patch, edit_pieces
from network import Network, encode, oriented
from predictor import Features, load_readout
from rules import analyze


def probe(net, model, ply, candidates):
    board = replay(f"master-00024:{ply}")
    planes = encode(board, repeat_fen=True)
    first, second = map(board.parse_san, candidates)
    src, dst = (oriented(square, board.turn) for square in (chess.F3, chess.B7))
    block, head = 1, 4  # Zero-based indices, as in fork_escape_probe.
    clean, states, traces = net.forward(planes, capture=True)

    def margin(output):
        logits = output.legal_logits(board)
        return float(logits[first] - logits[second])

    print(ply, *candidates, f"original margin {margin(clean):+.3f}")
    for label, edits in (
        ("original", {}),
        ("Be2", {"f3": None, "e2": "B"}),
        ("Nf3", {"f3": "N"}),
        ("block e4", {"e4": "P"}),
        ("block d5", {"d5": "p"}),
        ("Bg2", {"f3": None, "g2": "B"}),
        ("Be4", {"f3": None, "e4": "B"}),
    ):
        donor, edited = edit_pieces(board, planes, edits)
        if not all(donor.is_legal(move) for move in (first, second)):
            raise ValueError(f"Illegal comparison at ply {ply} with {label}")
        output, _, other = net.forward(edited, capture=True)
        patch = edge_patch(net, states[block], block, head, src, dst, traces[block], other[block])
        logits = output.legal_logits(donor)
        analysis = analyze(donor)
        prediction = model.predict((m.uci() for m in analysis.moves), Features.from_analysis(analysis))
        top = donor.san(donor.parse_uci(prediction.best_move)) if prediction.best_move else "-"
        print(f"{label:10} T1 {donor.san(max(logits, key=logits.get)):6} Python {top:6} "
              f"margin {margin(output):+.3f} patched {margin(patch):+.3f}")


if __name__ == "__main__":
    network = Network()
    readout = load_readout("results/queue-readout.json")
    probe(network, readout, 42, ("Qxb7", "Bd2"))
    probe(network, readout, 43, ("Qxc3", "Qxb7"))
