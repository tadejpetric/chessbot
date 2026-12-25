"""Compare T1 moves under board edits and two-way state or attention swaps.

Example:
    python policy_probe.py master-00025:14 b5 cxd4 h6g8 b6d8 --patch 2 h6
    python policy_probe.py master-00027:14 Na3 e5 d2c1 --edge 10 7 d5 e4

Encoder blocks are numbered from 1, heads from 0. An edge swaps just
one sender's weighted contribution at one receiving square.

Each edit is independent. Use h6 to remove a piece, h6g8 to move it, or
h6b to put a black bishop on h6. Combine simultaneous edits with commas.
All sources refer to the unedited board. T1 retains the original history
planes. The optional Python readout uses stackless boards for every row so
that losing history in an edit does not by itself change the comparison.
"""

import argparse

import chess

from dataloader import replay
from experiment import edge_patch, edit_pieces
from network import Network, encode, oriented
from predictor import Features, load_readout
from rules import analyze


def changes(board, spec):
    edits = {}
    for part in spec.split(","):
        src = chess.parse_square(part[:2])
        if len(part) == 2:
            edits[part] = None
        elif len(part) == 3:
            edits[part[:2]] = chess.Piece.from_symbol(part[2]).symbol()
        elif len(part) == 4:
            chess.parse_square(part[2:])
            piece = board.piece_at(src)
            if piece is None:
                raise ValueError(f"No piece to move from {part[:2]}")
            edits.setdefault(part[:2], None)
            edits[part[2:]] = piece.symbol()
        else:
            raise ValueError(f"Unknown edit {part!r}")
    return edits


def probe(net, board, moves, edits, patch=None, model=None, *, edge=None):
    planes = encode(board, repeat_fen=True)
    baseline, states, traces = net.forward(planes, capture=True)
    first, second = moves
    if patch:
        boundary, square = patch
        if not 0 <= boundary < len(states):
            raise ValueError(f"Choose a boundary from 0 to {len(states) - 1}")
        token = oriented(square, board.turn)

    if edge:
        block, head, src, dst = edge
        if not 1 <= block <= len(traces):
            raise ValueError(f"Choose a block from 1 to {len(traces)}")
        layer = block - 1
        heads = traces[layer].probabilities.shape[0]
        if not 0 <= head < heads:
            raise ValueError(f"Choose a head from 0 to {heads - 1}")
        src, dst = oriented(src, board.turn), oriented(dst, board.turn)

    def swap(target, donor):
        source_states, source_traces = target
        donor_states, donor_traces = donor
        if edge:
            output = edge_patch(net, source_states[layer], layer, head, src, dst,
                                source_traces[layer], donor_traces[layer])
        else:
            mixed = source_states[boundary].copy()
            mixed[token] = donor_states[boundary][token]
            output = net.forward_from(mixed, boundary)
        logits = output.legal_logits(board)
        return logits[first] - logits[second]

    for edit in [None, *edits]:
        if edit is None:
            current, output = board.copy(stack=False), baseline
            alternate, other_traces = states, traces
        else:
            current, altered = edit_pieces(board, planes, changes(board, edit))
            if not all(current.is_legal(move) for move in moves):
                raise ValueError(f"Edit {edit} makes a compared move illegal")
            output, alternate, other_traces = net.forward(altered, capture=True)
        logits = output.legal_logits(current)
        top = current.san(max(logits, key=logits.get))
        row = f"{edit or 'original':16} T1 {top:7} {logits[first] - logits[second]:+.3f}"
        if edge:
            row += f"  attention {other_traces[layer].probabilities[head, dst, src]:.3f}"
        if patch or edge:
            a, b = (states, traces), (alternate, other_traces)
            row += f"  into original {swap(a, b):+.3f}  into edit {swap(b, a):+.3f}"
        if model:
            analysis = analyze(current)
            features = Features.from_analysis(analysis)
            scores = {m: model.policy_score(features.moves.get(m.uci(), {})) for m in analysis.moves}
            peak = max(scores.values())
            best = [m for m, score in scores.items() if score == peak]
            choice = current.san(best[0]) if len(best) == 1 else "tie"
            row += f"  Python {choice:7} {scores[first] - scores[second]:+.3f}"
        print(row)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("locator")
    parser.add_argument("moves", nargs=2, metavar="SAN")
    parser.add_argument("edits", nargs="+")
    swaps = parser.add_mutually_exclusive_group()
    swaps.add_argument("--patch", nargs=2, metavar=("AFTER_BLOCK", "SQUARE"))
    swaps.add_argument("--edge", nargs=4, metavar=("BLOCK", "HEAD", "FROM", "TO"))
    parser.add_argument("--model")
    args = parser.parse_args()
    try:
        board = replay(args.locator)
        moves = tuple(board.parse_san(m) for m in args.moves)
        patch = (int(args.patch[0]), chess.parse_square(args.patch[1])) if args.patch else None
        edge = None
        if args.edge:
            block, head, src, dst = args.edge
            edge = int(block), int(head), chess.parse_square(src), chess.parse_square(dst)
        model = load_readout(args.model) if args.model else None
        probe(Network(), board, moves, args.edits, patch, model, edge=edge)
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
