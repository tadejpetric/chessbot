"""Measure the skipped square's influence on T1's choice of a double pawn push."""

import argparse
import hashlib
import json

import chess
import numpy as np

from dataloader import load_games, replay
from experiment import edge_patch, edit_pieces
from network import Network, encode, oriented

# Block numbers in reports start at one. Both indices in the traces start at zero.
BLOCK, HEAD = 9, 1
TARGET, RIVAL = chess.Move.from_uci("h7h5"), chess.Move.from_uci("a7a5")


def margin(output, board):
    scores = output.legal_logits(board)
    return round(float(scores[TARGET] - scores[RIVAL]), 4)


def compare(model, locator, edit, control=False):
    """Move a blocker on the c1-h6 diagonal, holding history fixed."""
    board = replay(locator)
    planes = encode(board, repeat_fen=True)
    if control:
        board, planes = edit_pieces(board, planes, {"g5": None, "f5": "P"})
    edited, changed = edit_pieces(board, planes, edit)
    for position in (board, edited):
        if not (position.is_legal(TARGET) and position.is_legal(RIVAL)):
            raise ValueError(f"Illegal comparison on {position.fen()}")
    original = model.forward(planes, capture=True)
    alternate = model.forward(changed, capture=True)
    src, dst = oriented(chess.H6, board.turn), oriented(chess.H5, board.turn)
    result = {"locator": locator, "edit": edit, "control": control}
    for name, run, donor in (("original", original, alternate), ("edited", alternate, original)):
        output, states, traces = run
        trace = traces[BLOCK]
        values = {"margin": margin(output, board), "attention": round(float(trace.probabilities[HEAD, dst, src]), 4)}
        for part in ("both", "probability", "value"):
            patched = edge_patch(model, states[BLOCK], BLOCK, HEAD, src, dst, trace, donor[2][BLOCK], component=part)
            values[part] = margin(patched, board)
        result[name] = values
    return result


def sweep(model, count):
    """Average attention from destination to skipped square over legal double pushes."""
    games = {f"master-{n:05d}": None for n in range(1, count + 1)}
    load_games({"master-games.pgn": games})
    seen = set()
    totals = np.zeros((2, len(model.w.encoder), model.w.headcount))
    samples = [0, 0]
    for start, moves in games.values():
        board = chess.Board(start)
        for played in moves:
            steps = [m for m in board.generate_legal_moves(from_mask=board.pawns)
                     if abs(m.to_square - m.from_square) == 16]
            if steps:
                planes = encode(board, repeat_fen=True)
                key = hashlib.sha256(planes.tobytes()).digest()
                if key not in seen:
                    seen.add(key)
                    _, _, traces = model.forward(planes, capture=True)
                    for step in steps:
                        child = board.copy(stack=False)
                        child.push(step)
                        group = int(child.has_legal_en_passant())
                        src = oriented(child.ep_square, board.turn)
                        dst = oriented(step.to_square, board.turn)
                        totals[group] += np.stack([t.probabilities[:, dst, src] for t in traces])
                        samples[group] += 1
            board.push_uci(played)
    means = [round(float(totals[i, BLOCK, HEAD] / n), 4) if n else None for i, n in enumerate(samples)]
    result = {"inputs": len(seen), "without_ep": samples[0], "with_ep": samples[1],
              "mean_without_ep": means[0], "mean_with_ep": means[1]}
    if all(samples):
        diff = totals[1] / samples[1] - totals[0] / samples[0]
        block, head = np.unravel_index(diff.argmax(), diff.shape)
        result["largest_increase"] = {"block": int(block + 1), "head": int(head), "amount": round(float(diff.max()), 4)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--games", type=int, default=0, help="also sweep the first N master games")
    args = parser.parse_args()
    model = Network()
    for locator, edit in (("master-00015:45", {"d2": None, "f3": "N"}),
                          ("master-00015:49", {"e3": None, "e2": "R"})):
        for control in (False, True):
            print(json.dumps(compare(model, locator, edit, control)), flush=True)
    if args.games:
        print(json.dumps(sweep(model, args.games)))


if __name__ == "__main__":
    main()
