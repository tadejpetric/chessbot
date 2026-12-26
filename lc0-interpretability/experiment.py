"""Reproduce the Morphy case, board edits, and causal activation interventions."""

import argparse
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess

import chess
import numpy as np

from network import Network, ROOT, WEIGHTS, encode, softmax
from position import FEN, GAME_ID, PLY, case_board
from reasoning import choose_move, mating_checks

ROOK_CAPTURE = chess.Move.from_uci("e7f7")
RIVAL = chess.Move.from_uci("e7c7")
ENGINE = ROOT / "lc0-cpu-local/release/lc0"
EDITS = {
    "bishop_b6_to_e6": {"b6": None, "e6": "b"},
    "bishop_b6_to_d8": {"b6": None, "d8": "b"},
    "pawn_on_d6": {"d6": "p"},
    "pawn_on_e6": {"e6": "p"},
    "pawn_h7_to_h6": {"h7": None, "h6": "p"},
    "pawn_a7_to_a6": {"a7": None, "a6": "p"},
}


def edit_board(board, edits):
    """Apply simultaneous piece edits and validate the resulting board."""
    edited = board.copy(stack=False)
    for name, symbol in edits.items():
        square = chess.parse_square(name)
        if symbol is None:
            edited.remove_piece_at(square)
        else:
            edited.set_piece_at(square, chess.Piece.from_symbol(symbol))
    # Moving the last double-pushed pawn can leave an impossible en
    # passant target. Clear only a stale target on the edited board.
    # History planes still come from the original position.
    if edited.ep_square is not None and edited.status() & chess.STATUS_INVALID_EP_SQUARE:
        edited.ep_square = None
    if not edited.is_valid():
        raise ValueError(f"Invalid edited board: {edited.fen()}")
    return edited


def edit_pieces(board, planes, edits):
    edited = edit_board(board, edits)
    # Hold the history and auxiliary planes fixed to isolate current pieces.
    edited_planes = planes.copy()
    edited_planes[:, :12] = encode(edited)[:, :12]
    return edited, edited_planes


def metrics(outputs):
    policy = outputs.policy
    margin = policy[chess.E7, chess.F7] - policy[chess.E7, chess.C7]
    win, draw, loss = outputs.value_logits
    return np.array([margin, win - np.logaddexp(draw, loss)], dtype=np.float64)


def summarize_position(board, outputs):
    logits = outputs.legal_logits(board)
    priors = softmax(np.array(list(logits.values()), dtype=np.float64))
    rows = [
        {"uci": m.uci(), "san": board.san(m), "logit": logits[m], "prior": float(p)}
        for m, p in zip(logits, priors, strict=True)
    ]
    win, draw, loss = map(float, outputs.wdl)
    return {
        "wdl": [win, draw, loss],
        "q": win - loss,
        "moves_left": outputs.moves_left,
        "value_logits": outputs.value_logits.tolist(),
        "policy": sorted(rows, key=lambda row: -row["prior"]),
    }


def summarize(board, outputs):
    margin, win_log_odds = metrics(outputs)
    return {
        **summarize_position(board, outputs),
        "margin_f7_vs_c7": margin,
        "win_log_odds": win_log_odds,
    }


def continuations(board, move):
    """For every legal defense, list all immediate mates for the attacker."""
    if move not in board.legal_moves:
        return None
    child = board.copy(stack=False)
    child.push(move)
    replies = {}
    for reply in child.legal_moves:
        san = child.san(reply)
        child.push(reply)
        replies[san] = [child.san(mate) for mate in mating_checks(child)]
        child.pop()
    return replies


def mate_in_two_moves(board):
    return [
        move.uci() for move in board.legal_moves
        if (replies := continuations(board, move)) and all(replies.values())
    ]


def evaluate_children(model, board, perspective="white"):
    """Evaluate every child once, reporting WDL and Q for the input side to move."""
    rows = []
    for move in board.legal_moves:
        child = board.copy()
        child.push(move)
        outcome = child.outcome()
        if outcome is None:
            wdl = model.forward(encode(child, repeat_fen=True)).wdl[::-1].tolist()
        elif outcome.winner is None:
            wdl = [0.0, 1.0, 0.0]
        else:
            wdl = [1.0, 0.0, 0.0] if outcome.winner == board.turn else [0.0, 0.0, 1.0]
        rows.append({"uci": move.uci(), "san": board.san(move), f"{perspective}_wdl": wdl,
                     f"{perspective}_q": wdl[0] - wdl[2]})
    return sorted(rows, key=lambda row: -row[f"{perspective}_q"])


def residual_patches(model, target, donor, baseline, label):
    for boundary, (clean, alternate) in enumerate(zip(target, donor, strict=True)):
        for square in chess.SQUARES:
            hybrid = clean.copy()
            hybrid[square] = alternate[square]
            delta = metrics(model.forward_from(hybrid, boundary)) - baseline
            yield {
                "condition": label, "boundary": boundary, "square": chess.square_name(square),
                "delta_margin": delta[0], "delta_win_log_odds": delta[1],
            }


def edge_patch(model, state, i, head, src, dst, clean, donor, component="both", capture=False):
    """Swap one sender's post-softmax contribution to one receiving head."""
    p = clean.probabilities[head, dst, src]
    v = clean.values[head, src]
    p_alt = donor.probabilities[head, dst, src] if component != "value" else p
    v_alt = donor.values[head, src] if component != "probability" else v
    delta = p_alt * v_alt - p * v

    def patch(_trace, mixed):
        mixed[head, dst] += delta

    return model.forward_from(state, i, message_patch=(i, patch), capture=capture)


def edge_patches(model, states, traces, alternate, baseline):
    for i, (clean, donor) in enumerate(zip(traces, alternate, strict=True)):
        for head in range(clean.values.shape[0]):
            for dst in (chess.E7, chess.F7, chess.C7):
                for src in (chess.E6, chess.F8, chess.D7, chess.B6):
                    outputs = edge_patch(model, states[i], i, head, src, dst, clean, donor)
                    delta = metrics(outputs) - baseline
                    yield {
                        "block": i + 1, "head": head, "from": chess.square_name(src),
                        "to": chess.square_name(dst), "clean_attention": float(clean.probabilities[head, dst, src]),
                        "donor_attention": float(donor.probabilities[head, dst, src]),
                        "delta_margin": delta[0], "delta_win_log_odds": delta[1],
                    }


def targeted_patches(model, outputs, states, traces, donors):
    bishop_out, bishop_states, bishop_traces = donors["bishop_b6_to_e6"]
    pawn_out, pawn_states, _ = donors["pawn_on_d6"]
    i, head, src, dst = 1, 4, chess.E6, chess.F7
    clean, donor = traces[i], bishop_traces[i]
    both, hybrid_states, _ = edge_patch(model, states[i], i, head, src, dst, clean, donor, capture=True)
    path_only = states[-1].copy()
    path_only[dst] = hybrid_states[-1][dst]
    path_repaired = hybrid_states[-1].copy()
    path_repaired[dst] = states[-1][dst]

    def swap(target, donor, boundary, square):
        hybrid = target[boundary].copy()
        hybrid[square] = donor[boundary][square]
        return model.forward_from(hybrid, boundary)

    interventions = {
        "clean": outputs,
        "bishop_donor": bishop_out,
        "pawn_donor": pawn_out,
        "clean_plus_bishop_donor_edge": both,
        "clean_plus_donor_edge_weight_only": edge_patch(model, states[i], i, head, src, dst, clean, donor, "probability"),
        "clean_plus_donor_edge_content_only": edge_patch(model, states[i], i, head, src, dst, clean, donor, "value"),
        "bishop_donor_plus_clean_edge": edge_patch(model, bishop_states[i], i, head, src, dst, donor, clean),
        "clean_plus_edge_induced_final_f7": model.readout(path_only),
        "edge_patched_plus_clean_final_f7": model.readout(path_repaired),
        "bishop_donor_plus_clean_final_f7": swap(bishop_states, states, 10, chess.F7),
        "clean_plus_pawn_donor_d6_after_block_3": swap(states, pawn_states, 3, chess.D6),
        "clean_plus_pawn_donor_f8_after_block_6": swap(states, pawn_states, 6, chess.F8),
        "pawn_donor_plus_clean_f8_after_block_6": swap(pawn_states, states, 6, chess.F8),
    }
    return {
        name: {
            "margin": metrics(out)[0], "win_log_odds": metrics(out)[1],
            "wdl": out.wdl.tolist(),
            "rxf7_logit": float(out.policy[chess.E7, chess.F7]),
            "rxc7_logit": float(out.policy[chess.E7, chess.C7]),
        }
        for name, out in interventions.items()
    }


def verify_native(model, board, root, children, branches):
    command = ["--backend=blas", "--backend-opts=threads=1", "--policy-softmax-temp=1",
               "--history-fill=fen_only", f"--weights={WEIGHTS}"]

    def run(mode, flags, stdin=""):
        return subprocess.run([str(ENGINE), mode, *command, *flags], input=stdin,
                              capture_output=True, check=True, timeout=90, text=True).stdout

    bare = chess.Board(FEN)
    fen = summarize(bare, model.forward(encode(bare, repeat_fen=True)))
    reference = list(csv.DictReader(io.StringIO(run("backendbench", ["--evaluate", f"--fen={FEN}"]))))
    native_priors = {row["move"]: float(row["prior"]) for row in reference}
    python_priors = {row["uci"]: row["prior"] for row in fen["policy"]}
    if native_priors.keys() != python_priors.keys():
        raise AssertionError("Native and Python legal moves differ")
    max_error = max(abs(p - python_priors[m]) for m, p in native_priors.items())
    q_error = abs(float(reference[0]["q"]) - fen["q"])
    d_error = abs(float(reference[0]["d"]) - fen["wdl"][1])
    m_error = abs(float(reference[0]["m"]) - fen["moves_left"])
    if max_error > 4e-4 or max(q_error, d_error) > 1e-5 or m_error > 3e-4:
        raise AssertionError("FEN-only Python forward pass disagrees with native LC0")

    def uci(mode, position, best_uci, expected_wdl, expected_nodes):
        moves = " ".join(move.uci() for move in position.move_stack)
        out = run(mode, ["--show-wdl"], f"position startpos moves {moves}\ngo depth 1\nquit\n")
        if f"bestmove {best_uci}" not in out.splitlines():
            raise AssertionError(f"Unexpected {mode} best move. Output was {out}")
        info = next(line.split() for line in out.splitlines() if line.startswith("info depth "))
        wdl = info.index("wdl")
        observed = [int(value) for value in info[wdl + 1:wdl + 4]]
        if observed != [round(p * 1000) for p in expected_wdl]:
            raise AssertionError(f"Unexpected native WDL: {out}")
        if int(info[info.index("nodes") + 1]) != expected_nodes:
            raise AssertionError(f"Unexpected evaluation count: {out}")
        return out.strip().splitlines()

    branch_verification = {}
    for reply, result in branches.items():
        position = board.copy()
        position.push(ROOK_CAPTURE)
        position.push_san(reply)
        branch_verification[reply] = uci("policyhead", position, result["policy"][0]["uci"], result["wdl"], 1)

    return {
        "fen_only_max_abs_prior_error": max_error,
        "fen_only_abs_q_error": q_error,
        "fen_only_abs_draw_error": d_error,
        "fen_only_abs_moves_left_error": m_error,
        "fen_only_native_priors": native_priors,
        "root_policyhead": uci("policyhead", board, root["policy"][0]["uci"], root["wdl"], 1),
        "root_valuehead": uci("valuehead", board, children[0]["uci"], children[0]["white_wdl"], len(children)),
        "after_rxf7_and_reply": branch_verification,
    }


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("results"))
    parser.add_argument("--skip-native", action="store_true", help="Run without the local LC0 binary")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    board = case_board()
    planes = encode(board, repeat_fen=True)
    model = Network()
    outputs, states, traces = model.forward(planes, capture=True)
    root = summarize(board, outputs)
    children = evaluate_children(model, board)
    proofs = mate_in_two_moves(board)
    symbolic = choose_move(board)
    if list(mating_checks(board)) or proofs != [ROOK_CAPTURE.uci()] or symbolic != ROOK_CAPTURE:
        raise AssertionError("Expected the symbolic rule and exhaustive mate check to agree on Rxf7+")
    if choose_move(board.mirror()) != chess.Move.from_uci("e2f2"):
        raise AssertionError("Symbolic rule should also work after color/rank reflection")

    branches = {}
    for reply in ("Kg8", "Ke8"):
        position = board.copy()
        position.push(ROOK_CAPTURE)
        position.push_san(reply)
        branches[reply] = summarize(position, model.forward(encode(position, repeat_fen=True)))

    alternate, donors = {}, {}
    residual_rows = []
    for label, edits in EDITS.items():
        edited, edited_planes = edit_pieces(board, planes, edits)
        result, edited_states, edited_traces = model.forward(edited_planes, capture=True)
        proof = choose_move(edited)
        alternate[label] = {
            "edits": edits, "fen": edited.fen(), "network": summarize(edited, result),
            "rxf7_mates": continuations(edited, ROOK_CAPTURE),
            "symbolic_move": proof.uci() if proof else None,
        }
        donors[label] = result, edited_states, edited_traces
        if label in ("bishop_b6_to_e6", "pawn_on_d6", "pawn_h7_to_h6"):
            print(f"Patching all squares for {label}", flush=True)
            residual_rows.extend(residual_patches(model, states, edited_states, metrics(outputs), label))

    print("Patching individual attention messages", flush=True)
    edge_rows = list(edge_patches(model, states, traces, donors["bishop_b6_to_e6"][2], metrics(outputs)))
    write_csv(args.out / "square_patches.csv", residual_rows)
    write_csv(args.out / "attention_patches.csv", edge_rows)
    with WEIGHTS.open("rb") as file:
        checkpoint_hash = hashlib.file_digest(file, "sha256").hexdigest()
    report = {
        "game_id": GAME_ID, "ply": PLY, "fen": FEN,
        "played_prefix_uci": [move.uci() for move in board.move_stack],
        "checkpoint": WEIGHTS.name,
        "checkpoint_sha256": checkpoint_hash,
        "root": root, "children": children, "mate_in_two": proofs, "symbolic_move": symbolic.uci(),
        "tactics": {row["san"]: continuations(board, chess.Move.from_uci(row["uci"])) for row in root["policy"][:5]},
        "evaluations_after_rxf7_and_reply": branches,
        "counterfactuals": alternate,
        "targeted_patches": targeted_patches(model, outputs, states, traces, donors),
        "native_verification": None if args.skip_native else verify_native(model, board, root, children, branches),
    }
    (args.out / "case.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"{root['policy'][0]['san']} by policy, {children[0]['san']} by child value, {symbolic.uci()} by chess proof")
    print(f"Results written to {args.out}")


if __name__ == "__main__":
    main()
