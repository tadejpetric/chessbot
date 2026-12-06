"""Run six no-search LC0 case studies and save full intervention measurements."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import chess
import numpy as np

from experiment import ENGINE, continuations, edge_patch, edit_pieces, evaluate_children, summarize_position, write_csv
from network import Network, WEIGHTS, encode, oriented
from reasoning import explain_move, line_san, mating_checks
from suite_cases import CASES, load_boards


def measure(outputs, board, target, rival):
    win, draw, loss = outputs.value_logits
    return {
        "margin": outputs.move_logit(board, target) - outputs.move_logit(board, rival),
        "win_log_odds": float(win - np.logaddexp(draw, loss)),
    }


def result(board, outputs, measure_outputs, target, rival):
    return {
        **summarize_position(board, outputs),
        **measure_outputs(outputs),
        "target_legal": target in board.legal_moves,
        "rival_legal": rival in board.legal_moves,
    }


def proof_record(board):
    proof = explain_move(board)
    if proof is not None:
        return {
            "uci": proof.move.uci(), "rule": proof.rule, "facts": proof.facts,
            "lines": [line_san(board, line) for line in proof.lines],
        }
    return None


def square_patches(model, target_states, donor_states, measure_outputs, baseline, turn, label):
    for boundary, (clean, alternate) in enumerate(zip(target_states, donor_states, strict=True)):
        for square in chess.SQUARES:
            token = oriented(square, turn)
            if np.array_equal(clean[token], alternate[token]):
                patched = baseline
            else:
                hybrid = clean.copy()
                hybrid[token] = alternate[token]
                patched = measure_outputs(model.forward_from(hybrid, boundary))
            yield {
                "case": label, "boundary": boundary, "square": chess.square_name(square),
                "delta_margin": patched["margin"] - baseline["margin"],
                "delta_win_log_odds": patched["win_log_odds"] - baseline["win_log_odds"],
            }


def attention_patches(model, states, traces, alternate, case, measure_outputs, baseline, turn):
    for i, (clean, donor) in enumerate(zip(traces, alternate, strict=True)):
        for head in range(clean.values.shape[0]):
            for dest in case.probe_receivers:
                dst = oriented(chess.parse_square(dest), turn)
                for source in case.probe_senders:
                    src = oriented(chess.parse_square(source), turn)
                    outputs = edge_patch(model, states[i], i, head, src, dst, clean, donor)
                    actual = measure_outputs(outputs)
                    yield {
                        "case": case.slug, "block": i + 1, "head": head, "from": source, "to": dest,
                        "clean_attention": float(clean.probabilities[head, dst, src]),
                        "donor_attention": float(donor.probabilities[head, dst, src]),
                        "delta_margin": actual["margin"] - baseline["margin"],
                        "delta_win_log_odds": actual["win_log_odds"] - baseline["win_log_odds"],
                    }


def patch_summary(model, rows, states, donors, measure_outputs, turn):
    summaries = {}
    for key in ("delta_margin", "delta_win_log_odds"):
        row = max(rows, key=lambda row: abs(row[key]))
        i = row["boundary"]
        square = oriented(chess.parse_square(row["square"]), turn)
        edited = donors[i].copy()
        edited[square] = states[i][square]
        out = model.forward_from(edited, i)
        summaries[key] = {"largest_by_abs_effect": row, "reciprocal_measures": measure_outputs(out),
                          "reciprocal_wdl": out.wdl.tolist()}
    return summaries


def attention_summary(model, rows, states, traces, donors, donor_traces, measure_outputs, turn, move):
    summaries = {}
    for key in ("delta_margin", "delta_win_log_odds"):
        row = max(rows, key=lambda row: abs(row[key]))
        i, head = row["block"] - 1, row["head"]
        src = oriented(chess.parse_square(row["from"]), turn)
        dst = oriented(chess.parse_square(row["to"]), turn)
        clean, donor = traces[i], donor_traces[i]
        out, hybrid_states, _ = edge_patch(model, states[i], i, head, src, dst, clean, donor, capture=True)
        reciprocal = edge_patch(model, donors[i], i, head, src, dst, donor, clean)
        target_token = oriented(move.to_square, turn)
        repaired = hybrid_states[-1].copy()
        repaired[target_token] = states[-1][target_token]
        summaries[key] = {
            "largest_by_abs_effect": row, "patched_wdl": out.wdl.tolist(),
            "reciprocal_measures": measure_outputs(reciprocal), "reciprocal_wdl": reciprocal.wdl.tolist(),
            "probability_only": measure_outputs(edge_patch(model, states[i], i, head, src, dst, clean, donor, "probability")),
            "content_only": measure_outputs(edge_patch(model, states[i], i, head, src, dst, clean, donor, "value")),
            "with_clean_final_target": measure_outputs(model.readout(repaired)),
        }
    return summaries


def chained_messages(model, chain, states, traces, donor_traces, measure_outputs, turn):
    """Test whether an early message affects the output through a specified later edge."""
    early, late = chain
    i, j = early.block - 1, late.block - 1

    def replace(edge, state, original, donor, *, capture=False):
        source = oriented(chess.parse_square(edge.source), turn)
        destination = oriented(chess.parse_square(edge.destination), turn)
        return edge_patch(model, state, edge.block - 1, edge.head, source, destination,
                          original, donor, capture=capture)

    early_output, early_states, early_traces = replace(
        early, states[i], traces[i], donor_traces[i], capture=True,
    )
    early_altered_late_trace = early_traces[j - i]
    chained = replace(late, states[j], traces[j], early_altered_late_trace)
    repaired = replace(late, early_states[j - i], early_altered_late_trace, traces[j])
    return {
        "early_message_swap": {**measure_outputs(early_output), "wdl": early_output.wdl.tolist()},
        "send_only_early_induced_late_message": {**measure_outputs(chained), "wdl": chained.wdl.tolist()},
        "restore_late_message_after_early_swap": {**measure_outputs(repaired), "wdl": repaired.wdl.tolist()},
    }


def native_check(board, mode, best_uci, expected_wdl, expected_nodes):
    root = board.root()
    position = "startpos" if root.fen() == chess.STARTING_FEN else f"fen {root.fen()}"
    if board.move_stack:
        position += " moves " + " ".join(move.uci() for move in board.move_stack)
    command = [str(ENGINE), mode, "--backend=blas", "--backend-opts=threads=1", "--policy-softmax-temp=1",
               "--history-fill=fen_only", "--show-wdl", f"--weights={WEIGHTS}"]
    out = subprocess.run(
        command, input=f"position {position}\ngo depth 1\nquit\n",
        capture_output=True, check=True, timeout=90, text=True,
    ).stdout.splitlines()
    info = next(line.split() for line in out if line.startswith("info depth "))
    if f"bestmove {best_uci}" not in out or int(info[info.index("nodes") + 1]) != expected_nodes:
        raise AssertionError(f"Native {mode} mismatch for {board.fen()}: {out}")
    if expected_wdl is not None:
        wdl = info.index("wdl")
        observed = [int(value) for value in info[wdl + 1:wdl + 4]]
        if observed != [round(p * 1000) for p in expected_wdl]:
            raise AssertionError(f"Native {mode} WDL mismatch for {board.fen()}: {out}")
    return out


def prove_refutations(board, move):
    if move not in board.legal_moves:
        return None
    child = board.copy(stack=False)
    child.push(move)
    return {
        "replies_and_mates": continuations(board, move),
        "opponent_immediate_mates": [child.san(reply) for reply in mating_checks(child)],
        "legal_captures_of_destination_piece": [
            child.san(reply)
            for reply in child.generate_legal_captures(to_mask=chess.BB_SQUARES[move.to_square])
        ],
    }


def run_case(model, case, board, header, path, skip_native):
    target, rival = board.parse_san(case.target), board.parse_san(case.rival)
    planes = encode(board, repeat_fen=True)
    outputs, states, traces = model.forward(planes, capture=True)

    def measures(out):
        return measure(out, board, target, rival)

    baseline = result(board, outputs, measures, target, rival)
    children = evaluate_children(model, board, perspective="root")
    proof = proof_record(board)
    policy_move = baseline["policy"][0]["uci"]
    if case.expect_target_policy and policy_move != target.uci():
        raise AssertionError(f"Unexpected clean policy winner for {case.slug}")
    if case.rule is not None and (not proof or proof["rule"] != case.rule or proof["uci"] != target.uci()):
        raise AssertionError(f"Unexpected symbolic proof for {case.slug}")
    native = {}
    if not skip_native:
        native = {
            "policyhead": native_check(board, "policyhead", policy_move, baseline["wdl"], 1),
            "valuehead": native_check(board, "valuehead", children[0]["uci"],
                                      None if children[0]["root_q"] == 1 else children[0]["root_wdl"],
                                      len(children)),
        }

    followup_lines = list(case.followups)
    if case.all_target_replies:
        child = board.copy()
        child.push(target)
        followup_lines.extend((case.target, child.san(reply)) for reply in child.legal_moves)
    followups = {}
    for line in dict.fromkeys(followup_lines):
        child = board.copy()
        for san in line:
            child.push_san(san)
        outcome = child.outcome()
        if outcome is not None:
            followups[" ".join(line)] = {"terminal": outcome.result()}
        else:
            report = summarize_position(child, model.forward(encode(child, repeat_fen=True)))
            report["native"] = None if skip_native else native_check(
                child, "policyhead", report["policy"][0]["uci"], report["wdl"], 1
            )
            followups[" ".join(line)] = report

    edits = {}
    for i, edit in enumerate(case.edits):
        src, dst = map(chess.parse_square, (edit.source, edit.destination))
        piece = board.piece_at(src)
        if piece is None or board.piece_at(dst) is not None:
            raise ValueError(f"{case.slug}: expected an actual relocation")
        mapping = {edit.source: None, edit.destination: piece.symbol()}
        edited, edited_planes = edit_pieces(board, planes, mapping)
        alternate, alt_states, alt_traces = model.forward(edited_planes, capture=True)
        edits[edit.label] = {
            "pieces": mapping, "fen": edited.fen(), "symbolic": proof_record(edited),
            "target_chess": prove_refutations(edited, target), "rival_chess": prove_refutations(edited, rival),
            "target_san": edited.san(target) if target in edited.legal_moves else None,
            "rival_san": edited.san(rival) if rival in edited.legal_moves else None,
            "network": result(edited, alternate, measures, target, rival),
        }
        if i == 0:
            print(f"{case.slug}: scanning square and attention interventions", flush=True)
            squares = list(square_patches(model, states, alt_states, measures, baseline, board.turn, case.slug))
            edges = list(attention_patches(model, states, traces, alt_traces, case, measures, baseline, board.turn))
            write_csv(path / "squares.csv", squares)
            write_csv(path / "attention.csv", edges)
            edits[edit.label]["square_patches"] = patch_summary(
                model, squares, states, alt_states, measures, board.turn
            )
            edits[edit.label]["attention_patches"] = attention_summary(
                model, edges, states, traces, alt_states, alt_traces, measures, board.turn, target
            )
            if case.attention_chain is not None:
                edits[edit.label]["attention_chain"] = chained_messages(
                    model, case.attention_chain, states, traces, alt_traces, measures, board.turn
                )

    return {
        "game": header, "ply": case.ply, "fen": board.fen(),
        "prefix_uci": [move.uci() for move in board.move_stack],
        "target": case.target, "rival": case.rival,
        "baseline": baseline, "children": children, "symbolic": proof, "native": native,
        "alternatives": {row["san"]: prove_refutations(board, chess.Move.from_uci(row["uci"]))
                         for row in baseline["policy"][:4]},
        "followups": followups, "edits": edits,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("results") / "suite")
    parser.add_argument("--skip-native", action="store_true")
    parser.add_argument("--case", action="append", choices=[case.slug for case in CASES])
    args = parser.parse_args()
    cases = tuple(case for case in CASES if args.case is None or case.slug in args.case)
    boards, headers = load_boards(cases)
    model = Network()
    with WEIGHTS.open("rb") as file:
        checkpoint = {"file": WEIGHTS.name, "sha256": hashlib.file_digest(file, "sha256").hexdigest()}
    for case in cases:
        path = args.out / case.slug
        path.mkdir(parents=True, exist_ok=True)
        data = run_case(model, case, boards[case.slug], headers[case.slug], path, args.skip_native)
        (path / "case.json").write_text(json.dumps({"checkpoint": checkpoint, **data}, indent=2) + "\n")
        print(f"{case.slug}: {data['baseline']['policy'][0]['san']} by policy, {data['children'][0]['san']} by child value", flush=True)


if __name__ == "__main__":
    main()
