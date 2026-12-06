"""Choose moves from tactical proofs or the fitted rule readout."""

import argparse
from dataclasses import asdict
import json
from functools import wraps
from pathlib import Path

import chess

from rules import analyze
from rules import defense, material, mates, rook_bishop
from rules.core import Context, Explanation
from rules.geometry import Branch, Proof, line_san, mating_checks, play, replies_with_mates


def _proofs(rule):
    @wraps(rule)
    def from_board(board):
        return (match for match in rule(Context(board)) if match.strength is not None)
    return from_board


immediate_mates = _proofs(mates.immediate_mates)
sacrifices_for_mate = _proofs(mates.sacrifices_for_mate)
quiet_mate_threats = _proofs(mates.quiet_mate_threats)
only_safe_evasion = _proofs(defense.only_safe_evasion)
royal_knight_forks = _proofs(material.royal_knight_forks)
captures_against_pinned_defenders = _proofs(material.captures_against_pinned_defenders)
rook_bishop_explanations = _proofs(rook_bishop.matches)


def rook_bishop_mates(board):
    return rook_bishop.proofs(Context(board))


def explain_move(board):
    return analyze(board).proof


def _readout_prediction(analysis, readout):
    from predictor import Features

    return readout.predict((move.uci() for move in analysis.moves), Features.from_analysis(analysis))


def choose_move(board, *, readout=None):
    """Return the unique top move under the readout, or a tactical proof by default."""
    if readout is not None:
        best = _readout_prediction(analyze(board), readout).best_move
        return chess.Move.from_uci(best) if best is not None else None
    proof = explain_move(board)
    return proof.move if proof else None


def main():
    from position import case_board

    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--fen")
    source.add_argument("--moves", nargs="+", help="UCI moves from the standard starting position")
    parser.add_argument("--model", help="Print all legal move priors, WDL and contributing rules as JSON")
    parser.add_argument("--best-move", action="store_true", help="Print only the top UCI move from the fitted readout")
    args = parser.parse_args()
    board = chess.Board(args.fen) if args.fen else case_board()
    if args.moves:
        board = chess.Board()
        for uci in args.moves:
            board.push_uci(uci)
    if args.best_move:
        from predictor import load_readout

        model = args.model or Path(__file__).with_name("results") / "queue-readout.json"
        move = choose_move(board, readout=load_readout(model))
        if move is None:
            return 1
        print(move.uci())
        return 0
    if args.model:
        from predictor import load_readout

        analysis = analyze(board)
        readout = load_readout(args.model)
        prediction = _readout_prediction(analysis, readout)
        print(json.dumps({
            **asdict(prediction), "best_move": prediction.best_move, "proof_status": analysis.status,
            "matches": [
                {"rule": m.rule, "move": m.move.uci() if m.move else None, "facts": m.facts, "activation": m.activation,
                 "bindings": [(role, chess.square_name(square)) for role, square in m.bindings],
                 "lines": [line_san(board, line) for line in m.lines],
                 "policy_coefficient": readout.policy.get(m.rule, 0.),
                 "wdl_coefficients": readout.value.get(m.rule, [0., 0., 0.]),
                 "moves_left_coefficient": readout.length.get(m.rule, 0.)}
                for m in analysis.matches
            ],
        }, indent=2))
        return 0
    proof = explain_move(board)
    if proof is None:
        print("No unique move proved by the tactical rules.")
        return 1
    print(f"{proof.move.uci()} ({board.san(proof.move)})")
    for fact in proof.facts:
        print(fact)
    for line in proof.lines:
        if line != (proof.move,):
            print(line_san(board, line))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
