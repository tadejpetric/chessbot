"""Measure agreement one legal move off a collected game's main line.

For each labeled root, play T1's highest-ranked alternative to the move
actually played. Evaluate the *reply* with both models, retaining history.
Do not add the resulting positions to the corpus or the fit.
"""

import argparse
from contextlib import closing
import json
from pathlib import Path

import chess

from corpus import HERE, label_position, open_store, policy_input
from network import Network, WEIGHTS
from predictor import Features, load_readout
from rules import analyze


def alternatives(db, games):
    """Yield distinct reply positions absent from the label database."""
    seen = set()
    for name in games:
        row = db.execute("SELECT id,start,moves FROM games WHERE name=?", (name,)).fetchone()
        if row is None:
            raise ValueError(f"No collected game {name}")
        game, start, sequence = row
        labels = db.execute("""SELECT ply,target FROM samples JOIN labels USING(input)
                               WHERE game=? ORDER BY ply""", (game,))
        board = chess.Board(start)
        moves = sequence.split()
        replayed = 0
        for ply, target in labels:
            while replayed < ply:
                board.push_uci(moves[replayed])
                replayed += 1
            policy = json.loads(target)["policy"]
            candidates = (uci for uci in policy if uci != moves[ply])
            alternative = max(candidates, key=policy.get, default=None)
            if alternative is None:
                continue
            branch = board.copy()
            branch.push_uci(alternative)
            key, planes, legal = policy_input(branch)
            if key in seen or len(legal) < 2 or branch.is_game_over():
                continue
            if db.execute("SELECT 1 FROM labels WHERE input=?", (key,)).fetchone():
                continue
            seen.add(key)
            yield name, ply, branch, planes, legal


def evaluate(db, games, net, model, *, details=False):
    total = exact = close = 0
    for name, ply, board, planes, legal in alternatives(db, games):
        target = label_position(net, board, planes, legal)
        prediction = model.predict(legal, Features.from_analysis(analyze(board)))
        move = prediction.best_move
        total += 1
        exact += move is not None and move == target.best_move
        close += move is not None and max(target.policy.values()) - target.policy[move] <= .03
        if details:
            print(f"{name}:{ply} {board.peek()}  T1 {target.best_move}  Python {move or 'tie'}")
    return {"positions": total, "exact": exact, "within_three_points": close}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("games", nargs="+", metavar="DATASET_ID")
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=HERE / "results/queue-readout.json")
    parser.add_argument("--weights", type=Path, default=WEIGHTS)
    parser.add_argument("--details", action="store_true")
    args = parser.parse_args()
    if not args.db.is_file():
        parser.error("Supply the database used to collect the games")
    try:
        model = load_readout(args.model)
        with closing(open_store(args.db, args.weights)) as db:
            report = evaluate(db, args.games, Network(args.weights), model, details=args.details)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(report))


if __name__ == "__main__":
    main()
