"""Fit internal Elo from color-balanced round-robin games."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from itertools import combinations
import json
import logging
import random

from match import LOW, OPENINGS, POOL, TABLE, opponent, play


def tournament(pairs, games):
    logging.getLogger("chess.engine").setLevel(logging.ERROR)
    results = []
    with ExitStack() as stack:
        players = {}
        for a, b in pairs:
            for name in (a, b):
                if name not in players:
                    players[name] = opponent(name, stack, random.Random("pool-" + name))
            wins = draws = losses = 0
            for i in range(games):
                color = i % 2 == 0
                opening = OPENINGS[(i // 2) % len(OPENINGS)]
                outcome, _ = play(opening, color, players[a], players[b])
                if outcome.winner is None:
                    draws += 1
                elif outcome.winner == color:
                    wins += 1
                else:
                    losses += 1
            results.append((a, b, wins, draws, losses))
            print(f"{a} vs {b}  {wins}/{draws}/{losses}", flush=True)
    return results


def fit(pool, results):
    # Solve the logistic score equations in 400/log(10) Elo units.
    # Half a virtual draw per pairing keeps undefeated players finite.
    ratings = dict.fromkeys(pool, 0.)
    for _ in range(500):
        errors = dict.fromkeys(pool, 0.)
        curvature = dict.fromkeys(pool, 0.)
        for a, b, w, d, l in results:
            n = w + d + l + 0.5
            p = 1 / (1 + 10 ** ((ratings[b] - ratings[a]) / 400))
            error = w + d / 2 + 0.25 - n * p
            errors[a] += error
            errors[b] -= error
            for name in (a, b):
                curvature[name] += n * p * (1 - p)
        if max(map(abs, errors.values())) < 1e-8:
            break
        for name in pool:
            ratings[name] += 85 * errors[name] / curvature[name]
    return {name: round(1100 + r - ratings["1100"], 1) for name, r in ratings.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iters", type=int, default=4, help="even games per pair")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--skip-maia3", action="store_true")
    args = parser.parse_args()
    if args.iters < 2 or args.iters % 2 or args.jobs < 1:
        parser.error("Use positive jobs and a positive even game count")
    pool = [m for m in POOL if not args.skip_maia3 or m not in LOW]
    pairs = list(combinations(pool, 2))
    # Fixed partitions keep the random streams independent of worker count.
    with ProcessPoolExecutor(args.jobs) as executor:
        tasks = [executor.submit(tournament, pairs[i::4], args.iters) for i in range(4)]
        results = [row for task in tasks for row in task.result()]
    ratings = fit(pool, results)
    data = dict(games_per_pair=args.iters, ratings=ratings, matches=results)
    TABLE.write_text(json.dumps(data, indent=2) + "\n")
    for name in sorted(pool, key=ratings.get):
        print(f"{name:12} {ratings[name]:6.1f}")


if __name__ == "__main__":
    main()
