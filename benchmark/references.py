"""Score calibrated Elo opponents on recorded moves, resuming by game batch."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from contextlib import ExitStack
import json
import logging
from multiprocessing.util import Finalize
from pathlib import Path
import random
import sqlite3
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "benchmark-elo"))
import match
from benchmark.run import dataset_id, game_batches

DATA = match.ROOT / "datasets/lc0-positions"


def initialize(group):
    global names, engines
    logging.getLogger("chess.engine").setLevel(logging.ERROR)
    names = group
    stack = ExitStack()
    Finalize(None, stack.close, exitpriority=10)
    engines = {}
    if "1100" in names:
        engines["1100"] = match.opponent("1100", stack, random.Random(43))
    if names[0] in match.LOW:
        engines["low"] = match.opponent(names[0], stack, random.Random(43))


def evaluate(item):
    index, batch = item
    rng = {name: random.Random(43 + index) for name in names}
    scores = dict.fromkeys(names, 0)
    count = 0
    for board, moves in batch:
        game = object()
        for played in moves:
            count += 1
            if "1100" in engines:
                best = engines["1100"](board, game)
                scores["1100"] += best == played
                legal = list(board.legal_moves)
                for name in match.MIX:
                    r = rng[name]
                    move = best if r.random() < int(name[5:])/100 else r.choice(legal)
                    scores[name] += move == played
            elif "low" in engines:
                scores[names[0]] += engines["low"](board, game) == played
            else:
                for name in names:
                    scores[name] += match.simple(name, board, rng[name]) == played
            board.push(played)
    return index, count, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--limit-games", type=int)
    args = parser.parse_args()
    if args.jobs < 1 or (args.limit_games is not None and args.limit_games < 1):
        parser.error("counts must be positive")
    stem = "scores" if args.limit_games is None else f"sample-{args.limit_games}"
    output = HERE / f"{stem}.references.txt"
    version = "pool-v1-" + dataset_id(DATA)
    db = sqlite3.connect(HERE / f"{stem}.references.sqlite")
    db.execute("CREATE TABLE IF NOT EXISTS progress (id TEXT, batch INTEGER, moves INTEGER,"
               " scores TEXT, PRIMARY KEY(id,batch))")
    db.execute("CREATE TABLE IF NOT EXISTS versions (version TEXT PRIMARY KEY, prefix TEXT)")
    db.execute("INSERT OR IGNORE INTO versions VALUES (?, ?)", (version, version))
    db.commit()
    prefix, = db.execute("SELECT prefix FROM versions WHERE version=?", (version,)).fetchone()
    totals = {}
    groups = [match.SIMPLE[:4], match.SIMPLE[4:], ["1100", *match.MIX],
              *[[name] for name in match.LOW]]
    for group in groups:
        count, scores = score_group(db, prefix + group[0], group, args)
        totals.update(scores)
        temporary = output.with_suffix(".tmp")
        temporary.write_text(json.dumps(dict(maximum=count, scores=totals), indent=2)+"\n")
        temporary.replace(output)
        print(totals, flush=True)


def score_group(db, run, group, args):
    done = set()
    count = 0
    scores = dict.fromkeys(group, 0)
    for i, n, data in db.execute(
            "SELECT batch,moves,scores FROM progress WHERE id=? ORDER BY batch", (run,)):
        if i == 0:
            return n, json.loads(data)
        done.add(i)
        count += n
        for name, value in json.loads(data).items():
            scores[name] += value

    batches = ((i, batch) for i, batch in enumerate(game_batches(DATA, 16, args.limit_games), 1)
               if i not in done)
    with ProcessPoolExecutor(args.jobs, mp_context=multiprocessing.get_context("spawn"),
                             initializer=initialize, initargs=(group,)) as pool:
        for i, n, partial in pool.map(evaluate, batches, buffersize=args.jobs*2):
            with db:
                db.execute("INSERT INTO progress VALUES (?,?,?,?)", (run, i, n, json.dumps(partial)))
            count += n
            for name in group:
                scores[name] += partial[name]
            if i % 20 == 0:
                print(group[0], count, flush=True)
    with db:
        db.execute("INSERT INTO progress VALUES (?,?,?,?)", (run, 0, count, json.dumps(scores)))
    return count, scores


if __name__ == "__main__":
    main()
