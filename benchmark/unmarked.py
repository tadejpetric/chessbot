"""Export commit scores excluding batches that contain a game with a dated move."""

import argparse
import csv
import json
from pathlib import Path
import sqlite3
import sys

import run


# Match the 16-game batches written by run.run_batches.
BATCH_SIZE = 16


def dated_games(queue):
    with queue.open(newline="", encoding="utf-8-sig") as source:
        return {
            (row["filename"], row["locator"].rsplit(":", 1)[0])
            for row in csv.DictReader(source)
            if row["last_checked_date"].strip()
        }


def excluded_batches(dataset, dated):
    import chess.pgn

    excluded = set()
    seen = set()
    game_count = 0
    for filename in run.PGNS:
        with (dataset / filename).open(encoding="utf-8-sig") as source:
            while (headers := chess.pgn.read_headers(source)) is not None:
                game = (filename, headers["DatasetId"])
                if game in dated:
                    excluded.add(game_count // BATCH_SIZE + 1)
                    seen.add(game)
                game_count += 1
    if missing := dated - seen:
        raise ValueError(f"Dated games missing from PGNs: {', '.join(game for _, game in sorted(missing))}")
    return excluded, (game_count + BATCH_SIZE - 1) // BATCH_SIZE


def export(checkpoint, dataset, git_dir, output):
    _, commits = run.git_history(git_dir)
    dated = dated_games(dataset / "game-moves.csv")
    excluded, batch_count = excluded_batches(dataset, dated)
    totals = {}
    maximum = None
    with sqlite3.connect(checkpoint.resolve().as_uri() + "?mode=ro", uri=True) as database:
        for identifier, hashes in database.execute(
                "SELECT run, hashes FROM manifests WHERE dataset=? ORDER BY rowid",
                (run.dataset_id(dataset),)):
            rows = database.execute(
                "SELECT batch, count, scores FROM batches WHERE run = ?", (identifier,)
            ).fetchall()
            if len(rows) != batch_count:
                continue
            keys = json.loads(hashes)
            scores = [0] * len(keys)
            maximum = 0
            for index, count, partial in rows:
                if index not in excluded:
                    maximum += count
                    scores = [score + value for score, value in zip(scores, json.loads(partial), strict=True)]
            totals.update(zip(keys, scores, strict=True))
    missing = sum(key not in totals for key, _ in commits)
    if missing:
        raise ValueError(f"Need full checkpoint scores for {missing} more commits")
    scores = [totals[key] for key, _ in commits]
    with output.open("w", newline="", encoding="utf-8") as destination:
        writer = csv.writer(destination, lineterminator="\n")
        writer.writerow(run.COLUMNS)
        writer.writerows((commit, score, timestamp)
                         for (commit, timestamp), score in zip(commits, scores, strict=True))
    output.with_name(f"{output.stem}.max-score.txt").write_text(f"{maximum}\n", encoding="utf-8")
    print(f"Excluded {len(excluded):,} of {batch_count:,} batches for {len(dated):,} dated games")
    print(f"Maximum possible score: {maximum:,}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--git-dir", type=Path, default=run.ROOT / ".git-local")
    parser.add_argument("--dataset", type=Path, default=run.ROOT / "datasets" / "lc0-positions")
    parser.add_argument("--checkpoint", type=Path, default=run.HERE / "progress.sqlite")
    parser.add_argument("--output", type=Path, default=run.HERE / "scores-unmarked.csv")
    args = parser.parse_args()
    if args.output.resolve() == run.HERE / "scores.csv":
        parser.error("use a separate CSV for the filtered scores")
    sys.path.append(str(run.ROOT / run.PROJECT / ".deps"))
    try:
        export(args.checkpoint, args.dataset, args.git_dir, args.output)
    except (OSError, sqlite3.Error, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
