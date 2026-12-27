"""Plot performance Elo across committed predictors, caching finished matches."""
import argparse
import contextlib
import csv
import hashlib
import io
import logging
from pathlib import Path

import match
from benchmark.run import git_history

HERE = Path(__file__).resolve().parent
FIELDS = ("commit_hash", "datetime", "wins", "draws", "losses", "elo")


def plot(rows, output, iters):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axis = plt.subplots(figsize=(max(8, len(rows)*0.37), 4.8), layout="constrained")
    positions = range(len(rows))
    values = [float(row["elo"] or "nan") for row in rows]
    axis.plot(positions, values, color="#1e5c93", marker="o", markersize=4)
    axis.set_xticks(positions, [row["commit_hash"][:8] for row in rows],
                    rotation=55, ha="right")
    axis.set_title(f"Pool performance Elo · {iters} games per commit", loc="left")
    axis.set_ylabel("Performance Elo")
    axis.set_xlabel("Commit (oldest to newest)")
    for i, row in enumerate(rows):
        if row["elo"] == "":
            won = int(row["wins"]) > 0
            axis.text(i, .95 if won else .05, "W" if won else "L",
                      ha="center", transform=axis.get_xaxis_transform())
    axis.grid(axis="y", alpha=.25)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iters", type=int, default=32)
    args = parser.parse_args()
    if args.iters < 1:
        parser.error("--iters must be positive")
    logging.getLogger("chess.engine").setLevel(logging.ERROR)
    signature = hashlib.sha256(match.TABLE.read_bytes() + Path(match.__file__).read_bytes())
    path = HERE / f"history-{args.iters}-{signature.hexdigest()[:12]}.csv"
    _, commits = git_history(match.ROOT / ".git-local")
    cached = {}
    if path.exists():
        with path.open(newline="") as source:
            cached = {row["commit_hash"]: row for row in csv.DictReader(source)}
    rows = []
    with path.open("a", newline="") as destination:
        writer = csv.DictWriter(destination, FIELDS)
        if not destination.tell():
            writer.writeheader()
        for i, (commit, timestamp) in enumerate(commits, 1):
            if commit not in cached:
                print(f"{i}/{len(commits)} {commit[:8]}", flush=True)
                with contextlib.redirect_stdout(io.StringIO()):
                    w,d,l,elo = match.run(argparse.Namespace(commit=commit, model="pool", iters=args.iters))
                row = dict(zip(FIELDS, (commit, timestamp, w,d,l, "" if elo is None else elo)))
                writer.writerow(row)
                destination.flush()
                cached[commit] = row
            rows.append(cached[commit])
    plot(rows, path.with_suffix(".png"), args.iters)
    print(path, path.with_suffix(".png"))


if __name__ == "__main__":
    main()
