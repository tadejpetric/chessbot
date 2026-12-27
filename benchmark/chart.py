"""Plot the number of correctly predicted moves at each commit."""

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path, nargs="?", default=HERE / "scores.csv")
    parser.add_argument("--output", type=Path, default=HERE / "scores.png")
    parser.add_argument("--title", default="LC0 interpretability next-move benchmark")
    args = parser.parse_args()

    with args.csv.open(newline="", encoding="utf-8") as source:
        rows = sorted(csv.DictReader(source), key=lambda row: (
            datetime.fromisoformat(row["datetime"]), row["commit_hash"]
        ))
    if not rows:
        parser.error("the CSV contains no commit scores")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import StrMethodFormatter

    commits = [row["commit_hash"][:8] for row in rows]
    scores = [int(row["score"]) for row in rows]
    positions = range(len(commits))
    figure, axis = plt.subplots(figsize=(max(8, len(commits) * 0.37), 4.8),
                                layout="constrained")
    axis.plot(positions, scores, color="#1e5c93", marker="o", markersize=4, linewidth=1.6)
    references = args.csv.with_suffix(".references.txt")
    if references.exists():
        data = json.loads(references.read_text())
        maximum = int(args.csv.with_suffix(".max-score.txt").read_text())
        if data["maximum"] != maximum:
            parser.error("reference and commit move counts differ")
        low, high = min(scores), max(scores)
        padding = max((high - low) * .15, high * .02, 1)
        visible = sorted((value, name) for name, value in data["scores"].items()
                         if low - padding <= value <= high + padding)
        for i, (value, name) in enumerate(visible):
            axis.axhline(value, color=plt.get_cmap("tab20")((2*i + 2) % 20 + i//10),
                         linestyle="--", linewidth=1.2, label=f"{name} ({value:,})", zorder=1)
        if visible:
            axis.legend(loc="center left", bbox_to_anchor=(1, .5), fontsize=9)
    axis.set_xticks(positions, commits, rotation=55, ha="right")
    axis.set_xlabel("Commit (oldest to newest)")
    axis.set_ylabel("Correctly predicted moves")
    axis.set_title(args.title, loc="left")
    axis.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    axis.grid(axis="y", alpha=0.25)
    figure.savefig(args.output, dpi=160)
    plt.close(figure)


if __name__ == "__main__":
    main()
