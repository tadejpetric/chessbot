# LC0 interpretability benchmark

Each played half-move in `master-games.pgn` and `tcec-games.pgn` is worth one point. At each position, the benchmark uses the commit's Python rules and bundled fitted queue readout. A unique top prediction earns a point when it matches the recorded move. An incorrect prediction or a tie earns zero. The actual recorded move advances the board for the next prediction.

`scores.csv` contains one row per commit reachable from the refs or HEAD in `.git-local`. Its columns are `commit_hash,score,datetime`. The datetime is Git's committer timestamp with its UTC offset. `scores.max-score.txt` records the total number of recorded moves.

Some games in the dataset informed the rules or readout. The score measures agreement with the full dataset and includes positions used during development.

From the workspace root, run with Python 3.14, python-chess, and Matplotlib. The runner also finds the project-local python-chess installation in `lc0-interpretability/.deps`.

```sh
python benchmark/run.py --reuse --checkpoint benchmark/progress.sqlite
python benchmark/chart.py
```

Each invocation snapshots the reachable commits at startup. Run the same command
again to pick up later commits. With `--reuse`, the runner reads completed hashes
from the output CSV and verifies the PGN fingerprint in `scores.dataset.sha256`.
Keep these files, the maximum and the checkpoint together. Omit `--reuse` to
rebuild the CSV after changing the dataset or scoring logic.

The optional checkpoint saves completed game batches and their commit lists.
Interrupted groups resume before newly added commits. Repeat the same benchmark command to resume. The full run is CPU-intensive. For a quick check, give a small run its own CSV.

```sh
python benchmark/run.py --limit-games 2 --output /tmp/chess-smoke.csv
python benchmark/chart.py /tmp/chess-smoke.csv --output /tmp/chess-smoke.png
```

Scoring several new commits together lets each worker evaluate unchanged rules
once per position. Each revision still applies its own rule order and fitted
readout. Rules must treat shared context results and moves in board history as
read-only. Each board copy has independent stacks for pushing and popping moves.
Run `python -m unittest benchmark.test_run` from the workspace root to check
rule sharing and history handling.

The chart sorts commits by timestamp and uses consecutive x coordinates for equal spacing.

## Exclude batches containing investigated games

The runner groups consecutive games into batches of 16, reading the master PGN before the TCEC PGN. If any row for a game in `game-moves.csv` has a nonempty `last_checked_date`, the filtered export excludes that entire batch from every commit's score and from the maximum. All commits are evaluated against the same set of remaining games.

Once the checkpoint contains the full run, export the filtered CSV and chart.

```sh
python benchmark/unmarked.py
python benchmark/chart.py benchmark/scores-unmarked.csv --output benchmark/scores-unmarked.png \
    --title "LC0 next-move benchmark excluding investigated batches"
```

The filtered maximum is in `scores-unmarked.max-score.txt`. Rerun these two commands after updating the queue dates. The export reads the saved batch scores, so changes to the dates do not require new model predictions.


## Pool reference lines

Run from the root with the engines described in [the Elo setup](../benchmark-elo/README.md).

```sh
python benchmark/references.py --jobs 6
python benchmark/chart.py
```

The 16 calibrated opponents each choose a move on the same recorded positions.
An exact match earns one point. Stochastic opponents use sampled moves, so these
scores can vary. The five mixes share the Maia 1100 prediction per position.
The expensive full pass is independent of Git history. Resume by repeating the
command after interruption. Run only one copy at a time. Completed batches live
in `scores.references.sqlite`. Each finished group updates `scores.references.txt`.
Change the pool version in the script if the move selection logic changes.

The chart reads the matching references file beside its CSV. It draws scores
inside the commit range plus 15% of that span on each side, with a minimum
margin of 2% of the highest score or one point. Filtered charts do not use
full-dataset references.
