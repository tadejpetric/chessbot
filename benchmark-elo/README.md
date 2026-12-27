# Interpretability match benchmark

Run from the workspace root with Python 3.14 and python-chess. The runner
finds the existing installation in `lc0-interpretability/.deps`.

```sh
python benchmark-elo/run.py --model pool --iters 32
python benchmark-elo/run.py --model maia-50 --iters 10 --commit HEAD~1
python benchmark-elo/run.py --model 600 --iters 4
python benchmark-elo/run.py --model greedy --iters 4
```

The default is four games against 1100. The commit defaults to HEAD in
`.git-local`. Uncommitted edits are excluded. Use trusted commits since their
Python rules and predictor run locally.

## Opponents

| --model | Move selection |
| --- | --- |
| pool | Cycle through calibrated opponents in color-swapped pairs. With the supplied ratings, 32 games covers all 16 once per color. |
| random | Uniform legal move |
| capture | Any capture if available, otherwise random |
| greedy | Capture the most valuable available piece, otherwise random |
| material-1 | Maximize immediate material gain including promotions |
| material-2 | Maximize gain after subtracting the opponent's best immediate material reply |
| maia-10, maia-25, maia-50, maia-75, maia-90 | Percentage chance per move of using Maia 1100. Otherwise play randomly. |
| 600, 700, 800, 900, 1000 | Maia 3 5M with both player ratings set to that number and sampling temperature 1 |
| 1100 through 1900 in steps of 100 | Original Maia nets at one node per move, also accepted as maia-1100 etc. |

The material opponents use 1/3/3/5/9 piece values and ignore positional and
mate bonuses. Fixed seeds resolve ties and drive sampling. Our predictor plays
a highest-probability legal move.

The simple opponents need no engine. Original Maia and mixes use the
[local CPU build](../README-lc0.md) and download missing weights to `nets/`.
For [Maia 3](https://github.com/CSSLab/maia3) and the full pool, install once
on a fresh machine with `bash benchmark-elo/setup-maia3.sh`. This creates an
isolated CPU PyTorch environment and caches the 5M checkpoint.

## Comparing commits

Keep the same ratings file, opponent, and game count across runs.
`--iters` counts total games. White and Black alternate, starting with our
model as White. Each opponent gets the initial position twice, then different
short openings in subsequent pairs, repeating after 12 pairs per opponent.
Both sides claim available draws immediately.

Individual results use White's perspective. The summary uses our model's
perspective. Score counts a draw as half a point. Performance Elo is the
rating whose expected points against the actual opponents equal our points,
using the standard 400-point logistic formula. Sweeps have no finite estimate.

## Recalibrating

The included `ratings.json` is a preliminary 240-game round robin with two
games per pair. Its matches are rows of [first opponent, second opponent,
first wins, draws, first losses]. To replace it with a longer calibration run:

```sh
python benchmark-elo/calibrate.py --iters 10 --jobs 4
```

Here `--iters` is an even number of games **per pair**. Lower `--jobs` to
reduce memory use. Adding `--skip-maia3` replaces the table with an 11-player
pool that needs only Lc0. Back up the table before changing the scale.

The fit anchors original Maia 1100 at 1100 and adds half a virtual draw per
pair to keep extreme ratings finite. Numeric model names are input settings.
Use measured ratings for comparisons within this pool. Maia 1200–1900 are
outside the tournament and use their nominal labels. Small samples, frequent
stalemates, and opponent-specific weaknesses limit precision. These ratings
do not establish a human playing level.

Pool runs include a summary for each opponent played, sorted by internal Elo.
W/D/L, win rate, win-or-draw rate and score are from our model’s perspective.

## Performance Elo history

From the workspace root, run

```sh
python benchmark-elo/history.py --iters 32
```

Each commit plays the same pool schedule as `run.py --model pool --iters 32`.
The runner snapshots all reachable commits at startup and saves each completed
match to `history-32-<digest>.csv`. Rerun to resume, include newer commits and
redraw the adjacent PNG. The game count, ratings file and match code determine
the cache. A sweep leaves Elo blank and appears as W or L on the plot.
Two games are useful for a smoke test but cover only the first opponent.
