"""Play a committed interpretability predictor against a benchmark opponent."""
import argparse
import asyncio
import importlib
import json
import logging
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import urllib.request
from contextlib import ExitStack

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "lc0-interpretability/.deps"))
sys.path.insert(0, str(ROOT))
import chess
import chess.engine
from benchmark.run import extract_snapshots

RATINGS = [str(n) for n in range(1100, 2000, 100)]
OPENINGS = ["", "e4 e5", "d4 d5", "e4 c5", "Nf3 d5", "c4 e5", "d4 Nf6",
            "e4 e6", "e4 c6", "c4 Nf6", "Nf3 Nf6", "e4 d6"]


def load_player(directory, commit, rng):
    git = ["git", "-C", str(ROOT), f"--git-dir={ROOT / '.git-local'}"]
    revision = subprocess.check_output(
        [*git, "rev-parse", "--verify", "--end-of-options", commit + "^{commit}"],
        text=True).strip()
    extract_snapshots(git, [(revision, None)], directory)
    sys.path.insert(0, str(directory))
    package = f"model_{revision}"
    rules = importlib.import_module(package + ".rules")
    predictor = importlib.import_module(package + ".predictor")
    readout = predictor.load_readout(directory / package / "results/queue-readout.json")

    def choose(board, game):
        analysis = rules.analyze(board)
        features = predictor.Features.from_analysis(analysis)
        policy = readout.predict((m.uci() for m in analysis.moves), features).policy
        peak = max(policy.values())
        return board.parse_uci(rng.choice(sorted(m for m in policy if policy[m] == peak)))

    return revision, choose


LOW = [str(n) for n in range(600, 1100, 100)]
MIX = ["maia-" + str(n) for n in (10, 25, 50, 75, 90)]
SIMPLE = ["random", "capture", "greedy", "material-1", "material-2"]
POOL = SIMPLE + MIX + ["1100"] + LOW
VALUES = [0, 1, 3, 3, 5, 9, 0]
TABLE = Path(__file__).with_name("ratings.json")


def capture_value(board, move):
    victim = 1 if board.is_en_passant(move) else board.piece_type_at(move.to_square)
    return VALUES[victim or 0]


def gain(board, move):
    promotion = VALUES[move.promotion] - 1 if move.promotion else 0
    return capture_value(board, move) + promotion


def simple(model, board, rng):
    moves = list(board.legal_moves)
    if model == "random":
        return rng.choice(moves)

    def evaluate(move):
        if model == "capture":
            return int(board.is_capture(move))
        if model == "greedy":
            return capture_value(board, move)
        value = gain(board, move)
        if model == "material-1":
            return value
        board.push(move)
        try:
            return value - max((gain(board, reply) for reply in board.legal_moves), default=0)
        finally:
            board.pop()

    scores = [evaluate(move) for move in moves]
    peak = max(scores)
    return rng.choice([m for m, score in zip(moves, scores) if score == peak])


def start_engine(stack, command, **kwargs):
    """Run UCI on the calling thread, with one event loop per engine."""
    runner = stack.enter_context(asyncio.Runner())
    transport, engine = runner.run(chess.engine.popen_uci(command, **kwargs))
    stack.callback(transport.close)
    stack.callback(lambda: runner.run(engine.quit()))
    return runner, engine


def engine_player(runner, engine):
    def choose(board, game):
        result = runner.run(engine.play(board, chess.engine.Limit(nodes=1), game=game))
        return result.move
    return choose


def opponent(model, stack, rng):
    if model in SIMPLE:
        return lambda board, game: simple(model, board, rng)
    if model in LOW:
        binary = Path(__file__).parent / ".venv/bin/maia3-5m"
        if not binary.exists():
            raise SystemExit("Install Maia 3 with bash benchmark-elo/setup-maia3.sh")
        runner, engine = start_engine(stack,
            [str(binary), "--device", "cpu", "--revision", "b6559de2398d7140b985f28fd2c19fb5e47ddabe",
             "--seed", str(rng.randrange(2**31))],
            env=dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1"))
        runner.run(engine.configure({"Elo": int(model), "Temperature": "1"}))
        return engine_player(runner, engine)
    fraction = 1
    if model in MIX:
        fraction = int(model.split("-")[1]) / 100
        model = "1100"
    weights = ROOT / "nets" / f"maia-{model}.pb.gz"
    if not weights.exists():
        weights.parent.mkdir(exist_ok=True)
        url = "https://github.com/CSSLab/maia-chess/releases/download/v1.0/"
        print(f"Downloading {weights.name}", flush=True)
        with tempfile.TemporaryDirectory(dir=weights.parent) as tmp:
            download = Path(tmp) / weights.name
            urllib.request.urlretrieve(url + weights.name, download)
            download.replace(weights)
    runner, engine = start_engine(stack, [
        str(ROOT / "lc0-cpu-local/release/lc0"), "--backend=blas",
        "--backend-opts=threads=1", "--threads=1", f"--weights={weights}"])
    play_engine = engine_player(runner, engine)

    def choose(board, game):
        if fraction < 1 and rng.random() >= fraction:
            return rng.choice(list(board.legal_moves))
        return play_engine(board, game)

    return choose


def play(opening, color, player, other):
    board = chess.Board()
    game = object()
    for move in opening.split():
        board.push_san(move)
    while (outcome := board.outcome(claim_draw=True)) is None:
        if board.turn == color:
            try:
                move = player(board, game)
            except Exception:
                return chess.Outcome(chess.Termination.VARIANT_LOSS, not color), board.ply()
        else:
            move = other(board, game)
        board.push(move)
    return outcome, board.ply()


def performance(ratings, points):
    """Find the Elo whose expected total equals the observed points."""
    if points == 0 or points == len(ratings):
        return None
    low, high = min(ratings) - 10000, max(ratings) + 10000
    for _ in range(60):
        mid = (low + high) / 2
        expected = sum(1 / (1 + 10 ** ((r - mid) / 400)) for r in ratings)
        if expected < points:
            low = mid
        else:
            high = mid
    return mid


def main():
    logging.getLogger("chess.engine").setLevel(logging.ERROR)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="1100", type=lambda s: s if s in MIX else s.removeprefix("maia-"),
                        choices=RATINGS + LOW + MIX + SIMPLE + ["pool"])
    parser.add_argument("--commit", default="HEAD")
    parser.add_argument("--iters", type=int, default=4)
    args = parser.parse_args()
    if args.iters < 1:
        parser.error("--iters must be positive")
    return run(args)


def run(args):
    ratings = json.loads(TABLE.read_text())["ratings"] if TABLE.exists() else {}
    if args.model == "pool":
        if not ratings:
            raise ValueError("Run calibrate.py first")
        ordered = sorted(ratings, key=ratings.get)
        # Interleave the lower and upper halves for short runs.
        middle = len(ordered) // 2
        models = [m for pair in zip(ordered[:middle], ordered[middle:]) for m in pair]
        if len(ordered) % 2:
            models.append(ordered[-1])
    else:
        models = [args.model]
    played = []
    records = {}
    with ExitStack() as stack:
        directory = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        revision, player = load_player(directory, args.commit, random.Random(42))
        opponents = {}
        print(f"Interpretability {revision} vs {args.model}", flush=True)
        for i in range(args.iters):
            model = models[(i // 2) % len(models)]
            if model not in opponents:
                opponents[model] = opponent(model, stack, random.Random(43))
            other = opponents[model]
            played.append(model)
            color = i % 2 == 0
            opening = OPENINGS[(i // (2 * len(models))) % len(OPENINGS)]
            result, plies = play(opening, color, player, other)
            record = records.setdefault(model, [0, 0, 0])
            if result.winner is None:
                record[1] += 1
            elif result.winner == color:
                record[0] += 1
            else:
                record[2] += 1
            print(f"{i+1}. vs {model} as {'White' if color else 'Black'}  {result.result()}  "
                  f"{plies} plies  {result.termination.name.lower()}", flush=True)
    if args.model == "pool":
        print("\nOpponent       Elo      W/D/L      Win    W + D    Score")
        for model in sorted(records, key=ratings.get):
            w, d, l = records[model]
            games = w + d + l
            wdl = f"{w}/{d}/{l}"
            print(f"{model:<12} {ratings[model]:5.0f}  {wdl:>9}  {w/games:7.1%}"
                  f"  {(w+d)/games:7.1%}  {(w+d/2)/games:7.1%}")
        print()
    wins, draws, losses = map(sum, zip(*records.values()))
    n = args.iters
    score = (wins + draws / 2) / n
    print(f"Interpretability W/D/L  {wins}/{draws}/{losses}")
    print(f"Win {wins/n:.1%}   Win or draw {(wins+draws)/n:.1%}   Score {score:.1%}")
    if args.model in RATINGS and args.model not in ratings:
        ratings[args.model] = int(args.model)
        print("Using nominal Maia rating.")
    estimate = None
    if all(model in ratings for model in played):
        if len(models) == 1:
            print(f"Opponent Elo {ratings[args.model]:.0f}")
        estimate = performance([ratings[m] for m in played], wins + draws / 2)
        if estimate is None:
            print("No finite Elo estimate at 0% or 100% score.")
        else:
            print(f"Performance Elo {estimate:.0f}")
    else:
        print("Opponent unrated. Run calibrate.py to include it.")

    return wins, draws, losses, estimate


if __name__ == "__main__":
    main()
