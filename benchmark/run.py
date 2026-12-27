"""Score each commit's fitted Python predictor against both full-game PGNs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from datetime import datetime
import hashlib
import importlib
import json
import multiprocessing
from pathlib import Path
import sqlite3
import os
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from types import ModuleType

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
PROJECT = "lc0-interpretability"
PGNS = ("master-games.pgn", "tcec-games.pgn")
COLUMNS = ("commit_hash", "score", "datetime")


def git_history(git_dir):
    command = ["git", f"--git-dir={git_dir}"]
    log = subprocess.check_output(
        [*command, "log", "--all", "HEAD", "--format=%H%x09%cI"], text=True
    )
    commits = [tuple(line.split("\t")) for line in log.splitlines()]
    return command, sorted(commits, key=lambda row: (datetime.fromisoformat(row[1]), row[0]))


def extract_snapshots(command, commits, directory):
    for commit, _ in commits:
        snapshot = directory / f"model_{commit}"
        snapshot.mkdir()
        (snapshot / "__init__.py").touch()
        with subprocess.Popen(
            [*command, "archive", commit, f"{PROJECT}/rules",
             f"{PROJECT}/predictor.py", f"{PROJECT}/results/queue-readout.json"],
            stdout=subprocess.PIPE,
        ) as process:
            with tarfile.open(fileobj=process.stdout, mode="r|") as archive:
                archive.extractall(snapshot, filter="data")
            if process.wait():
                raise RuntimeError(f"Could not export {commit}")
        # Keep each snapshot's internal relative imports isolated.
        for path in (snapshot / PROJECT).iterdir():
            path.rename(snapshot / path.name)
        (snapshot / PROJECT).rmdir()


def function_key(function, known):
    """Key historical rules by executable code and the globals they reference."""
    if function in known:
        return known[function]
    code = function.__code__
    # Fall back to identity on cycles other than direct self-recursion.
    known[function] = function
    kwdefaults = tuple((name, type(value), value)
                       for name, value in (function.__kwdefaults__ or {}).items())
    # @rule wrappers capture their implementation and selector. moves_by
    # selectors in turn capture piece types, flags and square masks.
    captured = []
    for cell in function.__closure__ or ():
        value = cell.cell_contents
        if isinstance(value, type(function)):
            captured.append(function_key(value, known))
        elif type(value) in (str, int, float, bool, type(None)):
            captured.append((type(value), value))
        else:
            return function
    globals_used = []
    pending = [code]
    while pending:
        body = pending.pop()
        pending.extend(value for value in body.co_consts if isinstance(value, type(code)))
        for name in body.co_names:
            if name not in function.__globals__:
                continue
            value = function.__globals__[name]
            if value is function:
                value = ("self", function.__qualname__)
            elif isinstance(value, type(function)):
                value = function_key(value, known)
            elif (name == "moves_by" and getattr(value, "__module__", "").endswith(".rules.queries")
                  and hasattr(value, "cache_parameters") and hasattr(value, "__wrapped__")):
                # The selector factory is decorated with functools.cache.
                value = (type(value), tuple(value.cache_parameters().items()),
                         function_key(value.__wrapped__, known))
            elif isinstance(value, ModuleType):
                pass
            elif isinstance(value, type) and value.__module__.startswith("model_"):
                value = (value.__qualname__, Path(sys.modules[value.__module__].__file__).read_bytes())
            elif (name == "PIECE_VALUES" and type(value) is dict
                  and all(type(k) is int and type(v) is int for k, v in value.items())):
                # Read-only piece values used by recursive exchange analysis.
                value = (dict, tuple(value.items()))
            elif not isinstance(value, (str, int, float, tuple, bool, type(None))):
                return function
            globals_used.append((name, value))

    # Python compares code objects structurally across snapshot paths.
    # Include the module within the snapshot to isolate unrelated rules.
    module = function.__module__
    if module and module.startswith("model_"):
        module = module.partition(".")[2]
    known[function] = (module, function.__qualname__, code, tuple(captured),
                       tuple(globals_used), function.__defaults__, kwdefaults)
    try:
        hash(known[function])
    except TypeError:
        known[function] = function
    return known[function]


def initialize(directory, commits):
    global models
    sys.path.insert(0, str(directory))
    sys.path.append(str(ROOT / PROJECT / ".deps"))
    known = {}
    canonical = {}
    models = []
    for commit, _ in commits:
        package = f"model_{commit}"
        rules = importlib.import_module(f"{package}.rules")
        predictor = importlib.import_module(f"{package}.predictor")
        model_path = Path(predictor.__file__).with_name("results") / "queue-readout.json"
        readout = predictor.load_readout(model_path)
        registry = []
        for rule in rules.RULES:
            if isinstance(rule, rules.When):
                condition, members = rule.condition, rule.rules
            else:
                condition, members = None, (rule,)
            condition_id = (
                canonical.setdefault(function_key(condition, known), condition) if condition else None
            )
            if not registry or registry[-1][0] is not condition_id:
                registry.append((condition_id, []))
            registry[-1][1].extend(
                canonical.setdefault(function_key(member, known), member) for member in members
            )
        context_type = importlib.import_module(f"{package}.rules.core").Context
        core_source = Path(sys.modules[context_type.__module__].__file__).read_bytes()
        models.append((rules, predictor, readout, registry,
                       canonical.setdefault(core_source, context_type)))


def predictions(board, played):
    # Reuse rule evidence for this board only. Keep the revision's own registry
    # order, validation, feature reduction and policy when computing its result.
    contexts = {}
    for rules, predictor, readout, registry, context_type in models:
        try:
            if context_type not in contexts:
                contexts[context_type] = context_type(board), {}
            context, evidence = contexts[context_type]

            def collect(_context):
                for condition, members in registry:
                    if condition is not None and not context.query(condition):
                        continue
                    for rule in members:
                        if rule not in evidence:
                            evidence[rule] = tuple(rule(context))
                        if evidence[rule]:
                            yield from evidence[rule]

            analysis = rules.analyze(board, rules=(collect,))
            features = predictor.Features.from_analysis(analysis)
            yield readout.predict((move.uci() for move in analysis.moves), features).best_move == played
        except Exception:
            yield False


def game_batches(dataset, batch_size, limit):
    import chess.pgn

    batch = []
    for filename in PGNS:
        with (dataset / filename).open(encoding="utf-8-sig") as source:
            while limit != 0 and (game := chess.pgn.read_game(source)) is not None:
                if game.errors:
                    raise ValueError(f"{filename}, {game.headers.get('DatasetId')}: {game.errors}")
                batch.append((game.board(), tuple(game.mainline_moves())))
                if limit is not None:
                    limit -= 1
                if len(batch) == batch_size:
                    yield batch
                    batch = []
    if batch:
        yield batch


def scoring_board(board):
    import chess

    if type(board) is not chess.Board or board.move_stack:
        return board

    class ScoringBoard(chess.Board):
        def copy(self, *, stack=True):
            # Rules treat history moves as read-only. Keep independent stacks
            # for push/pop without cloning every Move for every candidate.
            child = super().copy(stack=False)
            if stack:
                size = len(self.move_stack) if stack is True else stack
                child.move_stack = self.move_stack[-size:]
                child._stack = self._stack[-size:]
            return child

    return ScoringBoard(board.fen(en_passant="fen", promoted=True), chess960=board.chess960)


def score_batch(batch):
    scores = [0] * len(models)
    maximum = 0
    for board, moves in batch:
        board = scoring_board(board)
        for played in moves:
            for index, correct in enumerate(predictions(board, played.uci())):
                scores[index] += correct
            maximum += 1
            board.push(played)
    return maximum, scores



def run_batches(command, commits, args, database=None, run_id=None):
    completed = {}
    if database is not None:
        completed = {
            index: (count, json.loads(scores))
            for index, count, scores in database.execute(
                "SELECT batch, count, scores FROM batches WHERE run = ?", (run_id,)
            )
        }
    maximum = sum(count for count, _ in completed.values())
    scores = [sum(batch[i] for _, batch in completed.values()) for i in range(len(commits))]
    if completed:
        print(f"Resuming after {maximum:,} moves", flush=True)

    with TemporaryDirectory(prefix="chess-benchmark-") as path:
        directory = Path(path)
        extract_snapshots(command, commits, directory)
        batches = ((index, batch) for index, batch in enumerate(
            game_batches(args.dataset, 16, args.limit_games), 1
        ) if index not in completed)
        with ProcessPoolExecutor(max_workers=args.jobs, mp_context=multiprocessing.get_context("spawn"),
                                 initializer=initialize, initargs=(directory, commits)) as workers:
            for index, count, partial in workers.map(
                score_numbered_batch, batches, buffersize=args.jobs * 2
            ):
                if database is not None:
                    with database:
                        database.execute("INSERT OR REPLACE INTO batches VALUES (?, ?, ?, ?)",
                                         (run_id, index, count, json.dumps(partial)))
                maximum += count
                scores = [total + score for total, score in zip(scores, partial, strict=True)]
                if index % 20 == 0:
                    print(f"Scored {maximum:,} moves for every commit", flush=True)
    return maximum, scores


def score_numbered_batch(item):
    index, batch = item
    count, partial = score_batch(batch)
    return index, count, partial

def dataset_id(dataset):
    digest = hashlib.sha256()
    for filename in PGNS:
        with (dataset / filename).open("rb") as source:
            digest.update(hashlib.file_digest(source, "sha256").digest())
    return digest.hexdigest()


def checkpoint_groups(database, dataset, commits, reuse):
    """Resume prior groups before starting commits added since the last run."""
    database.execute("CREATE TABLE IF NOT EXISTS manifests "
                     "(run TEXT PRIMARY KEY, dataset TEXT, hashes TEXT)")
    remaining = dict(commits)
    if reuse:
        for run, hashes in database.execute(
                "SELECT run, hashes FROM manifests WHERE dataset=? ORDER BY rowid DESC", (dataset,)):
            group = json.loads(hashes)
            if all(key in remaining for key in group):
                yield run, [(key, remaining.pop(key)) for key in group]
    if remaining:
        group = list(remaining.items())
        signature = hashlib.sha256(Path(__file__).read_bytes())
        signature.update(repr((group, dataset, sys.version)).encode())
        run = signature.hexdigest()
        with database:
            database.execute("INSERT OR REPLACE INTO manifests VALUES (?,?,?)",
                             (run, dataset, json.dumps(list(remaining))))
        yield run, group


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--git-dir", type=Path, default=ROOT / ".git-local")
    parser.add_argument("--dataset", type=Path, default=ROOT / "datasets" / "lc0-positions")
    parser.add_argument("--output", type=Path, default=HERE / "scores.csv")
    parser.add_argument("--jobs", type=int, default=os.process_cpu_count() or 1)
    parser.add_argument("--limit-games", type=int, help="cap the total game count for a smoke run")
    parser.add_argument("--reuse", action="store_true",
                        help="reuse finished scores from the output CSV for the same PGNs")
    parser.add_argument("--checkpoint", type=Path, help="save completed batches for a resumable run")
    args = parser.parse_args()
    if args.jobs < 1 or (args.limit_games is not None and args.limit_games < 1):
        parser.error("--jobs and --limit-games must be positive")
    if args.limit_games is not None and args.output.resolve() == HERE / "scores.csv":
        parser.error("use --output to give a smoke run its own CSV")
    sys.path.append(str(ROOT / PROJECT / ".deps"))
    command, commits = git_history(args.git_dir)
    history = commits
    cached = {}
    dataset_hash = dataset_id(args.dataset)
    fingerprint = args.output.with_suffix(".dataset.sha256")
    if args.reuse and args.limit_games is not None:
        parser.error("--reuse is for full runs only")
    if args.reuse and args.output.exists():
        if not fingerprint.exists() or fingerprint.read_text().strip() != dataset_hash:
            parser.error("dataset changed, omit --reuse to rescore")
        maximum = int(args.output.with_suffix(".max-score.txt").read_text())
        with args.output.open(newline="") as source:
            cached = {row["commit_hash"]: int(row["score"]) for row in csv.DictReader(source)}
        commits = [row for row in history if row[0] not in cached]
        if not commits:
            print("All commits already scored")
            return
    print(f"Scoring {len(commits)} commits with {args.jobs} workers", flush=True)
    def record(group, count, scores):
        nonlocal maximum
        if cached and maximum != count:
            parser.error("cached move count differs, omit --reuse to rescore")
        maximum = count
        cached.update((commit, score) for (commit, _), score in zip(group, scores, strict=True))

    if args.checkpoint:
        dataset = dataset_hash if args.limit_games is None else f"{dataset_hash}:{args.limit_games}"
        with sqlite3.connect(args.checkpoint) as database:
            database.execute("CREATE TABLE IF NOT EXISTS batches "
                             "(run TEXT, batch INTEGER, count INTEGER, scores TEXT, "
                             "PRIMARY KEY (run, batch))")
            for run, group in checkpoint_groups(database, dataset, commits, args.reuse):
                record(group, *run_batches(command, group, args, database, run))
    else:
        record(commits, *run_batches(command, commits, args))
    if maximum == 0:
        raise ValueError("The dataset has no recorded moves")
    temporary = args.output.with_suffix(".csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(COLUMNS)
        writer.writerows((commit, cached[commit], timestamp) for commit, timestamp in history)
    temporary.replace(args.output)
    fingerprint.write_text((dataset_hash if args.limit_games is None else "sample") + "\n")
    args.output.with_name(f"{args.output.stem}.max-score.txt").write_text(
        f"{maximum}\n", encoding="utf-8"
    )
    print(f"Maximum possible score: {maximum:,}", flush=True)


if __name__ == "__main__":
    main()
