"""Collect checkpoint labels, fit sparse rule weights and measure fidelity on replayed PGNs."""

import argparse
from contextlib import closing
from dataclasses import asdict
import hashlib
import heapq
from itertools import islice
import json
import math
from pathlib import Path
import sqlite3
from tempfile import NamedTemporaryFile

import chess
import chess.pgn

from dataloader import parse_locator
from policy_fit import fit_queue_policy, prioritize_moves, refine_policy
from position import GAME_ID, PLY
from predictor import Features, Prediction, Readout, probabilities, rule_version
from rules import analyze
from suite_cases import CASES, DATASET

HERE = Path(__file__).resolve().parent
CASE_PLIES = {GAME_ID: {PLY}}
for case in CASES:
    CASE_PLIES.setdefault(case.game_id, set()).add(case.ply)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def open_store(path, weights=None):
    db = sqlite3.connect(path, timeout=60)
    try:
        db.execute("PRAGMA foreign_keys=ON")
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS metadata (id INTEGER PRIMARY KEY, version TEXT)")
            if weights is not None:
                identity = json.dumps({"schema": 1, "checkpoint_sha256": file_hash(weights),
                                       "encoder_sha256": file_hash(HERE / "network.py"),
                                       "history_fill": "fen_only"})
                db.execute("INSERT OR IGNORE INTO metadata VALUES (1, ?)", (identity,))
                if db.execute("SELECT version FROM metadata WHERE id=1").fetchone()[0] != identity:
                    raise ValueError("Database belongs to a different checkpoint or encoder version")
            elif db.execute("SELECT 1 FROM metadata WHERE id=1").fetchone() is None:
                raise ValueError("Collect teacher labels before fitting or evaluating")
            db.execute("""CREATE TABLE IF NOT EXISTS games (
                id TEXT PRIMARY KEY, name TEXT, start TEXT, moves TEXT, split TEXT)""")
            db.execute("""CREATE TABLE IF NOT EXISTS labels (
                input TEXT PRIMARY KEY, target TEXT NOT NULL)""")
            db.execute("""CREATE TABLE IF NOT EXISTS samples (
                game TEXT REFERENCES games, ply INTEGER, input TEXT REFERENCES labels,
                PRIMARY KEY(game, ply))""")
            db.execute("CREATE INDEX IF NOT EXISTS by_input ON samples(input)")
            db.execute("""CREATE TABLE IF NOT EXISTS evidence (
                game TEXT, ply INTEGER, version TEXT, features TEXT, status TEXT, choice TEXT,
                PRIMARY KEY(game, ply, version), FOREIGN KEY(game,ply) REFERENCES samples)""")
        return db
    except BaseException:
        db.close()
        raise


def game_split(game_hash, name):
    if name in CASE_PLIES:
        return "train"
    bucket = int(game_hash[:8], 16) % 10
    return {0: "test", 1: "validation"}.get(bucket, "train")


def policy_input(board):
    """Use the same history and legal move ordering for probes, controls and labels."""
    from network import encode

    planes = encode(board, repeat_fen=True)
    legal = sorted(m.uci() for m in board.legal_moves)
    key = digest(planes.tobytes() + " ".join(legal).encode())
    return key, planes, legal


def label_position(model, board, planes, legal):
    out = model.forward(planes)
    logits = out.legal_logits(board)
    probs = probabilities([logits[chess.Move.from_uci(m)] for m in legal])
    return Prediction(dict(zip(legal, probs, strict=True)), out.wdl.tolist(), out.moves_left)


def collect(db, path, weights, stride, fixtures, limit, *, locators=None, for_fit=False):
    from network import Network

    model = None
    visited = added = 0
    if for_fit and not locators:
        raise ValueError("Collect explicit queue locators when opting a game into the fit")
    requested = CASE_PLIES if fixtures else locators
    pending = set(requested or ())
    with path.open(encoding="utf-8-sig") as file:
        while limit is None or visited < limit:
            start = file.tell()
            header = chess.pgn.read_headers(file)
            if header is None:
                break
            name = header.get("DatasetId", "")
            if requested is not None and name not in pending:
                continue
            file.seek(start)
            game = chess.pgn.read_game(file)
            board = game.board()
            if game.errors or type(board) is not chess.Board or board.chess960:
                raise ValueError(f"Expected a valid standard chess game at offset {start} in {path}")
            moves = tuple(game.mainline_moves())
            selected = requested[name] if requested is not None else set(range(0, len(moves), stride))
            if requested is not None and max(selected) >= len(moves):
                raise ValueError(f"Missing requested ply for {name}: {max(selected)}")
            sequence = " ".join(move.uci() for move in moves)
            root = board.fen(en_passant="fen")
            game_id = digest(f"{root}\n{sequence}".encode())
            with db:  # Completed games survive interruption. Partial games roll back.
                db.execute("INSERT OR IGNORE INTO games VALUES (?,?,?,?,?)",
                           (game_id, name, root, sequence, game_split(game_id, name)))
                if for_fit or name in CASE_PLIES:
                    db.execute("UPDATE games SET split='train' WHERE id=?", (game_id,))
                existing = {p for p, in db.execute("SELECT ply FROM samples WHERE game=?", (game_id,))}
                missing = selected - existing
                for ply, move in enumerate(islice(moves, max(missing, default=-1) + 1)):
                    if ply in missing:
                        key, planes, legal = policy_input(board)
                        if not db.execute("SELECT 1 FROM labels WHERE input=?", (key,)).fetchone():
                            if model is None:
                                model = Network(weights)
                            target = label_position(model, board, planes, legal)
                            db.execute("INSERT INTO labels VALUES (?,?)", (key, json.dumps(asdict(target))))
                        db.execute("INSERT INTO samples VALUES (?,?,?)", (game_id, ply, key))
                        added += 1
                    board.push(move)
            visited += 1
            pending.discard(name)
            if requested is not None and not pending:
                break
    if pending and limit is None:
        raise ValueError(f"Missing requested games: {sorted(pending)}")
    print(f"Visited {visited} games, added {added} positions")


def prepare(db, version, split=None):
    """Compute each feature set once per game prefix and rule revision."""
    games = db.execute("""SELECT DISTINCT g.id,g.start,g.moves FROM games g JOIN samples s ON g.id=s.game
                          WHERE (? IS NULL OR g.split=?) AND NOT EXISTS (SELECT 1 FROM evidence e
                          WHERE e.game=s.game AND e.ply=s.ply AND e.version=?)""", (split, split, version))
    for game, start, moves in games:
        pending = {p for p, in db.execute("""SELECT ply FROM samples WHERE game=? EXCEPT
                       SELECT ply FROM evidence WHERE game=? AND version=?""", (game, game, version))}
        board = chess.Board(start)
        with db:
            for ply, move in enumerate(moves.split()):
                if ply in pending:
                    analysis = analyze(board)
                    choice = analysis.proof.move.uci() if analysis.proof else None
                    features = Features.from_analysis(analysis)
                    db.execute("INSERT OR IGNORE INTO evidence VALUES (?,?,?,?,?,?)",
                               (game, ply, version, json.dumps(asdict(features)), analysis.status, choice))
                    pending.remove(ply)
                    if not pending:
                        break
                board.push_uci(move)


def examples(db, split, version):
    # Shared prefixes appear in the earliest split only.
    rows = db.execute("""SELECT l.target,e.features,e.status,e.choice,g.id,g.name,s.ply FROM samples s
        JOIN labels l ON l.input=s.input JOIN games g ON g.id=s.game
        JOIN evidence e ON e.game=s.game AND e.ply=s.ply
        WHERE g.split=? AND e.version=? AND NOT EXISTS (
            SELECT 1 FROM samples t JOIN games h ON h.id=t.game WHERE t.input=s.input
            AND ((g.split!='train' AND h.split='train') OR (g.split='test' AND h.split='validation')))
        ORDER BY s.game,s.ply""", (split, version))
    for target, features, status, choice, game, name, ply in rows:
        yield (Prediction(**json.loads(target)), Features(**json.loads(features)), status, choice,
               (game, name, ply))


def baseline(db, version):
    count = lengths = 0
    wdl = [0., 0., 0.]
    total_length = 0.
    for target, _, _, _, _ in examples(db, "train", version):
        count += 1
        for i, p in enumerate(target.wdl):
            wdl[i] += p
        if target.moves_left is not None:
            lengths += 1
            total_length += target.moves_left
    if not count:
        raise ValueError("No training examples in this database")
    return Readout(value_bias=[math.log(max(p / count, 1e-30)) for p in wdl],
                   length_bias=total_length / lengths if lengths else None)


def kl(p, q):
    return sum(a * math.log(a / max(b, 1e-300)) for a, b in zip(p, q, strict=True) if a > 0)


def metrics(db, model, split, version, largest_errors=0):
    worst = []
    n = unique = ambiguous = correct = length_count = 0
    policy_loss = value_loss = length_error = agreement = 0.
    for target, features, status, choice, location in examples(db, split, version):
        predicted = model.predict(target.policy, features)
        n += 1
        best = max(target.policy.values())
        max_prior = max(predicted.policy.values())
        leaders = [m for m, p in predicted.policy.items() if p == max_prior]
        agreement += sum(target.policy[m] == best for m in leaders) / len(leaders)
        unique += status == "unique"
        ambiguous += status == "ambiguous"
        correct += choice is not None and target.policy[choice] == best
        loss = kl(target.policy.values(), predicted.policy.values())
        policy_loss += loss
        if largest_errors:
            game, name, ply = location
            row = (loss, game, ply, name, max(target.policy, key=target.policy.get), choice)
            if len(worst) < largest_errors:
                heapq.heappush(worst, row)
            elif row > worst[0]:
                heapq.heapreplace(worst, row)
        value_loss += kl(target.wdl, predicted.wdl)
        if target.moves_left is not None and predicted.moves_left is not None:
            length_error += abs(target.moves_left - predicted.moves_left)
            length_count += 1
    if not n:
        return {"positions": 0}
    return dict(positions=n, unique=unique, ambiguous=ambiguous, no_proof=n-unique-ambiguous,
                conditional_proof_agreement=correct/unique if unique else None,
                top1_fractional_ties=agreement/n, policy_kl=policy_loss/n, wdl_kl=value_loss/n,
                moves_left_mae=length_error/length_count if length_count else None,
                largest_policy_errors=[
                    dict(kl=loss, game_hash=game, game_id=name, ply=ply, teacher_move=teacher, proof=choice)
                    for loss, game, ply, name, teacher, choice in sorted(worst, reverse=True)])


def training_snapshot(db, version):
    fingerprint = hashlib.sha256()
    count = 0
    for game, ply, key in db.execute("""SELECT s.game,s.ply,s.input FROM samples s JOIN games ON id=s.game
             JOIN evidence e ON e.game=s.game AND e.ply=s.ply
             WHERE split='train' AND e.version=? ORDER BY s.game,s.ply""", (version,)):
        fingerprint.update(f"{game}/{ply}/{key}\n".encode())
        count += 1
    return {"positions": count, "sha256": fingerprint.hexdigest()}


def repetition_controls(db, queue, weights, *, cycles=True, extra=(), edits=None):
    """Pair short cycles or selected examples with a fresh evaluation without history.

    Recompute both sides of each comparison. Removing history can change
    the teacher's choice as well as which chess features are present.
    """
    from network import Network

    edits = edits or {}
    teacher = None
    controls = []
    seen = set()
    fingerprint = hashlib.sha256()
    for _, features, _, _, location in queue:
        game, name, ply = location
        specs = list(edits.get((name, ply), ()))
        if location in extra or (cycles and "resumes_recent_cycle" in features.position):
            specs.insert(0, "")
        if not specs:
            continue
        start, moves = db.execute("SELECT start,moves FROM games WHERE id=?", (game,)).fetchone()
        board = chess.Board(start)
        for move in moves.split()[:ply]:
            board.push_uci(move)
        board.clear_stack()
        for spec in specs:
            variant = board
            if spec:
                from experiment import edit_board
                from policy_probe import changes
                variant = edit_board(board, changes(board, spec))
                if not any(variant.legal_moves):
                    raise ValueError(f"No legal moves after edit {name}:{ply} {spec}")
            # Encode the edited position from scratch. A state swap in
            # policy_probe deliberately preserves the old history instead.
            key, planes, legal = policy_input(variant)
            # Never import another split's input into the training population.
            if key in seen or db.execute("SELECT 1 FROM samples WHERE input=?", (key,)).fetchone():
                continue
            seen.add(key)
            if teacher is None:
                teacher = Network(weights)
            target = label_position(teacher, variant, planes, legal)
            analysis = analyze(variant)
            choice = analysis.proof.move.uci() if analysis.proof else None
            controls.append((target, Features.from_analysis(analysis), analysis.status, choice, location))
            fingerprint.update(key.encode())
    return controls, {"positions": len(controls), "sha256": fingerprint.hexdigest()}


def ranking_locations(queue, locators, games):
    """Select training rows for the final ranking pass, including paired controls."""
    requested, games = set(locators), set(games)
    available = {location for *_, location in queue}
    missing = requested - {(name, ply) for _, name, ply in available}
    absent = games - {name for _, name, _ in available}
    if missing or absent:
        labels = sorted(absent | {f"{name}:{ply}" for name, ply in missing})
        raise ValueError(f"Not in training data: {', '.join(labels)}")
    selected = {(game, name, ply) for game, name, ply in available
                if name in games or (name, ply) in requested}
    keys = [f"{game}/{ply}\n" for game, _, ply in sorted(selected)]
    return selected, {"positions": len(selected), "games": sorted(games),
                      "sha256": digest("".join(keys).encode())}


def save_model(path, data):
    with NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as file:
        tmp = Path(file.name)
        try:
            json.dump(data, file, indent=2, allow_nan=False)
            file.write("\n")
            file.close()
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


def positive_int(string):
    value = int(string)
    if value < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return value


def locator_file(filename, *, allow_edits=False):
    """Read queue positions, optionally with a policy_probe edit per row."""
    result = []
    try:
        stream = Path(filename).open()
    except OSError as error:
        raise argparse.ArgumentTypeError(str(error)) from error
    with stream as source:
        for number, line in enumerate(source, 1):
            entry = line.partition("#")[0].strip()
            if entry:
                try:
                    if allow_edits:
                        locator, *spec = entry.split()
                        if len(spec) > 1:
                            raise argparse.ArgumentTypeError("combine simultaneous edits with commas")
                        result.append((*parse_locator(locator), spec[0] if spec else ""))
                    else:
                        result.append(parse_locator(entry))
                except argparse.ArgumentTypeError as error:
                    raise argparse.ArgumentTypeError(f"{filename}:{number}: {error}") from error
    if not result:
        raise argparse.ArgumentTypeError(f"No locators in {filename}")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", type=Path, required=True)
    sub = parser.add_subparsers(dest="command", required=True)
    gather = sub.add_parser("collect")
    gather.add_argument("--weights", type=Path)
    source = gather.add_mutually_exclusive_group(required=True)
    source.add_argument("--pgn", type=Path)
    source.add_argument("--cases", action="store_true")
    gather.add_argument("--stride", type=positive_int, default=1)
    gather.add_argument("--limit-games", type=positive_int)
    gather.add_argument("--locator", action="append", type=parse_locator, metavar="DATASET_ID:PLY",
                        help="collect exactly this queue position from --pgn (repeatable)")
    gather.add_argument("--locator-file", type=locator_file, metavar="PATH",
                        help="read additional --locator entries from a text file")
    gather.add_argument("--for-fit", action="store_true",
                        help="include the explicitly located games in this database's training split")
    fit = sub.add_parser("fit")
    fit.add_argument("model", type=Path)
    fit.add_argument("--epochs", type=positive_int, default=20)
    fit.add_argument("--prioritize-moves", action="store_true",
                     help="correct clear policy ranking errors after fitting the readout")
    fit.add_argument("--rank-file", type=locator_file, metavar="PATH",
                     help="target exact T1 choices here and include any --rank-game entries in ranking")
    fit.add_argument("--rank-game", action="append", metavar="DATASET_ID",
                     help="include all training positions from this game in move ranking (repeatable)")
    fit.add_argument("--repetition-controls", action="store_true",
                     help="also fit the move policy of repeated training boards with history cleared")
    fit.add_argument("--fen-controls", type=lambda path: locator_file(path, allow_edits=True), metavar="PATH",
                     help="fit fresh T1 policies on stackless training positions with optional piece edits")
    fit.add_argument("--weights", type=Path, help="checkpoint for history controls")
    score = sub.add_parser("evaluate")
    score.add_argument("model", type=Path)
    score.add_argument("--split", choices=("train","validation","test"), default="validation")
    score.add_argument("--largest-errors", type=positive_int, default=0)
    args = parser.parse_args()
    if args.command != "collect" and not args.db.is_file():
        parser.error("collect positions into the database first")
    weights = None
    if args.command == "fit" and (args.rank_file or args.rank_game) and not args.prioritize_moves:
        parser.error("--rank-file and --rank-game require --prioritize-moves")
    if args.command == "fit" and (args.repetition_controls or args.fen_controls):
        if not args.prioritize_moves:
            parser.error("history controls require --prioritize-moves")
        from network import WEIGHTS
        weights = args.weights or WEIGHTS
    if args.command == "collect":
        from network import WEIGHTS
        weights = args.weights or WEIGHTS
        locators = None
        requested = (args.locator or []) + (args.locator_file or [])
        if args.for_fit and not requested:
            parser.error("--for-fit requires --locator or --locator-file")
        if requested:
            if args.pgn is None or args.limit_games is not None or args.stride != 1:
                parser.error("explicit locators require --pgn and cannot be combined with --limit-games or a larger --stride")
            locators = {}
            for game, ply in requested:
                locators.setdefault(game, set()).add(ply)
    with closing(open_store(args.db, weights)) as db:
        if args.command == "collect":
            collect(db, args.pgn or DATASET / "master-games.pgn", weights,
                    args.stride, args.cases, args.limit_games, locators=locators, for_fit=args.for_fit)
            return
        version = rule_version()
        identity = db.execute("SELECT version FROM metadata WHERE id=1").fetchone()[0]
        if args.command == "fit":
            if args.model.resolve() == args.db.resolve():
                parser.error("Choose a model output distinct from the database")
            prepare(db, version, "train")
            db.execute("BEGIN")  # All epochs and provenance share the same read snapshot.
            base = baseline(db, version)
            model = Readout(**asdict(base))
            # Ranking already needs the full queue in memory. Reuse it across
            # epochs while keeping ordinary corpus fits streaming.
            queue = list(examples(db, "train", version)) if args.prioritize_moves else None
            rank_locations = None
            exact_locations = set()
            snapshot = training_snapshot(db, version)
            if args.rank_file or args.rank_game:
                try:
                    rank_locations, snapshot["ranking"] = ranking_locations(
                        queue, args.rank_file or (), args.rank_game or ())
                    if args.rank_file:
                        exact_locations, info = ranking_locations(queue, args.rank_file, ())
                        snapshot["ranking"]["exact"] = info
                except ValueError as error:
                    parser.error(str(error))
            for epoch in range(args.epochs):
                training = queue if queue is not None else examples(db, "train", version)
                for target, features, _, _, _ in training:
                    model.update(target, features, 0.3 / math.sqrt(1 + epoch), policy=queue is None)
            if args.repetition_controls or args.fen_controls:
                try:
                    requested = args.fen_controls or ()
                    selected, _ = ranking_locations(queue, [(n, p) for n, p, _ in requested], ())
                    edits = {}
                    plain = set()
                    for name, ply, spec in requested:
                        if spec:
                            edits.setdefault((name, ply), []).append(spec)
                        else:
                            plain.add((name, ply))
                    extra = {loc for loc in selected if loc[1:] in plain}
                    controls, info = repetition_controls(db, queue, weights, cycles=args.repetition_controls,
                                                         extra=extra, edits=edits)
                except ValueError as error:
                    parser.error(str(error))
                if args.fen_controls:
                    info["include_cycles"] = args.repetition_controls
                    info["locators"] = sorted({f"{n}:{p} {spec}".rstrip() for n, p, spec in requested})
                    snapshot["history_controls"] = info
                else:
                    snapshot["repetition_controls"] = info
                queue.extend(controls)
            if queue is not None:
                fit_queue_policy(model, queue, args.epochs, rank_locations=rank_locations,
                                 exact_locations=exact_locations)
            save_model(args.model, dict(schema=1, teacher=json.loads(identity), rules=version,
                                        epochs=args.epochs, prioritize_moves=args.prioritize_moves,
                                        training=snapshot,
                                        baseline=asdict(base), weights=asdict(model)))
        else:
            data = json.loads(args.model.read_text())
            if (data["schema"], data["teacher"], data["rules"]) != (1, json.loads(identity), version):
                raise ValueError("Refit for the current checkpoint, encoder and rule revision")
            prepare(db, version, args.split)
            db.execute("BEGIN")
            for name in ("baseline", "weights"):
                print(name, json.dumps(metrics(db, Readout(**data[name]), args.split, version,
                                               args.largest_errors if name == "weights" else 0)))


if __name__ == "__main__":
    main()
