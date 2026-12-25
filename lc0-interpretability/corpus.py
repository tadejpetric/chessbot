"""Collect checkpoint labels, fit sparse rule weights and measure fidelity on replayed PGNs."""

import argparse
from collections import Counter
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


def collect(db, path, weights, stride, fixtures, limit, *, locators=None, for_fit=False):
    from network import Network, encode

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
                        planes = encode(board, repeat_fen=True)
                        legal = sorted(m.uci() for m in board.legal_moves)
                        key = digest(planes.tobytes() + " ".join(legal).encode())
                        if not db.execute("SELECT 1 FROM labels WHERE input=?", (key,)).fetchone():
                            if model is None:
                                model = Network(weights)
                            out = model.forward(planes)
                            logits = out.legal_logits(board)
                            probs = probabilities([logits[chess.Move.from_uci(m)] for m in legal])
                            target = Prediction(dict(zip(legal, probs, strict=True)), out.wdl.tolist(), out.moves_left)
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


def prioritize_moves(model, training_examples):
    """Keep good alternatives and correct clear ranking errors in the policy readout."""
    fitted = model.policy.copy()
    counts = Counter()
    comparisons = []
    margin = 0.15
    score = model.policy_score
    for target, features, _, _, _ in training_examples:
        peak = max(target.policy.values())
        for terms in features.moves.values():
            counts.update(terms.keys())
        good, others = [], []
        for move, prior in target.policy.items():
            terms = features.moves.get(move, {})
            group = good if peak - prior <= 0.03 else others
            # Two moves with identical features cannot be made a unique
            # first choice, even if both are close to the teacher.
            if group is good and terms in good:
                group = others
            if terms not in group:
                group.append(terms)
        preferred = features.moves.get(target.best_move)
        undecided = preferred and len(good) > 1 and score(preferred) >= max(map(score, good)) - margin
        if others or undecided:
            comparisons.append((good, others, preferred, undecided))

    # A satisfied comparison stays satisfied until a feature on one of
    # its moves changes. Track dependencies, retaining the original pass
    # order even when a correction wakes another comparison mid-pass.
    affected = {}
    for index, (good, others, _, _) in enumerate(comparisons):
        for terms in good + others:
            for name in terms:
                affected.setdefault(name, set()).add(index)
    pending = set(range(len(comparisons)))
    # Correcting a rare motif affects fewer other positions than changing
    # a shared signal such as recapture. Minimize the weighted squared
    # change, with one unit of cost per comparison using a coefficient.
    scale = {name: 1. / len(indices) for name, indices in affected.items()}

    # Chains of shared features can need many passes. Check the actual
    # ordering after a complete pass, since a later example can undo a fix.
    for iteration in range(4096):
        # The goal is ordering. Once the preferred moves have had time
        # to settle, give tight chains of shared features room to fit.
        if iteration in (512, 1024, 2048):
            margin /= 5
        changed = False
        if iteration == 128:
            pending.update(range(len(comparisons)))
        for index, (good, others, preferred, undecided) in enumerate(comparisons):
            if index not in pending:
                continue
            pending.remove(index)
            # Even if every legal reply is close, shared coefficients
            # can disturb an initially correct ranking during early passes.
            if not others and iteration >= 128:
                continue
            winner = max(good, key=score)
            # Start with the teacher's move if the fitted scores are tied
            # or a close alternative loses to a clearly worse move. Relax
            # this preference once the ordering has had time to settle.
            if iteration < 128 and undecided:
                winner = preferred
                rival = max(others + [terms for terms in good if terms != preferred], key=score)
            else:
                rival = max(others, key=score)
                if iteration < 128 and preferred and score(winner) <= score(rival):
                    winner = preferred
            shortfall = margin - (score(winner) - score(rival))
            if shortfall <= 1e-6:
                continue
            terms = winner.copy()
            for name, activation in rival.items():
                terms[name] = terms.get(name, 0.) - activation
            squared = sum(scale[name] * activation ** 2 for name, activation in terms.items())
            if not squared:
                continue
            for name, activation in terms.items():
                change = shortfall * activation * scale[name] / squared
                model.policy[name] = model.policy.get(name, 0.) + change
                if activation:
                    pending.update(affected[name])
            changed = True
        if not changed:
            break
        if iteration % 32 == 31:
            if all(max(map(score, good)) > max(map(score, others)) + 1e-6
                   for good, others, _, _ in comparisons if others):
                break
            # Try the joint projection while the fitted preferences for
            # near ties are still intact. Repeated local corrections can
            # otherwise erase a useful shared coefficient. If this choice
            # of winners fails, let the ranking loop resolve the conflicts.
            if iteration == 31 and refine_policy(model, fitted, counts, comparisons, margin):
                improve_near_ties(model, counts, comparisons, affected)
                return

    if model.policy != fitted:
        if refine_policy(model, fitted, counts, comparisons, margin=0.15):
            improve_near_ties(model, counts, comparisons, affected)


def score_difference(first, second):
    """Canonical linear comparison, independent of evidence the moves share."""
    diff = first.copy()
    for name, value in second.items():
        diff[name] = diff.get(name, 0.) - value
    return tuple(sorted((name, value) for name, value in diff.items() if value))


def improve_near_ties(model, counts, comparisons, affected):
    """Prefer T1's exact choice when it preserves every other winner.

    Start from an already verified ordering. Try one close alternative at
    a time, rechecking only comparisons touched by the proposed changes.
    Roll the trial back if it cannot preserve the other choices quickly.
    """
    score = model.policy_score
    weights = model.policy
    winners = [max(good, key=score) for good, *_ in comparisons]
    for index, (_, others, preferred, _) in enumerate(comparisons):
        if not preferred or preferred == winners[index] or preferred in others:
            continue
        pending = {index}
        saved = weights.copy()
        for _ in range(32):
            if not pending:
                break
            for i in sorted(pending):
                pending.remove(i)
                good, rivals, _, _ = comparisons[i]
                winner = preferred if i == index else winners[i]
                rival = max((x for x in good + rivals if x != winner), key=score, default=None)
                if rival is None:
                    continue
                gap = score(winner) - score(rival)
                if gap > 1e-6:
                    continue
                diff = score_difference(winner, rival)
                squared = sum(value * value / counts[name] for name, value in diff)
                if not squared:
                    pending.add(i)
                    continue
                step = (0.03 - gap) / squared
                for name, value in diff:
                    weights[name] = weights.get(name, 0.) + step * value / counts[name]
                    pending.update(affected[name])
        if pending:
            weights.clear()
            weights.update(saved)
        else:
            winners[index] = preferred


def policy_orderings(model, comparisons, margin):
    """Resolve directly conflicting rankings before projecting the readout.

    Two boards can compare the same pair of ideas even when they share no
    moves. Give a clear T1 choice precedence over a preference within a
    near tie. Otherwise the projection can spend every pass enforcing both
    signs of the same inequality.
    """
    ordered = {}
    for good, others, preferred, _ in sorted(comparisons, key=lambda row: len(row[0])):
        candidates = sorted(good, key=model.policy_score, reverse=True)
        if preferred and model.policy_score(preferred) >= model.policy_score(candidates[0]) - margin:
            candidates.remove(preferred)
            candidates.insert(0, preferred)
        for winner in candidates:
            if winner in others:
                continue
            differences = [score_difference(winner, rival) for rival in others + good if rival != winner]
            if any(tuple((name, -value) for name, value in diff) in ordered for diff in differences):
                continue
            ordered.update(dict.fromkeys(differences))
            break
    return ordered


def refine_policy(model, fitted, counts, comparisons, margin):
    """Retract unnecessary ranking corrections while retaining the chosen moves.

    Once an acceptable winner has been found, the comparisons against
    individual rivals are linear inequalities. Use Hildreth's projection
    algorithm on them. Each multiplier tracks how much of a correction
    remains necessary after other rules have changed. The squared distance
    from the initial fit charges once per move using each coefficient.
    """
    constraints = {}
    for diff in policy_orderings(model, comparisons, margin):
        terms = tuple((name, value, value / counts[name]) for name, value in diff)
        constraints[terms] = sum(value * step for _, value, step in terms)
    if not constraints:
        return False
    weights = fitted.copy()
    multipliers = dict.fromkeys(constraints, 0.)
    active = list(constraints)
    for iteration in range(4096):
        if iteration == 256:
            margin /= 5
        for terms in active:
            shortfall = margin
            for name, value, _ in terms:
                shortfall -= weights.get(name, 0.) * value
            previous = multipliers[terms]
            if shortfall <= 1e-8 and previous == 0.:
                continue
            correction = max(-previous, shortfall / constraints[terms])
            multipliers[terms] += correction
            for name, _, step in terms:
                weights[name] = weights.get(name, 0.) + correction * step

        if iteration % 16:
            continue
        active = []
        ordered = True
        for terms in constraints:
            gap = sum(weights.get(name, 0.) * value for name, value, _ in terms)
            if gap < margin or multipliers[terms]:
                active.append(terms)
            if gap <= 1e-6:
                ordered = False
        # A first sweep may already produce the right order but leave
        # stale multipliers on constraints made slack later in the sweep.
        if ordered and iteration:
            break

    # Competing near ties can make the preferred inequalities incompatible.
    # Only use a refinement that still beats every unacceptable alternative.
    def score(terms):
        return sum(weights.get(name, 0.) * value for name, value in terms.items())

    for good, others, _, _ in comparisons:
        scores = list(map(score, good))
        best = max(scores)
        if scores.count(best) > 1 or (others and best <= max(map(score, others)) + 1e-6):
            return False
    model.policy = weights
    return True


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


def locator_file(filename):
    """Read explicit queue positions, one DatasetId:ply per line."""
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
    score = sub.add_parser("evaluate")
    score.add_argument("model", type=Path)
    score.add_argument("--split", choices=("train","validation","test"), default="validation")
    score.add_argument("--largest-errors", type=positive_int, default=0)
    args = parser.parse_args()
    if args.command != "collect" and not args.db.is_file():
        parser.error("collect positions into the database first")
    weights = None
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
            for epoch in range(args.epochs):
                training = queue if queue is not None else examples(db, "train", version)
                for target, features, _, _, _ in training:
                    model.update(target, features, 0.3 / math.sqrt(1 + epoch))
            if queue is not None:
                prioritize_moves(model, queue)
            save_model(args.model, dict(schema=1, teacher=json.loads(identity), rules=version,
                                        epochs=args.epochs, prioritize_moves=args.prioritize_moves,
                                        training=training_snapshot(db, version),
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
