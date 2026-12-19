"""List unchecked game moves and record which ones have been investigated."""

import argparse
import csv
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

import chess
import chess.pgn


DATASET = Path(__file__).resolve().parents[1] / "datasets" / "lc0-positions"
QUEUE = DATASET / "game-moves.csv"
PGNS = ("master-games.pgn", "tcec-games.pgn")
COLUMNS = ("filename", "move", "locator", "last_checked_date")


def build():
    """Create the initial queue and refuse to replace an existing one."""
    with NamedTemporaryFile(mode="w", newline="", dir=DATASET) as output:
        writer = csv.writer(output, lineterminator="\n")
        writer.writerow(COLUMNS)
        for filename in PGNS:
            with (DATASET / filename).open(encoding="utf-8-sig") as source:
                while (game := chess.pgn.read_game(source)) is not None:
                    game_id = game.headers["DatasetId"]
                    if game.errors:
                        raise ValueError(f"Invalid PGN for {game_id}")
                    writer.writerows((filename, move.uci(), f"{game_id}:{ply}", "")
                                     for ply, move in enumerate(game.mainline_moves()))
        output.flush()
        Path(output.name).chmod(0o644)
        QUEUE.hardlink_to(output.name)


def parse_locator(string):
    game, _, ply = string.rpartition(":")
    if not game or not ply.isascii() or not ply.isdecimal():
        raise argparse.ArgumentTypeError("expected DatasetId:ply with a nonnegative ply")
    return game, int(ply)


def load_games(wanted):
    """Fill filename -> game ID -> (starting FEN, UCI moves) in one scan per PGN."""
    for filename, games in wanted.items():
        missing = set(games)
        with (DATASET / filename).open(encoding="utf-8-sig") as source:
            while missing:
                offset = source.tell()
                headers = chess.pgn.read_headers(source)
                if headers is None:
                    raise ValueError(f"Missing games in {filename}: {', '.join(sorted(missing))}")
                game_id = headers.get("DatasetId")
                if game_id in missing:
                    source.seek(offset)
                    game = chess.pgn.read_game(source)
                    if game.errors:
                        raise ValueError(f"Invalid PGN for {game_id}")
                    start = game.board().fen(en_passant="fen")
                    moves = [move.uci() for move in game.mainline_moves()]
                    games[game_id] = start, moves
                    missing.remove(game_id)


def replay(locator):
    """Reconstruct the position before the played move, retaining its history."""
    game_id, ply = parse_locator(locator)
    filename = game_id.partition("-")[0] + "-games.pgn"
    if filename not in PGNS:
        raise ValueError(f"Unknown dataset for {game_id}")
    games = {game_id: None}
    load_games({filename: games})
    start, moves = games[game_id]
    if ply >= len(moves):
        raise ValueError(f"No played move at {locator}")
    board = chess.Board(start)
    for move in moves[:ply]:
        board.push_uci(move)
    return board


def positions(rows):
    wanted = {}
    for row in rows:
        game_id, _ = row["locator"].split(":")
        wanted.setdefault(row["filename"], {})[game_id] = None

    load_games(wanted)

    for row in rows:
        game_id, ply = row["locator"].split(":")
        ply = int(ply)
        start, moves = wanted[row["filename"]][game_id]
        if not 0 <= ply < len(moves) or moves[ply] != row["move"]:
            raise ValueError(f"Queue and PGN disagree at {row['locator']}")
        setup = "startpos" if start == chess.STARTING_FEN else f"fen {start}"
        prefix = " moves " + " ".join(moves[:ply]) if ply else ""
        yield f"{row['locator']}\t{row['move']}\tposition {setup}{prefix}"


def next_moves(count):
    rows = []
    with QUEUE.open(newline="") as source:
        for row in csv.DictReader(source):
            if not row["last_checked_date"]:
                rows.append(row)
                if len(rows) == count:
                    break
    for line in positions(rows):
        print(line)


def mark(locators):
    import fcntl

    remaining = set(locators)
    # Lock across the read and replacement so concurrent agents keep each other's updates.
    with QUEUE.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        checked_at = datetime.now().isoformat(timespec="seconds")
        with NamedTemporaryFile(mode="w", newline="", dir=DATASET, delete=False) as output:
            temporary = Path(output.name)
            try:
                writer = csv.DictWriter(output, COLUMNS, lineterminator="\n")
                writer.writeheader()
                with QUEUE.open(newline="") as source:
                    for row in csv.DictReader(source):
                        locator = row["locator"]
                        if locator in remaining:
                            row["last_checked_date"] = checked_at
                            remaining.remove(locator)
                        writer.writerow(row)
                if remaining:
                    raise ValueError(f"Unknown locators: {', '.join(sorted(remaining))}")
                output.close()
                temporary.chmod(QUEUE.stat().st_mode & 0o777)
                temporary.replace(QUEUE)
            finally:
                temporary.unlink(missing_ok=True)
    for locator in dict.fromkeys(locators):
        print(f"{locator}\t{checked_at}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("build", help="create the CSV from both PGNs")
    get = commands.add_parser("next", help="print unchecked rows as LOCATOR, UCI MOVE, UCI POSITION (tab-separated)")
    get.add_argument("count", type=int, nargs="?", default=1)
    check = commands.add_parser("mark", help="record the local check time for one or more LOCATORs")
    check.add_argument("locator", nargs="+")
    args = parser.parse_args()
    try:
        if args.command == "build":
            build()
        elif args.command == "next":
            if args.count < 1:
                parser.error("count must be positive")
            next_moves(args.count)
        else:
            mark(args.locator)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
