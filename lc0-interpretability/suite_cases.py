"""Positions and pre-specified edits for the second round of LC0 experiments."""

import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import chess
import chess.pgn

DATASET = Path(__file__).resolve().parents[1] / "datasets/lc0-positions"


@dataclass(frozen=True)
class Edit:
    label: str
    source: str
    destination: str


@dataclass(frozen=True)
class Edge:
    block: int
    head: int
    source: str
    destination: str


@dataclass(frozen=True)
class Case:
    slug: str
    game_id: str
    ply: int
    target: str
    rival: str
    rule: str | None
    edits: tuple[Edit, ...]
    probe_senders: tuple[str, ...]
    probe_receivers: tuple[str, ...]
    followups: tuple[tuple[str, ...], ...] = ()
    attention_chain: tuple[Edge, Edge] | None = None
    all_target_replies: bool = False
    expect_target_policy: bool = False


CASES = (
    Case(
        "back_rank", "master-02577", 72, "Qc8#", "Rxh5", "back_rank_mate",
        (Edit("remove_h7_guard", "e4", "f3"), Edit("retain_h7_guard", "e4", "d3")),
        ("e4", "f3", "h7", "g8"), ("f5", "c8", "g8"),
        (("Qc8#",), ("Rxh5",)),
        expect_target_policy=True,
    ),
    Case(
        "royal_fork", "master-11509", 38, "Nd6+", "Rd1", "royal_knight_fork",
        (Edit("move_queen_out_of_fork", "b7", "c7"),
         Edit("allow_bishop_to_capture_fork", "d8", "e7"),
         Edit("retain_fork", "h7", "h6")),
        ("b7", "c7", "e8", "d6"), ("d6", "c4", "e8"),
        (("Nd6+",), ("Nd6+", "Kf8"), ("Nd6+", "Ke7"), ("Nd6+", "Kd7")),
        expect_target_policy=True,
    ),
    Case(
        "absolute_pin", "master-08502", 38, "Rxf6", "Rxg7+", "capture_against_pin",
        (Edit("unpin_the_queen", "g8", "h8"),
         Edit("move_pinner_along_file", "g3", "g4"),
         Edit("retain_the_pin", "a5", "a4")),
        ("g8", "h8", "g7", "g3"), ("f6", "g7", "f1"),
        (("Rxf6",), ("Rxf6", "Qxg3"), ("Rxg7+",)),
        expect_target_policy=True,
    ),
    Case(
        "only_evasion", "master-02922", 53, "Ng6", "Kh8", "avoid_mate_in_one",
        (Edit("remove_mate_support", "h6", "f4"), Edit("retain_mate_support", "b6", "a6")),
        ("h6", "f4", "g7", "g3"), ("g6", "h8", "g8"),
        (("Ng6",), ("Kh8",), ("Kh8", "Qg7#")),
        expect_target_policy=True,
    ),
    Case(
        "quiet_threat", "master-10687", 84, "Qg4", "Qe8+", "quiet_mate_threat",
        (Edit("remove_g7_guard", "f6", "f5"),
         Edit("block_the_queen_file", "d7", "g8"),
         Edit("retain_g7_guard", "a2", "a3")),
        ("f6", "f5", "g7", "h8"), ("g4", "e4", "g7"),
        (("Qg4",), ("Qg4", "Kh7"), ("Qe8+",)),
        attention_chain=(Edge(5, 0, "f6", "g7"), Edge(10, 1, "g7", "g4")),
        all_target_replies=True,
        expect_target_policy=True,
    ),
    Case(
        "rook_sacrifice", "master-00274", 75, "Rc1+", "Qa1+", "checking_sacrifice",
        (Edit("move_the_rear_rook", "c7", "d7"),
         Edit("block_the_rear_rook", "d5", "c5"),
         Edit("retain_the_battery", "g5", "g4")),
        ("c7", "d7", "c5", "e3"), ("c2", "c1", "g1"),
        (("Rc1+",), ("Rc1+", "Bxc1"), ("Qa1+",)),
        expect_target_policy=True,
    ),
)


def load_boards(cases=CASES, *, dataset=DATASET, pgn="master-games.pgn"):
    """Retrieve actual game prefixes and check their FEN and move against the TSV."""
    cases = tuple(cases)
    if len({case.slug for case in cases}) != len(cases):
        raise ValueError("Case slugs must be unique")
    requested = defaultdict(list)
    for case in cases:
        requested[case.game_id, case.ply].append(case)
    with (dataset / "positions.tsv").open() as file:
        rows = {
            (row["game_id"], int(row["ply"])): row
            for row in csv.DictReader(file, delimiter="\t")
            if row["game_id"] and row["ply"] and (row["game_id"], int(row["ply"])) in requested
        }
    if rows.keys() != requested.keys():
        raise ValueError(f"Dataset rows missing: {requested.keys() - rows.keys()}")

    pending = defaultdict(dict)
    for game_id, ply in requested:
        pending[game_id][ply] = requested[game_id, ply]
    boards, headers = {}, {}
    with (dataset / pgn).open() as file:
        while pending:
            start = file.tell()
            header = chess.pgn.read_headers(file)
            if header is None:
                raise ValueError(f"Games missing from PGN: {list(pending)}")
            game_id = header.get("DatasetId")
            if game_id not in pending:
                continue
            checkpoints = pending.pop(game_id)
            file.seek(start)
            game = chess.pgn.read_game(file)
            board = game.board()
            for ply, move in enumerate(game.mainline_moves(), start=1):
                if ply - 1 in checkpoints:
                    specs = checkpoints.pop(ply - 1)
                    row = rows[game_id, ply - 1]
                    if board.fen() != row["fen"] or move.uci() != row["next_uci"]:
                        raise ValueError(f"PGN and TSV disagree for {game_id} at ply {ply - 1}")
                    for case in specs:
                        boards[case.slug], headers[case.slug] = board.copy(), dict(header)
                    if not checkpoints:
                        break
                board.push(move)
            if checkpoints:
                raise ValueError(f"Missing plies in {game_id}: {list(checkpoints)}")
    return boards, headers
