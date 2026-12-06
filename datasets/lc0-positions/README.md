# LC0 games and positions

The dataset contains **155,704 unique positions**.

| Source | Positions | Full games |
| --- | ---: | ---: |
| LC0 benchmark | 34 | |
| TCEC superfinals | 7,170 | 700 |
| Master games | 113,953 | 15,287 |
| Lichess puzzles | 34,547 | |

| File | Contents |
| --- | --- |
| [positions.fen](positions.fen) | One six-field standard-chess FEN per line. |
| [positions.tsv](positions.tsv) | The same positions in the same order, with a header and source, category, sample tags, and move metadata. |
| [tcec-games.pgn](tcec-games.pgn) | Complete mainlines from selected TCEC superfinals. |
| [master-games.pgn](master-games.pgn) | Complete mainlines from six master-game collections. |
| [lc0-benchmark.uci](lc0-benchmark.uci) | Original LC0 benchmark setups as UCI commands, including the three setups with explicit move history. |
| [game-moves.csv](game-moves.csv) | Investigation queue with one row per played half-move in the master and TCEC PGNs. |

## Investigation queue

From the workspace root, use a Python environment with python-chess installed.

```sh
python lc0-interpretability/dataloader.py next 3
python lc0-interpretability/dataloader.py mark master-00001:0
```

`next` prints one tab-separated line per unchecked move, in CSV order. The fields are the locator, the recorded UCI move, and a complete UCI `position` command for the board **before** that move. Use `cut -f3` to extract the command for Lc0, then send the desired `go` command. The position command carries the played prefix and uses the PGN's starting FEN where applicable.

The locator is the PGN's `DatasetId` followed by the number of half-moves already played. Copy it into `mark` to record today's local date. Dates start empty, and reading the queue leaves them empty until you mark the moves. The queue covers the two full-game PGNs. Puzzle and benchmark position collections have their own files in the table above.

## Load a position into LC0

From the workspace root, evaluate the first position with the local CPU build.

```sh
lc0-cpu-local/release/lc0 backendbench --evaluate \
  --backend=blas --backend-opts=threads=1 \
  --weights=nets/t1-256x10-distilled-swa-2432500.pb.gz \
  --fen="$(head -n 1 datasets/lc0-positions/positions.fen)"
```

For UCI search, send `position fen <line from positions.fen>` followed by `go nodes 1000`. Wait for `bestmove` before sending another position. Each line in `lc0-benchmark.uci` can be sent directly as a `position` command.

To select just the tactics as FENs, filter the metadata by category.

```sh
awk -F '\t' '$1 == "puzzle" {print $10}' datasets/lc0-positions/positions.tsv
```

## Preserve LC0's board history

LC0's neural input has room for up to eight board snapshots, including the current position, and includes repetition indicators. The network's input format determines which earlier positions LC0 encodes. A standalone FEN carries the current board, side to move, castling rights, en passant state, and clocks. It cannot recover the actual earlier positions or their repetition counts. [LC0 neural encoder](../../lc0/src/neural/encoder.cc#L229)

For a human or TCEC position, find the row's `game_id` in `positions.tsv` and match it to the PGN's `DatasetId` tag. Convert the first `ply` half-moves of the PGN mainline to UCI coordinate notation and send the full prefix to LC0.

```text
position startpos moves e2e4 e7e5 g1f3
go nodes 1000
```

This example loads the position at ply 3. For a game with a custom starting board, use `position fen <PGN starting FEN> moves …`. The full move prefix lets LC0 reconstruct the board history and detect repetitions.

For benchmark positions, use the commands in `lc0-benchmark.uci` to preserve the moves supplied by the original benchmark. For puzzles, the `solution_uci` column starts at the solver's position. Use the original game linked in `reference` to recover the moves leading up to it, including the opponent's setup move.

## Sources and selection

- **LC0 benchmark.** The 34 built-in cases come from `lc0/src/tools/benchmark.h` at local commit `fd41ee6`. The FEN export applies each case's supplied moves. LC0 also has inline test fixtures in `lc0/src/chess/board_test.cc`.
- **Engine games.** TCEC superfinals from seasons 15, 17, 20, 24, 26, 28, and 29. [TCEC archive](https://github.com/TCEC-Chess/tcecgames/tree/main/master-archive)
- **Human games.** PGN Mentor's Carlsen, Fischer, Hou Yifan, Kasparov, Morphy, and Judit Polgár collections. [PGN Mentor downloads](https://www.pgnmentor.com/files.html)
- **Tactics.** A deterministic sample of the Lichess CC0 puzzle export, published December 2, 2026 and downloaded December 6. Selection required rating ≥ 1500 and popularity ≥ 85, then kept IDs whose four-byte BLAKE2b digest (as a big-endian integer) was divisible by 60. Each FEN is the solver's position after the setup move. `game_id` is the puzzle ID, `reference` is the original game URL, and `solution_uci` contains the full puzzle line, including replies. [Lichess puzzle database](https://database.lichess.org/#puzzles)

Game sampling uses half-move checkpoints at 16, 25, 38, 51, 64, 81, 100, and 121, plus the first qualifying positions with at most 12 and 7 pieces, the first check from ply 24 onward, positions before a promotion, and the position before the final recorded move. The recorded next move appears in `next_uci` and is a game observation. Puzzle rows have a supplied solution.

Game PGNs retain completed, parseable standard-chess games of at least 20 half-moves and omit annotations and side variations. Game deduplication uses the starting FEN and full mainline. Position deduplication uses placement, turn, castling rights, and legal en passant, ignoring the clocks. The first occurrence supplies the exported FEN and provenance.
