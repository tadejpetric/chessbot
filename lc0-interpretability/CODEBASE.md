# Working in the Lc0 interpretability codebase

Use `rules.analyze(board)` for all matching evidence, `reasoning.choose_move(board)` for a score-free move, and a fitted `Readout` for predictions over all legal moves. All three consume the same chess logic. [Architecture](ARCHITECTURE.md)

## Local Git

The workspace uses `.git-local` for repository metadata because its standard `.git` path is mounted read-only. Run Git commands from the workspace root with `git --git-dir=.git-local`. Commit verified batches on `master`, for example after investigating a full game. The queue CSV is tracked with the rules and readouts so the recorded checks are included in those commits.

## Add a strategy

### Replay a position

Use the locator from `python dataloader.py next`. The ply counts played moves from the PGN's starting board. Inspect the root policy, WDL, rivals and plausible replies. Keep the locator, checkpoint, and a control that changes the proposed chess relation in the research notes. [Case specifications](suite_cases.py) · [Probe workflow](NETWORK-INTERPRETATION.md)

```sh
python reasoning.py --locator master-00001:2 --model results/queue-readout.json
python reasoning.py --locator master-00001:2 --evidence
```

The second command works during development, even after edits invalidate the fitted weights. It lists all matching features, bindings and witness lines. Search for a feature ID with `rg -F flank_pawn_contests_center rules`. One function can emit several IDs.

### Write the rule

Choose a nearby motif in [opening](rules/opening/), [material](rules/material/), [defense](rules/defense/), [flank](rules/flank/), [mates](rules/mates.py) or [endgame](rules/endgame.py). A new Python module in any of these packages is discovered on import. Include an `__init__.py` in a new subpackage. Decorate each rule in its own module. Leave helpers undecorated. No central list or predictor edits are needed.

Here is the existing [knight capture with tempo](rules/material/knight_captures.py) pattern in a shortened form. The selector supplies only legal knight moves onto enemy pawns. A rule can check further relations, follow replies, or compare alternatives in ordinary Python.

```python
import chess

from ..core import Explanation
from ..queries import moves_by
from ..registry import rule


@rule(moves=moves_by(chess.KNIGHT, target=chess.PAWN))
def knight_takes_pawn_with_tempo_against_rook(context, moves):
    board = context.board
    rooks = board.pieces_mask(chess.ROOK, not board.turn)
    for move in moves:
        attacked = chess.BB_KNIGHT_ATTACKS[move.to_square] & rooks
        if attacked and not context.captures_on_landing(move):
            yield Explanation(
                move, "knight_takes_pawn_with_tempo_against_rook",
                ("The knight wins a pawn and attacks a rook.",),
                bindings=(("knight", move.to_square), ("opposing_rook", chess.lsb(attacked))),
                lines=((move,),),
            )
```

| Declaration | Function arguments | When it runs |
|---|---|---|
| `@rule()` | `context` | Every position, including those with no legal moves |
| `@rule(when=in_check)` | `context` | The shared query returns a truthy value |
| `@rule(moves=moves_by(chess.BISHOP, check=True))` | `context, moves` | At least one move passes the selector |

- Reuse [queries](rules/queries.py) for common relations. A custom move query takes a context and returns a tuple. `moves_by` accepts a moving piece type, source and destination bitboards, capture and check flags, and an enemy destination piece type. En passant passes `capture=True` and lands on an empty square. `captures_on_landing` checks only replies onto the destination.
- A stable feature ID connects evidence, coefficients and experiments. Bind roles dynamically and keep dataset identities in fixtures. Emit partial facts and evidence against alternatives even when a proof fails. Use `move=None` for a position feature and a separate ID for a numeric magnitude. Reserve proof strengths for verified consequences. Every witness line must be legal from the root, including lines starting with a rival move.
- Share repeated work through `context.query(function, *hashable_args)`. Materialize reusable results such as tuples before caching. Treat cached objects and boards as read-only. `context.child(move)` preserves history. Use `geometry.play` for stackless tactical lines.

### Test and refit

Run a single rule in isolation with `analyze(board, rules=(my_rule,))`. Test its registration and a control against the full registry with [QueueCase](tests/queue_case.py). This example moves the defending knight off f6 and checks that the feature disappears. The helper also replays witnesses. For a symmetric motif, test the mirrored board as well.

```python
import chess

from dataloader import replay
from tests.queue_case import QueueCase


class CenterTests(QueueCase):
    def test_defender(self):
        self.assertFeature(replay("master-00001:2"), "c2c4", "flank_pawn_contests_center",
                           {chess.F6: None, chess.H6: "n"})
```

Save new tests under `tests/test_*.py`. Run `python -m unittest tests.test_workflow` for the working example. For a sequence of fitted choices use [assertQueueLine](tests/test_brameld.py). It follows the moves actually played, even when the predicted moves differ.

Any Python change under `rules/` or to `predictor.py` changes the model revision. [Refit both readouts](#evaluate-games) and run `python -m unittest discover`. Teacher labels survive rule changes. Check validation results on separate games and use a matched intervention to investigate the network mechanism.

| Existing family | Source | Evidence |
|---|---|---|
| Rook capture opening a bishop check | [rook_bishop.py](rules/rook_bishop.py) | [Morphy study](README.md) |
| Immediate mate, quiet threat and checking sacrifice | [mates.py](rules/mates.py) | [Suite](SUITE.md) |
| Check evasions and refutations | [check_evasions.py](rules/defense/check_evasions.py) | [Suite](SUITE.md) |
| Royal fork and pinned recapturers | [proofs.py](rules/material/proofs.py) | [Suite](SUITE.md) |
| Supported central pawn advance that frees a bishop | [center_advances.py](rules/opening/center_advances.py) | [First queue sample](#first-queue-sample) |
| Flank pawn contests an opposing central advance | [center_breaks.py](rules/opening/center_breaks.py) | [After 1.d4 Nf6](#after-1d4-nf6) |
| Flank pawn challenges an occupied center | [center_breaks.py](rules/opening/center_breaks.py) | [After the central pawns meet](#after-the-central-pawns-meet) |
| Pawn reinforces an attacked center | [center_support.py](rules/opening/center_support.py) | [Reinforcing d5 and attacking the bishop](#reinforcing-d5-and-attacking-the-bishop) |
| Knight covers a bishop retreat | [bishop_retreats.py](rules/material/bishop_retreats.py) | [Reinforcing d5 and attacking the bishop](#reinforcing-d5-and-attacking-the-bishop) |
| Bishop exchange, safe capture, development, and castling | [material](rules/material/) · [opening](rules/opening/) | [Bishop exchange and castling](#bishop-exchange-and-castling) |
| Fianchetto, central pawn break, and rook deployment | [opening](rules/opening/) · [mates.py](rules/mates.py) | [After both sides castle](#after-both-sides-castle) |
| Relative pin and the central pawn exchange | [material](rules/material/) · [opening](rules/opening/) | [The center opens](#the-center-opens) |
| Recapture geometry, queen retreats, and rook exchanges | [material](rules/material/) · [opening](rules/opening/) | [Exchanges on the d-file](#exchanges-on-the-d-file) |
| Restricting a knight and trading the last bishops | [opening](rules/opening/) · [material](rules/material/) | [The final exchanges](#the-final-exchanges) |
| King activity in the minor-piece endgame | [endgame.py](rules/endgame.py) | [King activity](#king-activity) |
| Central pawn contact and pawn attacks on knights | [opening](rules/opening/) | [Carlsen–Brameld opening](#carlsenbrameld-opening) |
| Bishop pins, pawn-supported development, and bishop retreats | [opening](rules/opening/) · [material](rules/material/) | [Carlsen–Brameld development](#carlsenbrameld-development) |
| Central reinforcement and queenside pawn expansion | [opening](rules/opening/) · [flank](rules/flank/) · [material](rules/material/) | [Carlsen–Brameld queenside play](#carlsenbrameld-queenside-play) |

## First queue sample

Python priors in each queue report come from the fit at the time of that check. Subsequent fits can change those priors.

`dataloader.py next` returned `master-00001:0`, the starting position. The game move is `d2d4`. Native LC0 `policyhead` and the instrumented T1 forward pass independently ranked it first. The T1 policy assigned 23.78% to `d4` and 19.58% to `Nf3`. The seven-case Python readout assigned 5% to every legal move.

The board interventions replaced only current piece planes. The primary comparison uses the raw logit difference for `d4` and `e4`. Both moves remain legal in these edits.

| Edit | LC0 first choice | `d4` logit | `e4` logit | Margin |
|---|---|---:|---:|---:|
| Clean | d4 | 1.584 | 0.722 | +0.862 |
| Replace the d1 queen with a rook | d4 | 1.329 | 0.273 | +1.056 |
| Replace the d1 queen with a bishop | e4 | 0.497 | 0.952 | −0.455 |
| Remove the c1 bishop | e4 | 0.622 | 0.852 | −0.230 |
| Remove the f1 bishop | d4 | 0.877 | −0.151 | +1.028 |

Swapping the d1 token after block 1 from the bishop replacement into the clean run moved the margin from +0.862 to −0.183. The reciprocal swap restored the edited margin from −0.455 to +0.872. Swapping the final d4 token from the c1-removal run reduced the clean margin to +0.154. The reciprocal swap raised the removal margin from −0.230 to +0.545. The f1-removal control also affected the final d4 token, taking the clean margin to +0.281, although its full board edit increased the margin. Individual attention-message swaps from the edited d1 and c1 tokens had maximum absolute effects of 0.062 and 0.016 on the clean margin across the tested receivers. The token swaps localize effects of the edits on this board. A circuit that implements both chess conditions across positions remains unverified.

The Python rule recognizes a legal two-square pawn advance into the center that opens a friendly bishop diagonal and lands under rook or queen support from the back rank. Those conditions hold for `d4` on the clean board and in the rook control. The queue readout gives the rule a coefficient of +0.404 from a fit on this root and the seven earlier case positions. It ranks `d4` first at 7.31%, leaving the other 19 legal moves tied at 4.88%. The board edits probe the rule's prerequisites. Separate rules would be needed to rank the alternatives on the edited boards.

The dataloader recorded the check on 2026-12-06.

Run the prediction from this directory.

```sh
python reasoning.py --model results/queue-readout.json \
  --fen 'rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1'
```

## After 1.d4

On `master-00001:1`, both the queue readout and native LC0 `policyhead` selected `1...d5`. The T1 policy assigned 43.46% to `d5` and 37.77% to the game move `Nf6`. The existing rule matched the supported pawn advance. T1 still ranked `d5` first with the c8 bishop removed or the d8 queen replaced by a bishop. The two conditions from the earlier investigation therefore did not control the outcome of those edits. This sample required no rule change and was left out of the fit.

## After 1.d4 Nf6

On `master-00001:2`, the prior readout tied all legal moves. Native `policyhead` and the instrumented T1 both chose `c4`, which the T1 policy gave 34.53% against 20.91% for the game move `Nf3`. The encoder used the actual two-ply history. The interventions changed the current piece planes.

| Edit | T1 first choice | `c4` minus `Nf3` logit |
|---|---|---:|
| Clean | c4 | +0.502 |
| Remove the d7 pawn | Nf3 | −0.900 |
| Advance the d7 pawn to d6 | Nf3 | −2.310 |
| Remove the h7 pawn | c4 | +0.302 |
| Move the f6 knight to h6 | e4 | −1.957 |
| Move the f6 knight to b6 | e4 | −0.971 |
| Move the d4 pawn to d3 | e4 | +1.548 |

The last row shows why the margin and the winner both matter. The d3 pawn enables `dxe4` after `e4 Nxe4`, and the T1 logit for `e4` rises from −2.144 to +1.817, ahead of `c4` at +1.763.

Replacing the clean d7 token after block 1 with the pawn-removal donor moved the margin to −0.735. The reciprocal swap restored it to +0.498. Swapping the final c4 token from the same donor moved the clean margin to −0.732 and the reciprocal swap restored the edited margin to +0.332. The h6-knight edit moved the margin to −1.957, and its final c4 token alone moved the clean margin to −2.023. The reciprocal c4 swap in that edit restored the `c4`–`Nf3` margin to +0.840. These probes locate effects of the two edits on the move score for this position.

The Python rule recognizes a legal flank pawn advance that contests an opposing central pawn's two-square advance when the adjacent central advance would allow an immediate knight capture without a legal recapture. The resulting readout ranks `c4` first at 6.77%. The remaining moves tie at 3.45%. The controls test the rule's prerequisites. The rule does not supply a separate preference for `Nf3` or `e4` when it drops out.

The dataloader recorded both checks on 2026-12-06.

## After the central pawns meet

On `master-00001:3`, Python and native LC0 both chose `d5`. The T1 policy assigned 45.75% to `d5` and 20.16% to `c6`. At plies 4 through 6, the previous Python readout tied all moves, and native LC0 and NumPy chose a flank advance on each board.

| Ply | LC0 first choice | T1 prior | Runner-up | Clean margin | Opposing b-pawn attacks landing | Opposing b-pawn one rank farther back |
|---|---|---:|---|---:|---:|---:|
| 4 | c4 | 42.82% | Bf4 | +0.720 | −4.983 | +1.669 |
| 5 | c5 | 44.07% | e6 | +1.199 | −2.981 | +1.984 |
| 6 | c4 | 54.10% | Bd3 | +1.549 | −0.830 | +0.808 |

The margin compares the clean first choice and runner-up under each edit. The pawn attack edit moved b7→b5 or b2→b4. The control moved the same pawn one rank less. The attack edit displaced the flank advance as first choice on all three boards. The control preserved the pairwise preference, although other moves could take first place.

The first-block token at the attacking pawn's destination was enough to reverse the clean margin on every root. The margins after those swaps were −2.650, −3.627, and −1.217. Swapping the clean token back into the edited run restored positive margins of +2.579, +0.798, and +1.846. Final c4 or c5 token swaps also reversed the clean margin on all three roots. These interventions trace where the board edit influences the target score.

The alternative central advance mattered. Reinstating the friendly d-pawn on its starting square at plies 4, 5, and 6 made its two-square advance the T1 first choice. Moving Black's d-pawn up to d5 at ply 3, with Black still to move, made `c5` the first choice and raised its raw logit from −1.892 to +1.963. Removing only the opposing central pawn produced mixed effects across the three boards, so the probes support a position-dependent preference.

The rule matches a two-square flank advance that attacks an opposing central piece when a two-square advance on that central file is unavailable. It checks legal pawn captures, including en passant, and abstains if a pawn outside the center can immediately take the advancing pawn. It ranks the flank advance first at plies 4 through 6 while the readout still ranks `d5` first at plies 1 and 3. Other policy preferences remain unresolved. The dataloader recorded checks for plies 3 through 6 on 2026-12-06.

## Reinforcing d5 and attacking the bishop

| Ply | Native policyhead and T1 first choice | T1 prior | Prior Python choice | Updated Python prior for the LC0 move |
|---|---|---:|---|---:|
| 7 | ...c6 | 46.38% | ...c5 | 39.38% |
| 8 | Nh4 | 40.20% | tie | 14.35% |
| 9 | ...e6 | 87.94% | tie | 37.31% |
| 10 | Nh4 | 50.57% | tie | 12.88% |

On ply 7, `...c6` and `...e6` both allow a pawn recapture after `cxd5`. T1 favored `...c6` by only +0.009 logits. Moving White's knight from f3 back to g1 changed that margin to −1.474. Copying just the resulting final c6 token into the clean run moved the margin to −1.682. The reciprocal swap restored it to +0.013. Moving Black's f5 bishop back to c8 gave a margin of −2.499. The rule recognizes the two legal recaptures, plus a separate preference for preserving a backward bishop diagonal when the opponent can attack the bishop with a knight. This preference gives the right ordering on the root, but the fitted gap is wider than T1's. The updated readout gives `...e6` 20.72% here, compared with T1's 45.96%.

On ply 9, `...c6` has already been played and the same rule recognizes `...e6 cxd5 exd5`. Moving d5 back to d6 lowered the `...e6` logit from 2.668 to 0.795 and made `...g6` first. The resulting final e6 token lowered the clean `...e6` logit to −0.240. Restoring the clean e6 token raised it to 2.819 in the edited run. Removing or shifting the c4 pawn also reduced the raw `...e6` logit, although `...e6` stayed first under those edits.

On plies 8 and 10, the knight attacks the bishop on f5 after `Nh4` and still attacks it after `...Bg6`. The branch `Nxg6 hxg6` shows how the trade can draw an edge pawn onto an inner file. Moving the bishop to g4 or the h7 pawn to h6 displaced `Nh4` as first choice at both plies. Removing the h7 pawn changed the `Nh4` margin from +1.165 to −2.419 against `Nc3`, and from +1.451 to −3.786 against `h3`. Replacing only the h7 token after block 1 moved the clean margins to −2.226 and −3.440, and the reciprocal swaps restored them to +0.915 and +1.402. The rule verifies the exchange as a legal branch. Other retreats can survive, and Black can have other recaptures. These probes support square-specific contributions to the preference. The full continuation inside the weights remains unverified.

The dataloader recorded checks for plies 7 through 10 on 2026-12-06.

## Bishop exchange and castling

| Ply | Native policyhead and T1 first choice | T1 prior | Updated Python prior |
|---|---|---:|---:|
| 11 | ...Bg6 | 71.84% | 10.53% |
| 12 | Qxd3 | 92.18% | 32.97% |
| 13 | ...Bb4 | 18.84% | 6.93% |
| 14 | O-O | 43.48% | 19.65% |
| 15 | ...Bb4 | 27.72% | 6.74% |
| 16 | O-O | 42.51% | 19.27% |
| 17 | ...O-O | 41.82% | 18.91% |

At ply 11, `...Bg6` preserves two legal pawn recaptures after `Bxg6`, while `...Bxd3` allows `Qxd3`. Advancing the h7 pawn to h6 changed the T1 `Bg6`–`Bxd3` margin from +2.046 to −5.653. Removing f7 or the white queen also reversed the margin, to −3.623 and −3.491. The a7→a6 control preserved the preference. Swapping the h7 token after block 1 moved the clean margin to −3.802, and the reciprocal swap restored it to +2.342. The Python rule verifies the two pawn recaptures and the alternative queen recapture.

At ply 12, T1 chose `Qxd3` with the game history and with FEN-only history fill. Moving the black knight from f6 to e5 enabled `...Nxd3+` and changed the `Qxd3`–`cxd5` margin from +5.730 to −2.174. Moving the same knight to h5 preserved the preference at +5.119. Swapping the e5 token after block 1 moved the clean margin to −1.161, and the reciprocal swap restored it to +4.661. Removing the bishop led to the quiet `Qd3` at a lower logit. The new capture rule recognizes an immediate gain of a piece with no legal recapture on its square.

At plies 13 and 15, `...Bb4` develops the bishop against the c3 knight, which attacks d5. Moving d5 back to d6 lowered the `Bb4` logit from 0.984 to −1.719 and from 1.287 to 0.563. On both boards T1 then chose the pawn advance to d5. Removing the c3 knight also displaced `Bb4`. Swapping the final b4 token from that edit into the clean run reversed the clean margin against the original runner-up at both plies. Moving the king off the pin line alone left `Bb4` first on both boards. The Python rule uses pressure on the knight that attacks the central pawn and records the pin when present.

At plies 14, 16, and 17, removing the h-pawn displaced castling as the first choice, while removing the a-pawn preserved it. Moving the h-pawn forward one rank also preserved it. The h-pawn removal changed the castling logit from 1.693 to 0.870, from 1.590 to 0.208, and from 1.774 to −1.458. Swapping the final castling destination token in LC0's king-to-rook indexing into the clean run changed those logits to 0.784, −0.038, and −1.023. The reciprocal substitutions recovered 1.858, 1.767, and 1.675. The Python rule checks that castling is legal and that friendly pawns on the destination king's file and both neighboring files are within the first two pawn ranks.

The readout matches the top move on all seven roots. Its priors for the selected moves remain below the T1 priors shown here. The dataloader recorded checks for plies 11 through 17 on 2026-12-06.

## After both sides castle

| Ply | Native policyhead and T1 first choice | T1 prior | Updated Python prior |
|---|---|---:|---:|
| 18 | Bb2 | 39.16% | 35.75% |
| 19 | ...Re8 | 25.91% | 13.39% |
| 20 | e4 | 50.18% | 27.58% |
| 21 | ...Rfd8 | 16.45% | 23.03% |
| 22 | e4 | 49.80% | 31.58% |

On ply 18, removing b3 made T1 favor `e4` and changed the `Bb2`–`e4` margin from +1.005 to −2.189. Swapping the donor's b3 token after block 1 moved the clean margin to −2.003, and the reciprocal swap restored it to +0.804. Moving Black's king from g8 to e8 also made `e4` first at a margin of −0.988. Moving White's king back to e1 preserved `Bb2` as first choice. Removing g7 flipped the preference at −1.667, and its first-block token alone moved the clean margin to −1.561. The rule recognizes a bishop developing behind the supported flank pawn, with additional evidence when its diagonal points toward the pawn in front of the opposing king. The diagonal can have intervening pieces.

The prior Python readout led with `Qxh7+` on plies 18, 20, and 22. T1 gave the check a raw logit below −3.69 on each root. Both `...Kxh7` and `...Nxh7` are legal on all three. The new rule records `...Kxh7` as a reply that leaves White no immediate mate. In edited ply-18 boards where both captures became illegal, T1 still ranked a quiet move above the actual `Qxh7#` in several edits. The rule verifies the tactical reply directly.

At plies 19 and 21, the king-adjacent rook can move to a central file under queen support while keeping f7 in the king's shelter. Removing f7 lowered the `...Re8` logit from +1.228 to −2.840 and the `...Rfd8` logit from +0.805 to −3.522. Moving h7 to h6 kept each rook move first. On ply 21, removing White's rook from d1 lowered the `...Rfd8` logit to +0.069 and made `...e5` first. A swap of the d1 token after block 1 lowered the clean `...Rfd8` logit to +0.057, and the reciprocal restored it to +0.802. A separate rule recognizes when a rook occupies the same central file as an opposing rook. On ply 21, the fitted readout understates the rival `...Rad8`, which T1 ranks only 0.150 logits behind `...Rfd8`.

On plies 20 and 22, `e4` attacks d5 in the locked d-pawn pair and is supported by both a knight and the queen on a diagonal. Removing d4 lowered the `e4` logit from +2.044 to +0.331 and from +1.976 to +0.070. Moving the c3 knight back to b1 dropped both logits below −3.6. Moving the knight to d2 preserved its support of e4 and left `e4` as first choice. Swapping the final e4 token from the b1 edit moved the clean logits to −3.552 and −3.706. The reciprocal swaps recovered +1.274 and +1.468. Moving the queen to e2, where it could support e4 on the file, displaced `e4` as first choice on both boards.

The queue fit uses 100 epochs for this batch. Across the 28 fitting positions, this reduced mean policy KL from 0.758 at 20 epochs to 0.530 and recovered the first-place `Bb2`. These measurements describe the fitting positions. The dataloader recorded checks for plies 18 through 22 on 2026-12-06.

## The center opens

| Ply | Native policyhead and T1 first choice | T1 prior | Updated Python prior |
|---|---|---:|---:|
| 23 | ...Bb4 | 40.91% | 30.24% |
| 24 | bxc4 | 68.96% | 61.02% |
| 25 | ...e5 | 46.50% | 36.40% |
| 26 | Ne4 | 26.90% | 17.21% |

At ply 23, `...Bb4` attacks the c3 knight, which attacks d5 and stands between the bishop and the e1 rook. Moving that rook back to f1 changed the T1 `Bb4`–`e5` margin from +1.060 to −2.251. The first-block e1 token from the edited run took the clean margin to −1.586, and the reciprocal swap restored it to +0.639. Moving h7 to h6 preserved `...Bb4` as first choice. Removing d5 instead made `...e5` first. The rule recognizes the relative pin against a knight pressuring a central pawn.

At ply 24, `bxc4` places the pawn alongside d4. Removing d4 changed the `bxc4`–`Qxc4` margin from +1.093 to −1.861. Swapping the first-block d4 token changed the clean margin to −2.199, and the reciprocal swap restored it to +1.035. Moving the black knight from d7 to b6, where it could take on c4, increased the preference for the pawn capture to a +5.991 margin. The rule recognizes the adjacent pawn pair, and the b6 control also exposes a separate reason to keep the queen off c4.

At ply 25, `...e5` attacks the d4 pawn after the d5 pawn has left the board. The queen supports e5 along the file, and the d6 bishop supports it diagonally. Moving the queen to c7 changed the `e5`–`Rfe8` margin from +0.525 to −0.184. Swapping the edited final e5 token into the clean run moved it to −1.738, and the reciprocal restored it to +1.189. Moving the bishop to c7 preserved its diagonal to e5 and preserved `...e5` as first choice. Moving it to c5 made `...Bb4` first, although `...e5` still led `...Rfe8`. At earlier plies 21 and 23, removing the black d5 pawn also made `...e5` first. The rule recognizes the two kinds of support when the opposing central pawn is outside a locked pair.

At ply 26, T1 favored `Ne4` over `Qc2` by +0.119 logits. The knight blocks the e5 pawn, attacks the d6 bishop, and is supported by the queen on d3. Removing e5 changed the margin to −4.501. Swapping the first-block e5 token into the clean run moved it to −4.589. The reciprocal swap recovered −0.198, leaving part of the effect unexplained by that token. Moving the f6 knight to h5 still left `Ne4` first, so the Python rule uses the bishop attack and queen support without requiring a second minor-piece target.

After refining the two pawn-pressure conditions, the 400-epoch fit ranked all 32 fitting roots correctly. At 100 epochs it still ranked the rook move first at plies 23 and 25. Mean policy KL on the fitting roots fell from 0.571 to 0.498. The dataloader recorded checks for plies 23 through 26 on 2026-12-06.

## Exchanges on the d-file

| Ply | Native policyhead and T1 first choice | T1 prior | Updated Python prior |
|---|---|---:|---:|
| 27 | ...Nxe5 | 86.37% | 75.65% |
| 28 | Qe2 | 48.75% | 65.14% |
| 29 | ...Bxe5 | 54.91% | 56.19% |
| 30 | Qc2 | 64.69% | 44.00% |
| 31 | ...Qb4 | 42.26% | 34.37% |
| 32 | Rxd1 | 71.91% | 70.16% |
| 33 | ...Rd8 | 35.42% | 33.04% |

At ply 27, `...Nxe5` opens the d8 rook's line to its bishop on d6. Moving the rook to c8 changed the T1 `Nxe5`–`Bxe5` margin from +2.528 to −3.020. The edited first-block d8 token alone moved the clean margin to −0.847, and its reciprocal restored it to +2.157. Moving the white queen off d3 removed the attack on it after `...Nxe5` but left the knight capture first at a +2.017 margin. The Python rule verifies the newly opened rook support.

At ply 28, `Qe2` retreats from the attacking knight, guards the f3 knight, and clears the d-file while staying behind e3. Moving the e3 pawn to h3 changed the `Qe2`–`Nxe5` margin from +0.729 to −1.305. Moving the pawn one rank forward preserved `Qe2`. Removing the attacking e5 knight made `Qc2` first. The Python readout ranks `Qe2` first using the retreat and guard conditions. It gives less than 1% to `Nxe5`, which T1 ranks second at 23.51%.

At ply 29, both `...Bxe5` and `...Qxe5` take a knight without an immediate recapture. T1 favored the bishop by only +0.390 logits. Replacing the knight with a pawn flipped the preference at −0.530, and replacing it with a bishop preserved a +0.375 margin. Moving h2 to h3 also flipped the preference narrowly. The readout adds a preference for a safe minor-piece capture of a minor piece when the queen could make the same capture. The controls show that this preference is sensitive to position.

At ply 30, `Qc2` gives cover to c3 and clears the d-file. Removing the c3 knight reduced the `Qc2` logit from +2.184 to −0.042 and made `Qa3` first. The resulting final c2 token changed the clean `Qc2`–`Qe2` margin from +1.577 to −0.733, and the reciprocal swap restored it to +2.241. Removing the opposing d8 rook also displaced `Qc2`. The Python rule uses the same contested-file and knight-guard conditions as at ply 28.

At ply 31, `...Qb4` attacks both the c3 knight already under attack from e5 and the bishop on b2 that it screens. Removing either target or Black's bishop displaced `...Qb4`. Removing c3 flipped its margin against `...Rfe8` from +1.296 to −3.841. Swapping the first-block c3 token into the clean run moved it to −3.835, and the reciprocal swap restored it to +1.306.

At ply 32, `Rxd1` keeps the c3 knight on the diagonal between the e5 and b2 bishops. `Nxd1` releases that attack. Removing b2 changed the `Rxd1`–`Nxd1` margin from +1.370 to −1.383. The b2 token after block 1 moved the clean margin to −1.370, and the reciprocal restored it to +1.476. The Python rule verifies the two captures and the newly exposed bishop after the knight move. The updated readout still ties `Nxd1` and `Qxd1` for second.

At ply 33, the new double-attack rule initially displaced the earlier correct `...Rd8` prediction. The rook has a clear line to the opposing rook on d1, a condition distinct from occupying a blocked file. Moving the f6 knight to d7 lowered the `...Rd8` logit from +1.898 to +1.020 and made `...Nb6` first. Moving the same knight to h5 kept `...Rd8` first. Swapping the final d8 token from the d7 edit changed the clean `Rd8`–`Qb4` margin from +0.418 to −0.372. The added open-file preference restored the correct top move.

The dataloader recorded checks for plies 27 through 33 on 2026-12-06.

## The final exchanges

| Ply | Native policyhead and T1 first choice | T1 prior | Updated Python prior |
|---|---|---:|---:|
| 34 | h3 | 25.98% | 21.08% |
| 35 | ...Qxd8 | 98.88% | 98.65% |
| 36 | h3 | 22.62% | 26.61% |
| 37 | ...Qa5 | 29.19% | 11.04% |
| 38 | Nxd1 | 100% | 100% |
| 39 | ...Bxb2 | 54.99% | 53.14% |
| 40 | Nxb2 | 94.63% | 94.40% |

At plies 34 and 36, `h3` covers g4 against the f6 knight while keeping f2 and g2 in place. Removing the knight changed the `h3`–`g3` margin from +0.740 to −0.243 and from +0.628 to −0.269. The edited first-block f6 token moved the clean margins to −0.233 and −0.259. Reciprocal swaps restored +0.703 and +0.587. Moving the knight to h6, where it could still reach g4, preserved `h3` as first choice. Removing the opposing heavy piece on the d-file displaced `h3` on both boards. The Python rule requires a nearby back-rank king, the other shelter pawns, and a heavy-piece line to the back rank.

On ply 37, `...Qa5` attacks both the c3 knight and the a2 pawn it defends. Removing a2 flipped the `Qa5`–`Qxd1+` margin from +0.401 to −2.041. Swapping the edited first-block a2 token into the clean run moved the margin to −1.987, and the reciprocal restored +0.385. Moving a2 to a4 kept the pawn in the knight's attack mask and kept `...Qa5` first. Moving it to a3 removed that link and gave the lead to `...Qxd1+`. Removing White's b2 bishop preserved `...Qa5`. Removing Black's e5 bishop flipped the margin to −2.036. The rule checks that a friendly bishop already attacks the knight, which distinguishes this move from the earlier `...Qa5` at ply 19.

At ply 39, `...Bxb2 Nxb2` exchanges the last bishops and leaves Black's connected a- and b-pawns on the wing where White's knight recaptures. Removing b7 flipped the `Bxb2`–`Nd7` margin from +0.485 to −0.684. The first-block b7 token moved the clean margin to −0.589, and the reciprocal restored +0.418. Removing a7 also flipped the preference. Removing c6 or shifting b7 to b6 preserved it. The rule recognizes the bishop exchange with a knight recapture on the inner pawn's file. The existing capture rule already selected plies 35, 38, and 40, so those positions were omitted from the fit.

## King activity

| Ply | Native policyhead and T1 first choice | T1 prior | Updated Python prior |
|---|---|---:|---:|
| 41 | ...Kf8 | 55.23% | 37.09% |
| 42 | Kf1 | 47.80% | 38.60% |
| 43 | ...Kf8 | 75.81% | 37.09% |
| 44 | Kf2 | 55.18% | 79.15% |
| 45 | ...Ke7 | 72.66% | 77.09% |

After both sides are down to knights and pawns, T1 leads with an inward king move on all five remaining boards. Moving the f7 pawn to f5 at ply 41 made the diagonal `...Kf7` first and lowered the `...Kf8` logit from +1.824 to −0.308. The edited first-block f7 token moved the clean `Kf8`–`Ne4` margin from +0.877 to −3.099, and the reciprocal restored +1.646. At ply 42, putting the f2 pawn on f3 made `Kf2` first. The game subsequently reached a board that offered the same diagonal step. Adding a friendly rook at plies 41 and 42 displaced king centralization as first choice. Adding a friendly bishop reduced the king logit while leaving it first on both boards. The rule scores each legal king move by how many rank and file steps it saves on the route to a central square when each side has at most one minor piece and the heavy pieces have been exchanged.

### Completed game audit

The dataloader recorded checks for plies 34 through 45 on 2026-12-06. These finish all 46 recorded half-moves of Edvardsen–Carlsen, Gausdal 2001. The source PGN records a draw after `23...Ke7`.

A fresh full-game collection verified unique top-move agreement on all 46 pre-move positions. In the first game's completed fit, mean policy KL on the game was 0.496, WDL KL was 0.0081, and moves-left mean absolute error was 5.31. That fit included 41 of the game's positions and seven earlier case-study roots. The remaining five game positions were checked without adding them to the fit. Use a fresh database to reproduce the game replay with the shipped readout.

```sh
python corpus.py --db /tmp/lc0-full-first-game.sqlite collect --pgn ../datasets/lc0-positions/master-games.pgn --limit-games 1
python corpus.py --db /tmp/lc0-full-first-game.sqlite evaluate results/queue-readout.json --split train
```

## Carlsen–Brameld opening

| Ply | Native policyhead and T1 first choice | T1 prior | Updated Python prior |
|---|---|---:|---:|
| 0 | d4 | 23.78% | 28.51% |
| 1 | ...e5 | 77.79% | 73.94% |
| 2 | e5 | 92.37% | 85.98% |
| 3 | ...Nd5 | 92.63% | 82.50% |
| 4 | c4 | 37.26% | 33.57% |
| 5 | ...d6 | 88.40% | 71.73% |
| 6 | c4 | 67.23% | 29.34% |
| 7 | ...dxe5 | 73.40% | 70.80% |
| 8 | c4 | 41.32% | 31.77% |

The previous fit already agreed at plies 0, 6, and 8. Only the six disagreements were added to the fit. The updated readout also retained unique top-move agreement on all 46 positions of Edvardsen–Carlsen.

At ply 1 after the played `1.e4`, exchanging the roles of the d- and e-pawns on the current board made `...d5` first. The T1 `e5`–`d5` margin changed from +3.972 to −4.583. Copying the final e5 token from the edited run changed the clean margin to −0.675, and the reciprocal swap restored +0.173. The rule recognizes a two-square advance directly in front of an opposing central pawn. It checks for a legal en passant reply before matching.

At ply 2, the e4 pawn steps out of the f6 knight's attack and attacks the knight from e5. Moving the knight to h6 changed the T1 `e5`–`d4` margin from +5.707 to −4.960. The edited first-block f6 token moved the clean margin to −3.504, and the reciprocal swap restored +2.643. Moving Black's d7 pawn to d6 also displaced `e5`, which would then allow `...dxe5`. The rule checks both the counterattack and immediate legal captures of the advancing pawn.

At ply 3, `...Nd5` moves the attacked knight to its own half of the center. Moving White's c-pawn to c4 made `...Ng8` first. The `Nd5`–`Ng8` margin changed from +3.910 to −5.580. Copying the edited c4 token after block 1 moved the clean margin to −5.456, and the reciprocal swap restored +4.278. The rule checks that the central landing square allows no immediate legal capture.

At ply 4, `c4` attacks the central knight next to White's e5 pawn. Moving the knight to b6 flipped the `c4`–`d4` margin from +0.163 to −4.190. The first-block d5 token swap moved the clean margin to −4.040, and the reciprocal restored +0.973. A b-pawn on b5 could take on c4 and displaced the advance. The b6 pawn control preserved `c4` as first choice. The new feature applies when the same-file central pawn advance is also available. The earlier flank rule covers plies 6 and 8, where White's d-pawn has already advanced.

At ply 5, `...d6` attacks the e5 pawn with queen and pawn support available on d6. Moving e5 to f5 reduced the d6 logit from +2.432 to +0.007 and displaced it as the first choice. Swapping the edited final d6 token reduced the clean `d6`–`c5` margin from +4.795 to +1.682, and the reciprocal restored +5.090. The rule recognizes a supported advance from a central file. The ordinary flank feature now distinguishes an unavailable pawn advance from a file occupied by a friendly non-pawn. In a ply-5 board edit that exchanged the d5 knight and d7 pawn, the model's `...c5` logit rose from −2.363 to +2.317.

At ply 7, `...dxe5` removes the advanced pawn despite the possibility of a recapture. Removing e5 changed its margin against `...Bf5` from +2.276 to −1.963. The edited e5 token after block 1 moved the clean margin to −1.939, and the reciprocal restored +2.236. Moving the f3 knight home preserved the preference. The rule recognizes the pawn capture in its own side of the center.

The dataloader recorded checks for `master-00002:0` through `:8` on 2026-12-06.

## Carlsen–Brameld development

| Ply | Native policyhead and T1 first choice | T1 prior | Updated Python prior |
|---|---|---:|---:|
| 9 | ...e6 | 75.66% | 71.48% |
| 10 | h3 | 47.44% | 43.26% |
| 11 | ...dxe5 | 43.73% | 36.32% |
| 12 | Be2 | 54.02% | 51.62% |
| 13 | ...Nc6 | 59.75% | 44.75% |
| 14 | exd6 | 29.39% | 28.97% |
| 15 | ...Bf5 | 44.76% | 37.97% |
| 16 | exd6 | 27.83% | 27.86% |
| 17 | ...Nc6 | 42.74% | 34.54% |

At ply 9, `...e6` allows `Bxd5 exd5` and opens the f8 bishop's diagonal. Removing f8 changed T1's `e6`–`dxe5` margin from +1.944 to −0.724. Its edited first-block token moved the clean margin to −0.679, and the reciprocal swap restored +1.634. Moving the bishop to h6 also flipped the margin. Adding a c6 pawn as another defender of d5 reduced the margin to +0.287. These outcomes support both the defensive and development terms, which the rule verifies on the same move.

At ply 10, `h3` challenges the bishop pin on the f3 knight while castling is available. Moving the bishop from g4 to h5 kept its diagonal toward f3 but put it outside the pawn's attack. The `h3`–`O-O` margin changed from +1.417 to −2.789. The edited first-block g4 token moved the clean margin to −1.667, and the reciprocal swap restored +1.301. Moving the queen from d1 to d2 also reversed the preference. The rule checks the pin geometry and pawn support for the advance. Requiring that castling be available preserves the earlier `c4` preference while the f1 bishop is still home.

At ply 12, `Be2` evades the b6 knight and defends f3 along the attacking bishop's diagonal. Moving the knight to d7 lowered the `Be2` logit from +2.243 to −0.441 and made `h3` first. Moving the knight to a5 kept its attack on c4 and preserved `Be2`. Removing the g4 bishop reversed the `Be2`–`Bb5+` margin from +0.725 to −0.337. Swapping the first-block g4 token moved the clean margin to −0.383, and the reciprocal recovered +0.754.

At plies 13 and 17, `...Nc6` adds an attack on e5 while a bishop attacks its f3 knight defender. Removing f3 made `...Bxe2` first on both boards. Removing the attacking bishop lowered the `Nc6` logits from +2.014 and +1.850 to +0.527 and +0.363. At ply 17, removing e5 changed the `Nc6`–`O-O` margin from +0.455 to −0.588. Its first-block token moved the clean margin to −0.708, and the reciprocal recovered +0.530. The rule also checks for an unresolved bishop attack on a friendly central knight. Restoring c4 and d5 at ply 13 as in ply 11 made `...dxe5` first again. The existing capture rule already matched ply 11, so that root stayed out of the fit.

At plies 14 and 16, `exd6` offers a recapture to the adjacent e7 bishop. Moving that bishop back to f8 leaves a longer legal recapture but displaced `exd6` on both boards. The capture logits fell from +1.439 and +1.297 to +0.756 and +0.586. Removing the d6 pawn dropped both logits below −3.2. The rule matches the advance's liquidation when the opposing bishop can recapture from an adjacent square.

At ply 15, `...Bf5` escapes the h3 pawn and counterattacks it. T1's lead over `...Bh5` was +0.046 logits. Moving the e5 pawn back to e4 made f5 capturable by that pawn and dropped the margin to −5.906. The final f5 token from that edit moved the clean margin to −5.576. The rule checks that the retreat can attack the chasing pawn without an immediate capture of the bishop. The updated readout gives the rival `...Bh5` 0.50% against T1's 42.74%.

The dataloader recorded checks for `master-00002:9` through `:17` on 2026-12-06.

## Carlsen–Brameld queenside play

| Ply | Native policyhead and T1 first choice | T1 prior | Updated Python prior |
|---|---|---:|---:|
| 18 | c3 | 45.28% | 25.21% |
| 19 | ...dxe5 | 24.44% | 27.90% |
| 20 | Nbd2 | 43.51% | 39.52% |
| 21 | ...dxe5 | 27.15% | 36.36% |
| 22 | a4 | 18.16% | 12.79% |
| 23 | ...a5 | 42.20% | 39.41% |
| 24 | b5 | 66.47% | 38.32% |
| 25 | ...axb4 | 19.73% | 20.48% |
| 26 | b5 | 13.41% | 41.05% |
| 27 | ...Bg6 | 51.56% | 47.90% |

At ply 18, `c3` covers the d4 pawn against `...Nxd4`. Removing d4 lowered the `c3` logit from +1.851 to +0.050. The edited first-block d4 token took the `c3`–`Re1` margin from +2.670 to +0.491, and the reciprocal swap recovered +2.555. Moving the c6 knight to a5 kept `c3` first with a reduced margin of +1.324. The rule verifies a legal pawn recapture after the knight takes the central pawn.

At ply 19, Black can take on e5 under knight support immediately, or castle with the advanced pawn still on e5. Moving the c6 knight to a5 flipped the `dxe5`–`O-O` margin from +0.124 to −1.354. The edited final e5 token moved the clean margin to −1.522. The reciprocal swap restored +0.113. The same capture already led the Python readout at ply 21. That root stayed out of the refit.

At ply 20, `Nbd2` backs the attacked f3 knight while c3 is occupied by a friendly pawn. Removing the f3 knight lowered the `Nbd2` logit from +1.743 to −2.811. Its edited first-block token also reversed the clean margin against `Re1`, from +1.011 to −0.158. The reciprocal restored +0.904. Removing the pawn from c3 made `Nc3` first. The rule checks the blocked development square and the knight support.

At ply 22, `a4` enters a square attacked by the b6 knight. The line `...Nxa4 Qxa4` shows why the pawn can advance under that attack. Moving the knight to d7 flipped the `a4`–`Ne1` margin from +0.094 to −0.738. Its edited first-block b6 token moved the clean margin to −0.054, and the reciprocal restored +0.352. Moving the queen to e1 reduced the a4 logit from +0.699 to +0.169, although `a4` stayed first. The rule verifies the queen recapture when the knight takes.

At ply 23, `...a5` challenges b4 with a8 rook support. Removing b4 reduced the a5 logit from +1.409 to −2.040 and changed the best move. The edited b4 token after block 1 moved the `a5`–`Nb8` margin from +1.161 to +0.068. The reciprocal restored +1.503. Removing the a8 rook reduced the a5 logit to +0.251, with `...a5` still first.

At plies 24 and 26, `b5` escapes the a5 pawn and attacks the c6 knight. Removing a5 flipped the margins against the clean runners-up from +0.993 to −2.766 and from +0.044 to −3.407. First-block a5 swaps moved the clean margins to −2.919 and −3.431. Reciprocal swaps recovered +0.936 and −0.019. Moving the c6 knight to b8 also displaced `b5`. The same rule applies on both roots, and the fit gives `b5` far more weight at ply 26 than T1 does.

At ply 25, `...axb4` opens the a-file for the rook and leaves the pawn guarded by the c6 knight. Moving the rook to b8 flipped the `axb4`–`Qd7` margin from +0.044 to −1.516. Swapping the edited first-block a8 token moved the clean margin to −0.866, and the reciprocal restored +0.994. Moving the c6 knight to b8 also flipped the margin. Removing the white recapturing pawns increased the preference for the capture.

At ply 27, `...Bg6` attacks the c2 queen, and `Qxg6 fxg6` is legal. Moving the queen to b3 lowered the `Bg6` logit from +2.021 to +0.486 and displaced it as the first choice. The edited c2 token after block 1 moved the margin against `...axb4` from +1.366 to −1.275, and its reciprocal restored +1.131. Moving h7 to h6 kept `...Bg6` first. Removing f7 displaced it despite the remaining h-pawn support.

The dataloader recorded checks for `master-00002:18` through `:27` on 2026-12-06.

## Carlsen–Brameld bishop exchanges

| Ply | Native policyhead and T1 first choice | T1 prior | Updated Python prior |
|---|---|---:|---:|
| 28 | Qb3 | 38.53% | 34.27% |
| 29 | ...Bxd3 | 36.78% | 30.18% |
| 30 | Bxg6 | 31.98% | 33.84% |
| 31 | ...Bxd3 | 29.14% | 33.41% |
| 32 | Bxg6 | 37.60% | 35.30% |
| 33 | ...Bxd3 | 33.24% | 35.28% |

At ply 28, `Qb3` escapes the g6 bishop, backs the attacked b4 pawn and attacks d5. The b6 knight and b7 pawn stand farther down the b-file. Removing b4 flipped the `Qb3`–`Bd3` margin from +0.387 to −2.291. The first-block b4 token swap brought the clean margin to −2.028 and the reciprocal swap restored +0.130. Moving the b6 knight to c8 or the b7 pawn to a7 also displaced `Qb3`. Moving the g6 bishop to h5 removed the attack on the queen and changed the first choice to `Bd3`.

At plies 29, 31 and 33, `...Bxd3` trades the g6 bishop before White can take on g6 and draw a pawn out of Black's king shelter. Black can take first even when White can reply `Qxd3`. Moving the king from g8 to h8 flipped the capture's margin against the clean runner-up on all three roots. Moving h7 to h6 increased the full-edit margin on all three, and moving the queen from c2 to b3 increased the `Bxd3` logit on all three. At ply 29, the edited first-block h7 token moved the clean margin against `...axb4` from +0.532 to +1.505, with the reciprocal moving the edited margin from +1.887 to −0.064. The rule checks the reverse capture and the legal shelter-pawn recapture it would permit.

At plies 30 and 32, the queen backs `Bxg6` on the c2–g6 diagonal, and either f7 or h7 can recapture. Moving the queen to b3 lowered the capture logits from +1.781 and +2.019 to +0.179 and +0.422. Swapping the edited final-block g6 token reversed both clean margins against `h4`, to −1.977 and −1.335, and reciprocal swaps recovered +2.819 and +2.863. Moving either recapturing pawn forward raised the capture logit. Moving the c6 knight to e7 displaced the capture on both roots, an effect the exchange rule leaves unmodeled.

The dataloader recorded checks for `master-00002:28` through `:33` on 2026-12-06.

## Carlsen–Brameld flank play and queen exchange

| Ply | Native policyhead and T1 first choice | T1 prior | Updated Python prior |
|---|---|---:|---:|
| 34 | h5 | 24.08% | 23.46% |
| 35 | ...h6 | 23.23% | 22.79% |
| 36 | Nb3 | 47.18% | 46.74% |
| 37 | ...Qxc2 | 48.27% | 47.99% |
| 38 | Bxc2 | 89.17% | 86.42% |
| 39 | ...Bxc2 | 33.18% | 44.80% |
| 40 | Nxc2 | 92.21% | 84.22% |

At ply 34, `h5` attacks the g6 bishop. If Black plays `...Bxh5`, the queen-backed `Bxh7+` recovers the pawn and forces `...Kh8`. Immediate `Bxg6` lets the e7 knight recapture with the shelter intact. Moving the knight back to c6 flipped the `h5`–`Bxg6` margin from +0.278 to −0.492. Its edited first-block token moved the clean margin to −0.663, and the reciprocal restored +1.657. Moving the c2 queen to b3 also flipped the margin.

At ply 35, `...h6` vacates the pawn that would fall with check after `h5 Bxh5`. On the edited board with the e7 knight back on c6, the `h6`–`Qa4` margin changed from +0.149 to −2.113. The edited first-block e7 token moved it to −3.199, and the reciprocal restored +1.983. Moving the white h4 pawn back to h3 also displaced `...h6`. The two flank rules defer when the queens already face each other. In the actual continuation after `...Qa4`, LC0 ranked `...Qxc2` first in reply to a hypothetical `h5`.

At ply 36, `Nb3` blocks the queens' diagonal. The b1 rook can recapture after `...Qxb3`, while immediate `Qxa4` allows `...Nxa4`. Moving that knight from b6 to b8 made `Qxa4` first and flipped the `Nb3`–`Bxg6` margin from +0.416 to −1.976. The edited first-block b6 token moved the clean margin to −0.666, and the reciprocal restored +0.542.

At ply 37, Black can exchange queens with `...Qxc2 Bxc2`. Replacing the c2 queen with a rook flipped the `Qxc2`–`axb4` margin from +0.942 to −3.688. The edited first-block c2 token moved it to −3.732, and the reciprocal restored +0.784. Removing the d3 bishop lowered the `Qxc2` logit and made `...Bxc2` first. The rule records the queen exchange and the bishop recapture.

At ply 38, `Bxc2 Bxc2 Nxc2` finishes the exchange. The alternative `Nxc2` lets `...Bxd3` win the undefended bishop, despite allowing no immediate recapture on c2. Removing the g6 bishop reduced the `Bxc2`–`Nxc2` margin from +5.070 to +0.069. The edited first-block g6 token moved it to +0.190, and the reciprocal restored +4.748. Moving that bishop to b3 made `Nxc2` first.

The existing rules picked `...Bxc2` at ply 39 and `Nxc2` at ply 40. Moving the e1 knight to f3 increased the `...Bxc2`–`axb4` margin from +0.371 to +4.029. On that edited board the knight could no longer recapture. At ply 40, moving the c2 bishop to b3 changed the preferred move to `Nxb3`. Its edited first-block c2 token moved the original `Nxc2`–`Rc1` margin from +5.144 to −0.528, and the reciprocal restored +1.675.

The five disagreements entered the queue fit. At 800 epochs the fitted readout still ranked the bishop exchange first at plies 34 and 35. At 2,400 epochs it matches all 87 checked positions across the two games. The dataloader recorded checks for `master-00002:34` through `:40` on 2026-12-06.

## Carlsen–Brameld queenside pressure after the queen exchange

| Ply | Native policyhead and T1 first choice | T1 prior | Updated Python prior |
|---|---|---:|---:|
| 41 | ...Na4 | 49.71% | 39.99% |
| 42 | Rb3 | 60.21% | 60.04% |
| 43 | ...b6 | 27.00% | 26.72% |
| 44 | c4 | 22.94% | 22.50% |
| 45 | ...c5 | 50.23% | 50.15% |
| 46 | dxc5 | 39.27% | 39.07% |
| 47 | ...bxc5 | 93.14% | 79.24% |
| 48 | c4 | 24.66% | 20.72% |
| 49 | ...Nxc5 | 49.00% | 48.91% |

At ply 41, `...Na4` attacks the undefended c3 pawn. Removing c3 flipped the `Na4`–`h5` margin from +1.330 to −0.783. The edited first-block c3 token moved the clean margin to −1.092, and the reciprocal restored +1.437. At ply 42, `Rb3` covers a3 and c3 from the side while staying behind b4. The legal line `...Nxc3 Rxc3` shows how it answers the threat. Moving the knight back to b6 lowered the `Rb3` logit from +2.081 to −1.967. The edited final-block b3 token moved its margin against `c4` from +1.213 to −2.514, and the reciprocal restored +5.711.

At ply 43, `...b6` prepares `...c5` under the c8 rook. After the break, the b6 pawn can recapture if either the b4 or d4 pawn takes on c5. Moving the rook from c8 to e8 flipped the `b6`–`h5` margin from +0.239 to −0.869. Moving the white rook back to b1 gave `...Nxc3` first place, and the edited final-block b6 token moved the original margin to −1.240. At ply 45, Black can now play `...c5` with that pawn support. Restoring the b6 pawn to b7 flipped the `c5`–`h5` margin from +0.930 to −4.082. The first-block b6 swap moved it to −4.337, and the reciprocal restored +0.165. Moving the c8 rook reduced the margin and kept `...c5` first.

At plies 44 and 48, `c4` leaves the a4 knight's attack under cover from d2. If `...dxc4` follows, the knight can recapture. Moving the d2 knight to f3 flipped the respective margins against the clean runners-up from +0.527 and +0.572 to −1.886 and −2.777. The edited first-block d2 token moved the clean margins to −1.273 and −2.024. Reciprocal swaps restored +0.686 and +0.751. Moving the a4 knight away also displaced `c4` on both roots.

At ply 46, `dxc5` frees d4 for the c2 knight and keeps `bxc5` available if Black takes with the a4 knight. Moving the a4 knight to b8 flipped the `dxc5`–`bxc5` margin from +0.231 to −1.102, and the edited first-block a4 token moved it to −0.326. Moving the c2 knight to e3 also flipped the margin, to −0.073. At ply 47, the existing central-pair rule already found `...bxc5`. After the alternative `...Nxc5`, LC0 gave first place to `dxc5`, which takes the knight with a pawn.

At ply 49, `...Nxc5` wins the pawn while attacking the b3 rook. Moving that rook back to b1 flipped the `Nxc5`–`Rxc5` margin from +0.439 to −1.292. The edited first-block b3 token moved the clean margin to −0.423, and the reciprocal restored +1.241. After `...Nxc5`, LC0 gives `Rb5` first place. After `...Rxc5`, LC0 gives White time for `Nd4`.

The eight disagreements entered the 2,400-epoch queue fit. The updated readout ranks the top T1 move first on all 96 checked positions across both games. The dataloader recorded checks for `master-00002:41` through `:49` on 2026-12-06.

## Carlsen–Brameld rook pressure and knight exchanges

| Ply | Native policyhead and T1 first choice | T1 prior | Updated Python prior |
|---|---|---:|---:|
| 50 | Nd4 | 39.54% | 38.29% |
| 51 | ...Rcc8 | 24.37% | 35.17% |
| 52 | Nd4 | 41.83% | 43.49% |
| 53 | ...R5c7 | 47.79% | 37.01% |
| 54 | Nd4 | 41.08% | 40.72% |
| 55 | ...Nf5 | 41.75% | 41.64% |
| 56 | Ra2 | 26.37% | 25.63% |
| 57 | ...Nxd4 | 26.79% | 26.44% |
| 58 | Nxd4 | 89.89% | 92.80% |
| 59 | ...Nxc3 | 28.62% | 28.34% |
| 60 | Nxc3 | 91.27% | 87.30% |
| 61 | ...Rxd4 | 67.91% | 68.17% |

At plies 50, 52 and 54, `Nd4` uses the c3 pawn's support, blocks d5 and guards the rook on b3. At ply 50, moving the b3 rook back to b1 flipped the `Nd4`–`c4` margin from +0.278 to −0.364. The first-block b3 swap moved the clean margin to +0.198, and the reciprocal restored +1.388. Removing d5 displaced `Nd4` at plies 50 and 54. At ply 52, moving the a4 knight off the c3 attack to b6 flipped the `Nd4`–`Be3` margin from +0.705 to −2.172. The edited final-block d4 token moved it to −1.881, and the reciprocal restored +0.550.

At ply 51, `...Rcc8` gets the rook off c5 before `Be3` can attack it. At ply 53, that bishop has moved to e3, and `...R5c7` retreats behind the attack while keeping the c8 rook connected. Both retreats retain pressure on c3. Removing the f4 bishop at ply 51 flipped the `Rcc8`–`Ng6` margin from +0.246 to −0.003. The edited final-block c8 token moved the clean margin to −0.567, and the reciprocal restored +0.603. Moving the e3 bishop back to f4 at ply 53 flipped the `R5c7`–`Rc4` margin from +0.224 to −0.501. The final-block c7 swap moved the clean margin to −1.065, and the reciprocal restored +0.788. The rule takes the deepest supported retreat. In the shorter `...R5c6` line, `Nd4` would attack the rook.

At ply 55, `...Nf5` joins the c4 rook's attack on the d4 bishop and keeps the c8 rook connected to c4. Moving the c4 rook to c5 flipped the `Nf5`–`Nc6` margin from +0.593 to −0.347. Its first-block swap moved the margin to −0.350, and the reciprocal restored +0.700. At ply 56, `Ra2` stays behind a3 and adds a defender to the knight on c2. If `...Nxd4 cxd4` follows, the c-file opens and `...Rxc2` is still legal. LC0 prefers `Nxd4` after that bishop capture. Moving the c2 knight to e3 flipped the narrow `Ra2`–`Nd2` margin from +0.004 to −1.352. Its edited first-block token moved the margin to −1.530, and the reciprocal restored +0.685.

At plies 57 and 58, `...Nxd4` takes the bishop and tests the c3 pawn screen. If White plays `cxd4`, `...Rxc2` wins the knight. White can play `Nxd4` and keep c3 in place. At ply 57, moving the c4 rook to c5 displaced `...Nxd4`. Its edited first-block token flipped the margin against `...h5` from +0.462 to −0.268, and the reciprocal restored +0.716. At ply 58, moving both rooks off the c-file reduced the `Nxd4`–`cxd4` margin from +5.265 to +2.095. The edited final-block d4 token alone moved the clean margin to +4.688. The knight recapture also removes a fork on c2 and b5.

At ply 59, `...Nxc3` removes the d4 knight's pawn defender. After `Nxc3`, Black can capture the d4 knight with `...Rxd4`. Moving that knight to e2 flipped the `Nxc3`–`R4c5` margin from +0.412 to −5.193. Moving the c4 rook to c5 flipped it to −0.139. Its edited first-block token moved the clean margin to −0.435, and the reciprocal gave −0.143. The final-block c3 swap after the same edit moved the clean margin to −1.114 and recovered +1.424 in the reciprocal direction.

At ply 60, `Nxc3` removes the fork on the b1 knight and b5 rook. Removing the c3 knight changed the `Nxc3`–`Rxa5` margin from +4.431 to −0.020. The edited first-block c3 token moved it to −0.046, and the reciprocal restored +4.577. At ply 61, `...Rxd4` wins one knight and clears the c-file for the c8 rook to attack the other. Moving the c8 rook to a8 reduced the `Rxd4`–`Rxc3` margin from +0.940 to +0.118. The edited first-block c8 token moved the clean margin to +0.014. The reciprocal swap remained near a tie at +0.048.

All twelve disagreements entered the 2,400-epoch queue fit. The updated readout matched all 108 checked positions across the two games. The dataloader recorded checks for `master-00002:50` through `:61` on 2026-12-06.

## Carlsen–Brameld final rook and king-shelter tactics

| Ply | Native policyhead and T1 first choice | T1 prior | Updated Python prior |
|---|---|---:|---:|
| 62 | Ne2 | 62.15% | 61.98% |
| 63 | ...Ra4 | 67.30% | 67.12% |
| 64 | h5 | 36.85% | 14.04% |
| 65 | ...Bxa3 | 25.67% | 25.17% |
| 66 | Rxa3 | 58.18% | 58.09% |
| 67 | ...Bb4+ | 23.22% | 22.58% |
| 68 | Kf1 | 85.25% | 84.39% |
| 69 | ...h5 | 21.42% | 12.25% |

At ply 62, `Ne2` escapes the c8 rook and attacks the d4 rook. Moving the d4 rook to e4 flipped the `Ne2`–`Nd1` margin from +1.586 to −0.160. The edited final-block e2 token moved the clean margin to −2.256, and the reciprocal restored +3.777. At ply 63, `...Ra4` protects a5 and attacks a3 along the same file. The line `Rxa5 Rxa5` shows why White can no longer take the pawn freely. Removing a3 flipped the `Ra4`–`Rd2` margin from +1.400 to −4.082. The first-block a3 swap moved the clean margin to −3.513, with a reciprocal margin of +1.620.

At ply 64, `h5` gains space against Black's shelter. White can answer `...g6` with `hxg6`, or capture en passant after `...g5`. Moving the g7 pawn to g6 flipped the `h5`–`Nf4` margin from +0.828 to −1.601. The edited first-block g7 token moved it to −2.113. The reciprocal stayed negative at −3.055, while the final-block h5 reciprocal returned +0.360. The rule checks both pawn advances and gives priority to rescuing hanging pieces when a capture is available.

At ply 65, `...Bxa3` takes the pawn under the a4 rook's cover. If White plays `Rxa3`, Black can recapture with the rook. The bishop also covers c1 for the other rook against the king on e1. Moving the a4 rook to d4 flipped the `Bxa3`–`Rxa3` margin from +1.202 to −0.468. The edited first-block a4 token moved it to −0.332, and the reciprocal restored +1.003. At ply 66, the played `...Rxa3` leaves White the trade `Rxa3 Bxa3`. Removing the f8 bishop made the rook capture stronger, increasing its margin against `Rab1` from +1.198 to +5.201. White can then win the rook outright.

At ply 67, `...Bb4+` is backed by the a5 pawn, and `Kd1` permits `...Rd3#`. Removing the pawn flipped the `Bb4+`–`g6` margin from +0.444 to −5.456. The first-block a5 swap moved the clean margin to −5.472, with a reciprocal margin of +0.385. At ply 68, `Kf1` avoids mate and keeps the material. Capturing on b4 loses the exchange even after a rook recaptures on b4, and `Nc3` lets Black take the blocking knight. Removing a5 made `R5xb4` the first choice. The edited first-block a5 token cut the clean `Kf1`–`Kd1` margin from +2.275 to +0.375, and the reciprocal restored +2.411.

At ply 69, `...h5` blocks the h4 pawn and covers g4. `...h6` was only 0.018 logit behind. Moving White's e2 knight to f4, where it could take on h5, flipped the margin against `...h6` to −2.344. The final-block h5 swap moved the clean margin to −2.092. Removing h4 instead made `...g5` first, while `...h5` stayed ahead of `...h6`.

All eight disagreements entered the 2,400-epoch queue fit. The readout agrees with the top T1 move on all 70 Carlsen–Brameld positions and all 46 Edvardsen–Carlsen positions. The two h-pawn advances remain underweighted. The dataloader recorded checks for `master-00002:62` through `:69` on 2026-12-06. These finish Carlsen–Brameld, Gausdal 2001. The source PGN records a Black win after `35...Rd3`.

## Carlsen–Fant opening

| Ply | Native policyhead and T1 first choice | T1 prior | Updated Python prior |
|---|---|---:|---:|
| 0 | d4 | 23.78% | 32.13% |
| 1 | ...e5 | 77.79% | 77.14% |
| 2 | d4 | 70.35% | 23.67% |
| 3 | ...d5 | 82.07% | 96.58% |
| 4 | Nc3 | 74.47% | 73.69% |
| 5 | ...Bb4 | 46.33% | 45.95% |
| 6 | e5 | 75.62% | 74.76% |
| 7 | ...Ne7 | 52.61% | 52.34% |
| 8 | a3 | 84.28% | 83.63% |
| 9 | ...Bxc3+ | 92.74% | 90.32% |
| 10 | bxc3 | 98.84% | 98.04% |
| 11 | ...c5 | 89.41% | 88.75% |
| 12 | Qg4 | 69.81% | 69.64% |
| 13 | ...Ng6 | 52.31% | 51.62% |
| 14 | Bb5+ | 73.41% | 73.06% |
| 15 | ...h5 | 73.05% | 72.21% |

The existing predictor already matched plies 0 through 3 and the `bxc3` recapture at ply 10. Only the eleven disagreements entered the queue fit.

At ply 4, `Nc3` attacks d5 and gives a legal `Nxe4` after `...dxe4`. Moving e4 back to e3 flipped the `Nc3`–`e5` margin from +2.096 to −0.438. The edited final-block c3 token moved it to −2.551, and the reciprocal restored +3.678. At ply 5, `...Bb4` pins that knight to e1 and takes away its defense of e4. Moving the knight to d2 flipped the `Bb4`–`Nf6` margin from +0.410 to −0.837. The final-block b4 swap moved the clean margin to −4.365, and the reciprocal restored +3.726. The bishop can still pin the knight on d2 in that edited position. Removing the knight entirely also displaced the bishop move.

At ply 6, `e5` escapes the d5 pawn while d4 supports the advance. The pinned knight cannot recapture on e4. Removing d4 flipped the `e5`–`exd5` margin from +2.693 to −3.293. Its edited first-block token moved the margin to −3.517, and the reciprocal restored +2.575. At ply 7, `...Ne7` clears the way to castle while avoiding f6, which e5 attacks. Moving the white pawn back to e4 flipped the `Ne7`–`c5` margin from +0.362 to −0.607. The edited first-block e5 token moved it to −1.426, and the reciprocal restored +0.063.

At ply 8, `a3` challenges the pin under b2 pawn cover. Moving the bishop to a5 flipped the `a3`–`Nf3` margin from +3.455 to −0.586. The edited first-block b4 token took the clean margin to −0.936, and the reciprocal restored +0.768. At ply 9, `...Bxc3+` trades the attacked bishop for the pinned knight. Moving a3 back to a2 flipped the `Bxc3+`–`Ba5` margin from +4.759 to −0.351. The edited first-block a3 token moved it to −0.205, and the reciprocal restored +3.763. At ply 10, White can take the checking bishop with `bxc3` without allowing an immediate recapture.

At ply 11, `...c5` attacks d4 on the file where White has doubled c-pawns. Moving c3 back to b2 reduced the `c5`–`b6` margin from +3.761 to +1.171. Moving the e7 knight to f5 reduced it to +2.362, and its edited first-block e7 token moved it to +0.564. The doubled-pawn feature adds weight to the existing center-break rule while the queen is away from the kingside pawn targets.

At ply 12, `Qg4` targets e6 and the undefended g7 pawn beside h8. Removing g7 flipped the `Qg4`–`h4` margin from +1.417 to −2.279. The first-block g7 swap moved it to −2.305, and the reciprocal restored +1.696. At ply 13, `...Ng6` shields g7 and either neighboring f- or h-pawn can answer `Qxg6`. Moving h7 to h6 flipped the `Ng6`–`Kf8` margin from +0.638 to −1.896. The edited first-block h7 token moved it to −2.368. The reciprocal remained negative at −0.177.

At ply 14, `Bb5+` develops with check while the queen pressures g7. If Black blocks with `...c6`, the pawn loses its double advance and White can retreat to d3 to attack f5. Restoring the b6 pawn to b7, where it can back `...c6`, flipped the `Bb5+`–`Bd3` margin from +2.040 to −3.411. The edited final-block b5 token moved the clean margin to −1.762, and the reciprocal restored +0.299. At ply 15, `...h5` attacks the queen that helps the d3 bishop pressure f5. If the queen takes the pawn, the h8 rook can take the queen. Returning the f5 knight to e7 flipped the `h5`–`Kf8` margin from +2.278 to −5.000. The edited first-block f5 token moved it to −1.652, and the reciprocal restored +1.983.

The first fit on these positions downgraded `c3` at ply 18 of Carlsen–Brameld because it shared a feature with `...c6` at ply 5 of Carlsen–Fant. Adding an e3 pawn that already covered d4 flipped the older root's `c3`–`exd6` margin from +1.030 to −0.503. Its edited first-block e3 token moved it to −0.496, and the reciprocal restored +0.976. Moving the e6 pawn off its defense of d5 at the newer root flipped the `c6`–`Bb4` margin from −4.735 to +3.523. The revised knight-defense feature checks whether a pawn recapture was already available.

The 2,400-epoch readout matches all 132 checked positions across the three games. The prior for `d4` at ply 2 remains substantially lower than T1's. The dataloader recorded checks for `master-00003:0` through `:15` on 2026-12-06.

## Carlsen–Fant queen pressure and center exchanges

| Ply | Native policyhead and T1 first choice | T1 prior | Updated Python prior |
|---|---|---:|---:|
| 16 | Qf3 | 39.31% | 39.08% |
| 17 | ...Ba6 | 35.97% | 26.61% |
| 18 | Ne2 | 34.17% | 33.96% |
| 19 | ...exf5 | 91.87% | 90.04% |
| 20 | Qg3 | 69.04% | 68.88% |
| 21 | ...Kf8 | 70.83% | 71.67% |
| 22 | Bg5 | 36.52% | 29.27% |
| 23 | ...cxd4 | 25.98% | 22.93% |
| 24 | Bg5 | 39.04% | 28.46% |
| 25 | ...Qe8 | 31.02% | 30.59% |
| 26 | Bf4 | 31.63% | 30.36% |
| 27 | ...gxf6 | 91.98% | 90.12% |
| 28 | Be3 | 52.22% | 52.13% |
| 29 | ...cxd4 | 46.75% | 24.14% |

At ply 16, `Qf3` escapes the h5 pawn, keeps the f5 knight under attack with the d3 bishop and attacks d5. Moving the f5 knight to e7 flipped the `Qf3`–`Qe2` margin from +0.178 to −0.257. The edited final-block f3 token moved it to −3.035, and the reciprocal restored +2.809. At ply 17, `...Ba6` develops against the d3 bishop. If White takes on a6, `...Nxa6` recaptures. Moving b6 back to b7 closed that diagonal and shifted the `Ba6`–`Qh4` margin from +0.714 to −0.274. The first-block b6 swap moved the clean margin to +0.736, and the reciprocal stayed negative at −0.301.

At ply 18, `Ne2` guards c3 and d4 and keeps the h3 queen's line to the d3 bishop clear. The queen and bishop continue to attack f5. `Nf3` would cut the line. Moving the queen to g4 flipped the `Ne2`–`Nf3` margin from +0.338 to −0.275. The edited final-block e2 token moved it to −1.171, and the reciprocal restored +0.561. At ply 19, `...exf5` opens the c8 bishop's diagonal, so `Qxf5` can be met by `...Bxf5`. Removing the bishop reduced the capture's margin against `...cxd4` from +5.566 to +2.072. The edited first-block c8 token moved the clean margin to +2.151, and the reciprocal recovered +5.528.

At ply 20, `Qg3` threatens g7 and guards e5. Removing e5 flipped the `Qg3`–`Ne2` margin from +1.564 to −1.763. Its edited first-block token moved the margin to −1.409, and the reciprocal restored +1.507. At ply 21, `...Kf8` covers g7 and keeps the king off the g-file. Moving the threatening queen to f3 lowered the `Kf8` logit from +1.910 to −3.016. The edited final-block f8 token flipped the `Kf8`–`g6` margin from +1.862 to −2.481. The reciprocal restored +4.683.

At plies 22 and 24, `Bg5` develops with an attack on the queen and the g3 queen can recapture if Black takes the bishop. Moving White's queen to h3 flipped the margins against the clean runners-up from +0.323 and +1.138 to −1.473 and −0.014. At ply 22, the edited final-block g5 token flipped the clean margin to −4.005, and the reciprocal restored +1.000. At ply 25, `...Qe8` sidesteps that bishop and pins the e5 pawn to the king. Moving the g5 bishop back to c1 displaced `...Qe8`, and the edited final-block e8 token flipped its margin against `...Qc7` from +0.045 to −0.901. The reciprocal restored +1.213.

At plies 23 and 29, `...cxd4` takes the central pawn and `cxd4` by White's forward doubled pawn leaves c2 on a half-open file. At ply 23, LC0 ranked the capture 0.003 logits ahead of `...Nc6`. Removing c3 flipped that margin to −1.024. Its first-block swap moved the clean margin to −0.856, and the reciprocal stayed slightly negative at −0.112. At ply 29, the same removal kept the capture first. Moving the e3 bishop to f4 flipped the `cxd4`–`Kf7` margin from +0.596 to −0.835. The final-block d4 swap moved the clean margin to −0.324, and the reciprocal restored +0.206. The doubled-pawn rule accounts for one contribution to the choice.

At ply 26, `Bf4` escapes the f6 pawn and guards e5, which the same pawn attacks. `Be3` guards d4 instead. Removing e5 flipped the `Bf4`–`Be3` margin from +0.058 to −1.482. The edited first-block e5 swap moved the margin to −1.345, and the reciprocal recovered +0.023. At ply 27, `...gxf6` removes the intruding pawn and the queen can retake if White plays `Bxf6`. Moving the g3 queen to h3 reduced the `gxf6`–`Qe8+` margin from +4.551 to +2.971. At ply 28, after e5 has disappeared, `Be3` defends d4 under queen cover. Removing d4 flipped the `Be3`–`Bf4` margin from +0.892 to −0.282. Its first-block swap moved the clean margin to −0.431, and the reciprocal restored +0.954.

All fourteen disagreements entered the 2,400-epoch queue fit. The fitted readout matches all 146 checked positions across the three games. At ply 17, the doubled-pawn break bonus defers to the immediate pressure on f5. At ply 26, the bishop retreat can distinguish addressing the advanced pawn attacked by f6 from covering d4 while e5 stays under attack. The dataloader recorded checks for `master-00003:16` through `:29` on 2026-12-06.

## Carlsen–Fant rook files and knight targets

| Ply | Native policyhead and T1 first choice | T1 prior | Updated Python prior |
|---|---|---:|---:|
| 30 | Ne2 | 48.35% | 43.09% |
| 31 | ...cxd4 | 37.96% | 23.26% |
| 32 | Nf4 | 33.09% | 18.82% |
| 33 | ...Kf7 | 46.48% | 46.22% |
| 34 | Nf4 | 28.41% | 20.68% |
| 35 | ...Rag8 | 76.75% | 76.27% |
| 36 | Qf3 | 54.57% | 54.52% |
| 37 | ...cxd4 | 35.16% | 22.22% |
| 38 | Rfe1 | 33.81% | 33.67% |
| 39 | ...cxd4 | 39.31% | 22.22% |
| 40 | Rfe1 | 39.22% | 39.37% |
| 41 | ...Ne7 | 41.64% | 41.88% |
| 42 | Bc1 | 29.69% | 29.46% |
| 43 | ...Ne7 | 40.20% | 39.93% |

At ply 30, `Ne2` covers c3 and d4 and keeps the g3 queen connected to the e3 bishop under attack by Black's queen. `Nf3` cuts that line. Moving the bishop back to c1 flipped the `Ne2`–`O-O-O` margin from +1.110 to −0.442. The first-block e3 token swap moved the clean margin to −0.706, and the reciprocal restored +0.646. Removing either c3 or d4 also made queenside castling first.

At plies 32 and 34, `Nf4` receives queen cover and attacks the e6 bishop and d5 and h5 pawns. Moving the g3 queen to h3 flipped the ply-32 `Nf4`–`O-O` margin from +0.097 to −0.410. The edited first-block g3 token moved it to −0.225, and the reciprocal restored +0.209. The equivalent edit at ply 34 lowered the `Nf4` logit from +1.636 to +0.297 while it remained first. Moving the e6 bishop away preserved `Nf4` at both roots, where the knight still attacks both pawns.

At ply 33, `...Kf7` steps behind f6 and clears the a8 rook's path to g8. Moving the white queen off the g-file flipped the `Kf7`–`cxd4` margin from +0.637 to −0.581. Moving the a8 rook to a7 left `...Kf7` ahead of `...cxd4` but gave `...Rg8` first place. At ply 35, `...Rag8` brings that rook over to attack the queen. If `Qxg8+` follows, the h8 rook can recapture. Moving the h8 rook to h7 lowered the `Rag8` logit from +2.417 to +2.025, and the first-block h8 swap cut the margin against the original `Rhg8` alternative from +2.089 to +0.963. Removing h5 increased that margin, so the preference extends beyond protecting that pawn.

At ply 36, `Qf3` leaves the g8 rook's file, keeps the f4 knight defended and joins its attack on h5. Removing h5 flipped the `Qf3`–`Qh2` margin from +0.830 to −3.083. The first-block h5 swap moved the clean margin to −2.890, and the reciprocal restored +0.748. Moving the knight back to e2 also flipped the margin.

At plies 38 and 40, `Rfe1` supports the e3 bishop and lines up with the e6 bishop already under knight attack. Moving e3 back to c1 flipped the ply-38 margin against `Rae1` from +0.868 to −0.150. At ply 40, the d1 rook is already on its file. Moving the f4 knight back to e2 displaced `Rfe1`. The two roots keep the same e-file alignment.

At plies 41 and 43, `...Ne7` guards d5 and f5. The f4 knight attacks d5, and f5 can support rook activity on g4. Removing d5 lowered the ply-41 `Ne7` logit from +1.500 to +0.515. Removing f5 lowered the ply-43 logit from +1.546 to +1.301. The move stayed first in both edits. At ply 39, moving the c5 pawn to c4 made `...Ne7` first and flipped its margin against `...Rg4` from −0.843 to +1.554. The edited first-block c5 token moved the clean margin to +1.041, and the reciprocal moved it to −1.193. The rule defers the retreat when a pawn can already take in the center.

At ply 42, `Bc1` clears the e-file for an attack on e6 and leaves the d1 rook's line to d4 clear. `Bd2` would block that second file. Moving the d1 rook to a1 flipped the `Bc1`–`Bd2` margin from +0.340 to −0.453. Its edited first-block token also flipped the margin, to −0.191, and the reciprocal restored +0.100. Moving the e1 rook away made `g3` first.

The eleven disagreements entered the 2,400-epoch queue fit. The three existing `...cxd4` matches stayed out of it. The readout agrees with LC0's top move on all 160 checked positions across the three games. The dataloader recorded checks for `master-00003:30` through `:43` on 2026-12-06.

## Carlsen–Fant final rook tactics

| Ply | LC0 and Python first choice | Rule evidence |
|---|---|---|
| 44 | Nxe6+ | If the queen recaptures, a bishop check opens the rook's line to it. |
| 45 | ...Qxe6 | The queen takes the checking knight. The existing capture rule already selected it. |
| 46 | Bh6+ | The bishop opens the e-file with check. The rook can capture the queen after every legal evasion. |
| 47 | ...Kf7 | The king evades off the e-file and can take back if White takes the queen. |
| 48 | Rxe6 | The rook takes the queen and can be exchanged for it. |
| 49 | ...Kxe6 | The king takes the exposed rook. |
| 50 | Bf4 | The bishop escapes the h-rook. If the g-rook takes it, either the queen or the g-pawn can recapture. |
| 51 | ...Rd8 | The rook backs d5 against the queen on a file contested by White's rook. |
| 52 | Re1+ | Every legal reply moves the king back to the seventh rank. |
| 53 | ...Kf7 | The king evades the rook check and guards both e7 and f6. |
| 54 | Qe3 | The queen attacks e7 under rook cover and keeps the f4 bishop defended against the g-rook. |

At ply 44, moving the e1 rook away displaced `Nxe6+`. Its edited first-block e1 token also reversed the clean margin against `Bc1`, and the reciprocal restored the capture's lead. The line after `...Qxe6` is conditional. After `...Kf7` instead, LC0 prefers moving the knight back to f4. At ply 46, moving either the e6 queen or e1 rook off the file made `Bf4` first. The edited first-block e1 token reversed the `Bh6+` margin and the reciprocal recovered it.

At ply 47, `...Rxh6` takes the bishop and leaves `Rxe6` with no recapture. Moving the e1 rook off the file made that bishop capture first. The first-block e1 swap also reversed the original ordering, and the reciprocal restored `...Kf7` over `...Rxh6`. At ply 48, moving the target queen to e7 displaced `Rxe6`. At ply 49, taking the exposed e6 rook recovers more material than the available bishop capture on h6.

At ply 50, moving either opposing rook to g8 displaced `Bf4`, changing either the attack on h6 or the recapture opportunity on f4. At ply 51, `...Rd8` was narrowly ahead of `...Ne7`. Removing d5 displaced the rook move. Moving the queen from f3 to g2 kept its attack on d5 and put `...Ne7` first, an effect the rook rule leaves unmodeled. At ply 52, both `...Kf7` and `...Kd7` answer `Re1+`. At ply 53, removing f6 left those escapes nearly tied. The edited first-block f6 token shifted the clean margin toward `...Kd7`, and the reciprocal recovered the preference for `...Kf7`.

At ply 54, `Qe3` and `Qe2` both press e7. `Qe3` also retains queen cover of f4. Moving the g4 rook away removed the threat to f4 and made `Qe2` first. The edited first-block g4 token reversed the original order, and the reciprocal restored it.

The ten disagreements entered the queue fit. The dataloader recorded checks for `master-00003:44` through `:54` on 2026-12-06. These finish all 55 Carlsen–Fant positions, alongside all 70 Carlsen–Brameld positions and all 46 Edvardsen–Carlsen positions. The source PGN records a White win after `28.Qe3`.

### Tallaksen–Carlsen opening

The Queen's Gambit opening in `master-00004:0` through `:17` adds rules for pawn support, development, and central exchanges. `...c6` protects d5 while keeping the c8 bishop's diagonal open. `Nf3` covers d4 and clears a square for castling. At ply 4, `Nc3` is also a sound move and nearly tied with `Nf3`. `Bg5` pins the knight that covers d5 to the queen. Returning the knight to g8 reversed LC0's preference, and patching its original first-block token into that edit restored the order.

`...b6` opens a path for the blocked c8 bishop and supports a later `...c5`. Moving the c8 bishop away reversed LC0's preference, and restoring its original first-block token recovered the order. White's `b3` opens a path for the c1 bishop and provides a pawn recapture after `...dxc4`. Removing either pawn involved in that exchange reversed LC0's preference at both White roots. Black can castle when e6 already covers the exchange on d5.

After White develops the bishop to d3, `...dxc4 Bxc4` opens the d-file for the black queen to attack d4. Moving the bishop back to f1 or moving the queen to e8 weakened the preference for the exchange. `...dxe4` takes the advanced pawn with the knight ready to recapture. White can then play `Nxe4` and keep the bishop after `...Nxe4 Bxe4`. Moving the f6 knight off its defensive square flipped the order of the two White captures.

The queue fit includes the investigated disagreements and ply 5, where the revised fit initially lost the previously correct `...c6`. Use a separate database for evaluations that should retain the normal game split. These reviewed positions contribute to the fit. The dataloader recorded all 18 opening positions as checked on 2026-12-06.

### Tallaksen–Carlsen development and the h7 threat

At ply 18, `Bc2` retreats from the f6 knight while keeping the diagonal to h7 and leaving the d-file clear. Removing d4 made `Bd3` almost as attractive, and restoring the original first-block d4 token recovered the separation. When `...Bb4+` follows in the game, `Bd2` preserves the knight's cover of d4 and allows `...Bxd2+ Qxd2`. LC0 preferred `...Qd6` to taking the bishop immediately, preserving a queen recapture on b4 while attacking d4. In the played exchange, the queen should recapture on d2 because the knight still covers d4 and the king retains its castling rights.

`...b5` challenges c4 and frees the c8 bishop. If White accepts both pawn offers in `...b5 cxb5 ...a6 bxa6`, the bishop can take on a6. Removing c4 strongly favored `...b6` instead. After the played `...b6`, long castling places the rook behind the queen on d2. Removing the b2 shelter pawn shifted LC0 to short castling. Once the black bishop develops to b7 and attacks the f3 knight, `Ne5` evades to a square defended by d4 and attacks f7. Removing d4 displaced the knight move.

`Qd3` threatens `Qxh7#` with bishop support if Black passes. The competing queen move to h6 can be taken by the g7 pawn. Moving the bishop away from c2 displaced `Qd3`, and the restored first-block c2 token recovered its lead over `Qh6`. Black's `...g6` blocks the diagonal on a square guarded by both f7 and h7. Moving either the queen or bishop off the diagonal displaced `...g6`.

The nine disagreements at plies 18 through 29 entered the queue fit. All twelve positions were replayed against LC0 and recorded by the dataloader on 2026-12-06.

### Tallaksen–Carlsen d-file play

`Qe3` covers d4 and adds a defender to the knight on e5. `Qg3` covers the knight alone. Removing d4 displaced `Qe3`, and restoring the original first-block d4 token recovered its lead over `Qg3`. Moving the c2 bishop off the queen's original diagonal nearly tied the two queen moves. Both sides prefer the a-rook once only pawns separate the queens on the d-file, keeping the other rook beside the king. Removing the f-pawn strengthened this choice over using the f-rook, which now had an open file.

`dxc5` opens the d-file between the queens, with White's rook behind the queen ready to recapture. Moving either the black queen or the white rook off the file reversed LC0's preference. Black can move the queen out of the attack with `...Qc6`, threatening `...Qxg2#` with bishop support. Moving the bishop away from b7 favored the queen trade, and restoring the original first-block b7 token recovered the lead for `...Qc6`.

In the game the queens trade. Black can then exchange one pair of rooks with `...Rxd3` and take the advanced c5 pawn after `Bxd3`. White's `Rd1` guards the bishop on d3 as Black prepares to contest the file with the remaining rook. Moving that rook onto the file in the probe strengthened White's preference for `Rd1`.

### Tallaksen–Carlsen ending

`f3` blocks the bishop's attack on g2 and prepares a pawn recapture if Black takes the blocker. Removing g2 or moving the opposing rook off the d-file reversed the order of `f3` and `Be2`. `...Kf8` and `...f5` are close at ply 45. With rooks opposed and queens off the board, the kings can head toward the center. `Kf2` also covers f3. After the played `...e5`, `...f5` prepares to recapture on e4 after a central pawn advance. Moving either the black e5 pawn or the white f3 pawn displaced `...f5`.

In the game `...e4` attacks the bishop, and `Be2` preserves both `...Rxd1 Bxd1` and `...exf3 Bxf3`. `Bc2` only preserves the rook recapture. Removing e4 reversed the order of those two retreats. After the rook exchange, `...exf3` clears the diagonal for Black's bishop to recapture. White can avoid that exchange with `f4`. When White takes on e4 in the game, `...Bxe4` safely recovers the pawn.

`a3` backs a possible b4 break against the locked c-pawns, while `...a5` adds a second pawn capture on b4. Removing White's b3 pawn or Black's c5 pawn displaced both flank moves. `g3` then leaves the bishop's diagonal with pawn cover from h2. Removing h2 switched LC0's preference to `g4`. The final `...Ke7` and `Ke3` use the existing king activity rule for minor-piece endings.

The 21 disagreements at plies 30 through 58 entered the queue fit. Carlsen–Brameld ply 47 also entered this fit after the updated ranking initially lost the previously correct `...bxc5`. The dataloader recorded all 29 remaining positions on 2026-12-06. These complete all 59 Tallaksen–Carlsen positions. The game was drawn after `30.Ke3`.

### Carlsen–Nilssen Sicilian opening

After `1.e4 c5`, `Nf3` develops with the option of `d4 cxd4 Nxd4`. Returning the c5 pawn to c7 switched LC0 to `d4`. At the two black roots where LC0 preferred `...e6`, the pawn prepares a recapture after the queen-backed `...d5`. Removing d7 at the second root displaced `...e6`, and restoring the original first-block d7 token recovered its lead over `...e5`.

In the game, `...cxd4` trades the flank pawn before involving the c6 knight. White's `Nxd4` keeps the queen behind the knight, so `...Nxd4 Qxd4` is possible. Moving the queen off the file reversed LC0's preference, and the original first-block d1 token recovered it. After the played `...e5`, `Nb5` evades the pawn and keeps both c7 and d6 within reach. `...d6` supports e5 and lets the f8 bishop recapture if the knight takes on d6 with check. Moving the knight away from b5 displaced the pawn move.

`c4` adds a second pawn's control of d5 alongside e4. Once White develops the other knight to c3, `...a6` chases the b5 knight. `Na3` retreats under pawn cover. Moving the c3 knight back to b1 gave the attacked knight a different retreat, and removing e5 reopened d4. After the played `...b5`, `Nd5` takes the central square and avoids the potential `...b4` fork. `...Nf6` attacks e4, and the queen can retake if White exchanges on f6. The actual `...Nge7` gives Black the option of `...Nxd5` after White bolsters the outpost with `c4`.

The fifteen disagreements entered the queue fit. All eighteen opening positions were replayed against LC0 and recorded by the dataloader on 2026-12-06.

### Carlsen–Nilssen exchanges and the e-file pin

`Nc2` attacks the d4 knight, with `...Nxc2+ Qxc2` available, and `Be3` is close in LC0's ranking. After the played `cxb5`, `...Nxd5` trades the advanced knight and clears the f8 bishop's diagonal. Moving the d5 knight away reversed the preference for the exchange, and restoring its first-block token recovered the lead over the flank capture. The f8 bishop develops to e7 to prepare castling.

`bxa6` escapes the bishop on d7 and opens the f1 bishop's diagonal, so `...Rxa6 Bxa6` would lose the exchange. Returning the d7 bishop to c8 switched LC0 to `Be3`. After the played `Be3`, `...axb5` prevents White from taking first. `Bxd4 exd4 Qxd4` exchanges the knight before placing the queen on d4. At two White roots, `Bxb5` can develop with `...Bxb5 Nxb5` in reserve. Short castling moves Black's king away from the b5 knight's checking entries.

`Be2` prepares short castling while an opposing rook can claim the e-file. After `...Bf6`, `Qd2` leaves the bishop attack and retains a recapture on c3. Moving White's king away from e1 put `Qd3` ahead in the probe. `...Re8+` checks along the open file, and `...Bxc3` offers a queen recapture that would remove cover from the pinned e2 bishop. `bxc3` keeps the queen on d2. In the played line `Qxc3 Bb5`, the bishop adds a second attack on e2. Moving the e8 rook away reversed the order of `...Bb5` and `...Qe7`, and restoring the original first-block rook token recovered the lead.

After White castles, `...Rxe2` takes the bishop under support from b5. When Black's rook later checks on e1, `Qxe1` keeps the a1 rook defending a2. In the last recorded position, `...Qg5` attacks d5 and g2. `...Qf6` is close in LC0's ranking.

Nineteen disagreements and ply 23 entered this fit. Ply 23 preserves `...axb5` after the bishop development rule gives `...Be7` weight at the earlier root. The bishop development rule also gives way when an immediate central pawn advance invites an exchange, preserving `d4` at ply 4. The dataloader recorded all 26 remaining positions on 2026-12-06, completing all 44 Carlsen–Nilssen positions. The game record gives Black the win after the played `22...Bc4`.

## Evaluate games

Run these commands from this directory after installing the [project dependencies](README.md#reproduce). The tests and existing studies use the adjacent workspace dataset. The neural collector also uses the local T1 weights and generated protobuf binding. The predictor and cached-data fit/evaluation can run without loading the network.

Use LC0's top move as a guide. A Python choice that trails by only a few percentage points is generally close enough when its chess reasoning holds up. Use judgment about near-ties and focus new rules on clear tactical or strategic misses. Keep regression tests for important behavior and verifiable continuations.

For just the next move, pass `--best-move` with a FEN, dataset locator or sequence of UCI moves. It uses the bundled queue readout by default and prints just the chosen UCI move. When there is no unique top move, it prints nothing and exits with status 1. Python callers can use `choose_move(board, readout=load_readout("results/queue-readout.json"))` from `reasoning` and `predictor`, respectively.

```sh
python reasoning.py --best-move --moves e2e4
```

```sh
export OPENBLAS_NUM_THREADS=1
python -m unittest -v
python reasoning.py
python reasoning.py --model results/seven-case-readout.json
```

These commands rebuild the bundled models in place. Keep a separate database for each training population. Reuse it to resume collection or rerun just the fit after a code change. Start fresh if removing a locator, since collection only adds samples.

```sh
python corpus.py --db /tmp/lc0-seven.sqlite collect --cases
python corpus.py --db /tmp/lc0-seven.sqlite fit results/seven-case-readout.json
python corpus.py --db /tmp/lc0-seven.sqlite evaluate results/seven-case-readout.json --split train
```

For the queue readout, collect the same seven cases plus the reviewed corrections. Append a reviewed position to [queue-locators.txt](queue-locators.txt) when it needs a correction. The file lists one locator per line. Use a dedicated database because `--for-fit` assigns the entire selected games to training there. The queue uses 80 epochs for the two position heads. Its [policy fit](policy_fit.py) uses SciPy for offline calibration. Each row represents a legal move, with a column for each human-readable rule. A regularized cross-entropy fit uses the whole T1 policy, including the relative ordering of weaker moves. The optimizer has a limit of twice the epoch count.

The ranking pass favors the exact T1 choice and accepts alternatives within three percentage points when shared features make those preferences conflict. It first finds an ordering with a linear program, charging less for a near tie than a clear error. The queue fit uses a target lead of 0.015. This first pass weights the absolute change to each coefficient by the number of candidate moves using it raised to the power 1.5. A second pass tries to maintain the selected winners while minimizing squared coefficient changes plus the variance of score changes within each training board, weighted by T1's move probabilities. It penalizes reversing two plausible alternatives more heavily than changing a negligible candidate. Adding the same score to every move has no effect on the variance. Only features that distinguish moves in the selected rankings can change. If that refinement stalls, the first pass supplies the weights. Run the tests and check the current game's choices after a fit. Identical feature sets or contradictory preferences can still leave an unresolved position. The resulting probabilities are uncalibrated.

For the bundled fit, the final ranking pass uses [selected strategy positions](strategy-locators.txt) plus the two current games' training samples. The ranking pass targets the exact T1 move at reviewed positions from `--rank-file`, including when the runner-up is close. Positions selected only through `--rank-game` retain the three-point tolerance. The union of these selectors also includes history controls for the selected positions. Each requested locator or game must occur in the training split. Without either selector the ranking pass still uses the entire training set. In both modes all training examples contribute to cross-entropy and to the feature reuse counts. This lets older move rankings change as shared rules improve. The model records the number and hash of selected locations and the game selectors under `training.ranking`. Its `exact` entry identifies the subset selected by file.

The bundled fit uses `--repetition-controls` for short cycles and `--fen-controls` for [positions also studied from FEN](fen-locators.txt). The fit clears the move stack and reevaluates both the rules and T1. Each line in `--fen-controls` can optionally include a space and a piece edit in [policy probe syntax](policy_probe.py), such as `master-00021:41 d2f3,f2g3`. Edits on separate lines are independent. The teacher gets a fresh encoding of the edited board, so the policy and the legal moves reflect the same stackless position as the Python rules. The file supplies no expected moves. The fit skips duplicate inputs and any input already sampled in any split. These extra labels affect only the policy. Their count and fingerprint are recorded separately under `training.history_controls` (or `training.repetition_controls` for cycles alone). Both options need the original checkpoint at fit time. Pass `--weights` if it is outside the default location.

```sh
python corpus.py --db /tmp/lc0-queue.sqlite collect --cases
python corpus.py --db /tmp/lc0-queue.sqlite collect --for-fit --pgn ../datasets/lc0-positions/master-games.pgn \
  --locator-file queue-locators.txt
python corpus.py --db /tmp/lc0-queue.sqlite fit results/queue-readout.json --epochs 80 \
  --prioritize-moves --repetition-controls --fen-controls fen-locators.txt \
  --rank-file strategy-locators.txt --rank-game master-00034 --rank-game master-00035
```

To check nearby positions outside the fit, run the [variation probe](variation_probe.py) against the same collection database.

```sh
python variation_probe.py --db /tmp/lc0-queue.sqlite master-00034 master-00035
```

At each labeled root the probe plays T1's highest-ranked move other than the move played in the PGN. Both models predict the reply with the full move history. The probe skips duplicate inputs, inputs already in the label database, finished games and forced replies. It leaves the variations out of the database. Add `--details` to see each root, alternative and predicted reply in UCI notation. The two counts report exact matches and matches within three percentage points, including exact matches. These positions share game prefixes with the fitted examples. Use the separate validation split below to measure transfer across games.

For another sample, `--stride 16` takes plies 0, 16, 32 and so on. The default stride of 1 collects every position preceding a played move. Omit the game limit to read the whole PGN. Re-running collection can extend the sample at a denser stride.

```sh
python corpus.py --db /tmp/lc0-games.sqlite collect --cases
python corpus.py --db /tmp/lc0-games.sqlite collect --pgn ../datasets/lc0-positions/master-games.pgn --limit-games 48 --stride 16
python corpus.py --db /tmp/lc0-games.sqlite fit /tmp/games.json
python corpus.py --db /tmp/lc0-games.sqlite evaluate /tmp/games.json --split validation --largest-errors 5
```

The two evaluation rows compare the training baseline with the fitted readout on the same positions. A split can contain zero positions, especially when collecting only the seven fixtures. The game identifier and ply from the largest-error report locate the full replay. The database retains the key in `games.id`, starting FEN in `games.start`, and space-separated UCI mainline in `games.moves`. `samples` joins each ply to its teacher output in `labels`. The game move is recoverable from the mainline independently of the neural policy.

## Reproduce the activation studies

The single-case and suite runners retain their original CLI and evidence formats, with moves left now included in new position summaries. Use a separate output directory to keep the archived studies available for comparison. The native checks use the workspace CPU binary. [Local engine setup](../README-lc0.md)

```sh
OPENBLAS_NUM_THREADS=1 python experiment.py --out /tmp/lc0-morphy
OPENBLAS_NUM_THREADS=1 python suite_experiment.py --out /tmp/lc0-suite
```
