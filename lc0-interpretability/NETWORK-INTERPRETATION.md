# Interpreting the LC0 network

Start with the exact checkpoint and played history. The instrumented implementation supports the legacy T1 transformer used in the reports. The other checkpoints under `../nets/` can differ in input format, embedding, activations, and heads. Check `Net.format.network_format` and the LC0 loader before adapting the implementation. [Original case](README.md) · [Six-case suite](SUITE.md) · [LC0 loader](../lc0/src/neural/loader.cc) · [BLAS reference](../lc0-cpu-local/src/neural/backends/blas/network_blas.cc)

## From a board to activations

```python
from network import Network, encode, oriented
from position import case_board

board = case_board()  # A chess.Board with the actual game prefix.
net = Network()
out, states, traces = net.forward(encode(board), capture=True)
legal = out.legal_logits(board)
move = max(legal, key=legal.get)
print(board.san(move), out.wdl)
```

- **Input.** `encode` returns `[64, 112]` float planes in oriented square order, with up to eight snapshots and rule-state channels. Use `oriented(square, board.turn)` for both endpoints. Black's ranks are flipped. A FEN alone cannot recover the history. Use the actual PGN prefix for a native parity check.
- **Weights.** `Network` reads gzip protobuf weights. `decode` turns tensors into NumPy arrays under `net.w`. For example, `net.w.encoder[0].mha.q_w` is the first block's flattened query matrix. `linear` reshapes weights to `[out, in]`. The T1 body adds a fixed positional map and square gates, then uses ten attention/FFN blocks with a Smolgen bias in the attention logits. [Schema](../lc0/proto/net.proto) · [Tensor decoding reference](../lc0/src/utils/weights_adapter.cc)
- **Activations.** In a full capture, `states[0]` is the completed embedding, `states[i]` follows block `i`, and `traces[i]` records the next block's attention. `probabilities[head, receiver, sender]` and `values[head, sender, channel]` form each message. Report block numbers from one and head numbers from zero. `forward_from(state, start=i, capture=True)` returns a new list relative to boundary `i`.
- **Outputs.** The policy uses a scaled source-query/destination-key dot product. Use `legal_logits` before normalizing, which also handles move indexing. WDL is for the input side to move. The supported moves-left V1 head projects each square, flattens the result and produces a nonnegative estimate in `out.moves_left`. The root policy pass and independently ranking the children by root-perspective `Q = W − L` can pick different moves. Native `policyhead` and `valuehead` verify these two behaviors without MCTS. [Native modes](../lc0-cpu-local/src/search/instamove/instamove.cc)

## Probe a mechanism

1. **Establish the baseline.** Save the checkpoint hash, dataset game ID, ply, FEN, and replayed UCI prefix. Check native agreement for the unedited position. Record the legal policy, WDL, credible rival moves, and legal replies with exact tactical consequences.
2. **Choose a donor and a control.** Change a chess condition with a small board edit, then try a comparable edit that preserves it. `edit_pieces` replaces only current piece-placement channels and keeps history and auxiliary planes fixed. Use the edited board for legality. Record changes in other tactical geometry and the possibility that synthetic placement disagrees with the history.
3. **Localize, then intervene.** Copy a clean residual state, replace one square with the donor's vector at the same boundary, and resume with `forward_from`. Then use `experiment.edge_patch` to replace one `A × V` contribution in a specific head. This leaves the other terms fixed and does not renormalize them. Use reciprocal patches, weight-only versus value-only swaps, or restore a downstream token to check what carries the effect. [Patch implementations](suite_experiment.py) · [Worked two-edge example](SUITE.md#5-quiet-move-prepares-a-mating-square)
4. **Read the effects.** Compare a fixed target–rival logit margin and mover win log-odds `W_logit − logaddexp(D_logit, L_logit)`. Check the individual logits before attributing a margin change to the preferred move. Label raw comparisons where an edited move is illegal. Fresh passes after actual replies measure continuation behavior. A causal message involving a future square can also carry current-board information. Keep that ambiguity explicit and distinguish a chess proof from a claim about the network's computation.

## Two bishop decisions from the queue

These probes use the T1 checkpoint and full PGN history. Use `dataloader.replay`, `encode(board, repeat_fen=True)` and `experiment.edit_pieces` to replace only the first 12 channels. Directly editing a python-chess board clears its move stack. Encoding that edited board alone changes history too.

| Locator | Target vs rival | Edit | Target prior before → after | Logit margin before → after |
|---|---|---|---|---|
| master-00006:28 | Bxh7+ vs Nxd4 | black bishop g4 to c8 | 79.2% → 2.2% | +5.716 → −3.687 |
| master-00007:56 | Bf8 vs Bxd8 | white rook f1 to d1 | 40.2% → 0.3% | +0.726 → −4.199 |

In Grubert–Carlsen the pin makes Nxd4 expose the queen. Bxh7+ clears the d-file for Qxd4 after Kxh7. Copying just the edited g4 residual after block 4 into the original run flips the margin to −1.425. The final f3 patch alone cuts the margin to +1.703.

In Carlsen–Johansen the threat of Qg7# after Bf8 survives the edit. The distinction is that after ...Rxf8 the reply Qxf8 is mate only with the rook on f1. Copying the edited f8 token after block 5 gives +0.372 and after block 6 gives −0.969. The final f8 patch gives −3.756, while the final e7 patch gives +0.795. No individual direct f1 to f8 attention message swap reversed the choice. This localizes an effect at the destination without establishing that the model enumerates the mating line. The separate rules in [batteries.py](rules/material/batteries.py) let us test each consequence independently.

### Repeating the bishop chase

At `master-00008:87` and `:91` the same side faces the same board after the cycle ...Ba4 Rc4 Bb5 Rc2. The T1 policy changes from 9.25% for ...Ba4 (fourth, behind ...h5 at 25.24%) to 70.15% (first). The following interventions all start with the ply 91 encoding. They retain the same legal moves.

| Intervention on the input planes | ...Ba4 prior |
|---|---:|
| Clear the current repetition flag, column 12 | 58.14% |
| Copy only auxiliary columns 104 onward from ply 87 | 70.38% |
| Copy the most recent three past snapshots, columns 13 through 51, from ply 87 | 9.83% |
| Copy all seven past snapshots, columns 13 through 103, from ply 87 | 10.69% |

Replacing the past snapshots restores ...h5 to first place. The flag contributes, but recent piece placements also affect the ranking. [The cycle rule](rules/repetition.py) uses a repeated board and the preceding moves to propose the start of the same legal cycle. It does not claim that LC0 always seeks repetition.

### A race between mating threats

At `master-00010:72` the top T1 move is Qe6 (28.8%). If Black passes, Qe8+ has only two replies. Kh7 allows Be4# and Bf8 allows Qxf8#. Moving the white rook from f7 to f5 in the current planes drops Qe6 to 3.0%. Moving Black’s pawn from g4 back to g5 raises it to 80.3%. These results suggest competing priorities around both kings.

In the actual game Qe6 abandons the b3–d1 diagonal. At `:73` T1 switches to ...Qxh3+ (64.4%), and the only evasion Kg1 permits ...Rd1#. Putting the queen back on b3 leaves Qxd1 available and cuts ...Qxh3+ to 28.6%. [The queen attack rule](rules/material/queen_net.py) treats the first idea as a conditional threat. [The checking rule](rules/mates.py) verifies the second against every legal reply. This distinction lets the policy reproduce a move that loses even when the answer is a forced mate.

### A knight attack backed by two rooks

At `master-00013:51` T1 gives ...Nd3 75.9%. It attacks b2, f4 and e5. Both captures on d3 can be met down the d-file, either Bxd3 Rxd3 Rxd3 Rxd3 or Rxd3 Rxd3 Bxd3 Rxd3. Moving either rook from the d-file to the e-file drops ...Nd3 to 0.1%. Moving b2 to b4 leaves it first at 48.9%. After all four rooks are gone, ...Nd3 at `:55` has no legal recapture and gets 87.0%.

The following patches compare ...Nd3 with ...Rxd1 at `:51`. The edit moves only the rear rook from d8 to e8 in the current piece planes. Both candidates remain legal. Each entry is the raw logit difference for the knight move minus the rook move.

| Single square exchanged | Original receiving edited state | Edit receiving original state |
|---|---:|---:|
| No patch | +3.623 | −1.638 |
| d8 after block 1 | −1.093 | +2.012 |
| d3 after block 7 | +0.882 | +4.974 |
| d3 after block 8 | −3.117 | +5.072 |
| c5 after block 8 | +3.513 | −1.564 |

The destination state carries a large effect by block 8. This does not establish that the network plays out either exchange. [The knight rule](rules/material/knight_forks.py) checks for an attack on both pawns in a central chain and follows the legal recaptures on the entry square.

### A second defender behind the knight exchange

At `master-00015:20`, Nxe5 Nxe5 Qxe5 permits ...Bxe5. T1 gives Nxe5 0.1%. Moving the black bishop from f6 to e7 in the current planes raises that to 77.1%, while moving it to g7 keeps e5 defended and gives 0.2%. The Nxe5 minus Qe4 logit margin changes from −5.963 to +2.672 with the e7 edit. Swapping just the e5 residual after block 8 gives +1.424. [The capture rule](rules/opening/center_captures.py) checks the queen’s safety after the two knights exchange.

### A double push and the square it crosses

At `master-00015:45` and `:49`, ...h5 attacks the queen on g4. After gxh6 en passant, ...Bxh6 is safe only while White’s bishop on c1 cannot recapture. A knight on d2 blocks that diagonal at ply 45. A rook on e3 blocks it at ply 49. Opening the diagonal in the current planes reduces T1’s ...h5 prior from 33.6% to 2.4% and from 29.2% to 4.8% respectively. At `:43` the diagonal starts open. The ...h5 prior rises from 2.1% to 26.6% if the knight moves from f3 to d2 and to 29.5% if the rook moves from e2 to e3.

The table reports the ...h5 minus ...a5 logit margin. Each patch replaces the contribution from **h6 to h5 in block 10, head 1** (blocks numbered from one, heads from zero). The reciprocal column puts the original contribution into the edited run.

| Current-plane edit | Original | Edited | Full patch | Weight only | Value only | Reciprocal |
|---|---:|---:|---:|---:|---:|---:|
| Knight d2 to f3 | +1.122 | −1.545 | −0.716 | +1.121 | −0.720 | +0.067 |
| Rook e3 to e2 | +0.150 | −2.037 | −1.576 | +0.156 | −1.566 | −0.119 |

The attention weight already exceeds 95% in both versions of each position. The value carries the difference. Moving the g5 pawn to f5 removes en passant on h6 and reduces the absolute effect of the full patch to 0.014 and 0.020. That control also changes other pawn attacks.

Across the first 15 master games, 876 distinct encoded inputs admit 2,760 legal double pushes. The mean weight on the skipped square at the push destination in this head is 46.91% for the 173 pushes allowing a legal en passant reply and 11.00% for the other 2,587. The difference is the largest of the heads in this sample. That association and these two interventions leave open what other moves use the same head. [The Python rule](rules/flank/advanced_g_pawn.py) explicitly checks the en passant capture, the bishop reply and possible recaptures.

Reproduce the two interventions with `python en_passant_probe.py`. Add `--games 15` to repeat the attention survey.

### Using a future checking square to choose a knight move

In Carlsen–Johansen, `master-00016:56`, Qe8+ forces ...Bd8. At `:58` the knight move Nc5 attacks the queen on a4 and covers d7. Of Black’s 22 legal replies, 16 allow an immediate queen capture with no recapture on that square. The other six allow Qd7+ Kb8 Qxd8+ with no recapture. [The interposition rule](rules/material/forced_interposition.py) verifies the branches and [the tests](tests/test_johansen_return.py) check their coverage.

The e6 pawn blocks Black’s f5 bishop from d7. Moving that pawn to e5 in the current planes drops Nc5 from 60.1% to 10.6%. At `:60` after Nc5 Qa3, the same edit drops Qd7+ from 75.5% to 0.2%. Black can now play ...Bxd7. The pawn edit also changes other captures, including fxe5 at ply 58.

[Run the probe](knight_tempo_probe.py) with `python knight_tempo_probe.py`. Each patch swaps one attention contribution, leaving all other contributions in the same layer fixed. The early message is f5 to d7 in block 2, head 4. The late message is d7 to c5 in block 10, head 0. All numbers are raw logit differences.

| Moves compared | Original | Pawn edited | Early patch | Late patch | Reciprocal late patch |
|---|---:|---:|---:|---:|---:|
| Nc5 minus Ng5 at ply 58 | +0.964 | −0.489 | +0.535 | −0.609 | +0.876 |
| Qd7+ minus Qf8+ at ply 60 | +4.657 | −4.994 | −0.841 | | |

At ply 58 the late patch changes the margin by −1.573. Repeating the comparison with the bishop on g6 instead of f5 changes it by +0.022. Moving only the black queen from a4 to a3 in both inputs reduces that effect to −0.052. Moving only the white queen from e8 to h5 reduces it to −0.030.

The early message contributes to this effect. Patching the original run with just the late message produced by the early patch gives +0.683. Restoring the original late message in the early-patched run gives +0.786. The effect on Nc5 thus depends partly on information reaching d7 well before the final layer. These interventions do not establish that the network enumerates the 22 continuations.

### Which defender matters after the knights exchange?

At `master-00017:19`, ...Nxe4 Nxe4 Bxe4 Rxe4 would lose a minor piece for a pawn. Moving the e1 rook to f1 in the current planes raises ...Nxe4 from 0.2% to 86.6%. Moving the rook up its file to e2 or e3 keeps it at 0.2%. With the f1 edit the ...cxd4 minus ...Nxe4 logit margin changes from +6.039 to −3.415. Patching the original run with just the edited e4 residual after block 3 yields −0.862. The equivalent c3 and b7 patches both give +6.043 to three decimal places. The fitted Python choice changes from ...cxd4 to ...Nxe4 with the f1 edit.

At `:37` the same capture is again at 0.2%. This time either moving the e1 rook to a1 or moving the g2 bishop to f1 makes ...Nxe4 the first choice, at 38.0% and 49.6% respectively. The [local exchange calculation](rules/geometry.py) allows either player to stop and recomputes the legal captures after each removal. In both edits Black can now keep the pawn gain through a five-ply exchange. The [tests](tests/test_badea.py) check these changes. The fitted readout at the time of this investigation still slightly preferred ...g6 on these two edited boards. The residual experiment establishes an effect at the capture square, leaving open how T1 weighs the remaining defenders.

### Comparing two Sicilians with different coverage of e5

At ply 9 of `master-00012` and `master-00018`, only the black d- and e-pawns differ on the board. The d6 pawn guards e5 directly. With pawns on d7 and e6, the d-pawn can back ...Nc6 and the knight can respond to e5 with ...Nxe5. [The knight rule](rules/opening/sicilian_knights.py) checks that legal continuation. The two games have different histories.

For each row, copy just the other game's 12 current piece planes into the original input. The table shows the ...Nc6 minus ...a6 logit margin. The last two columns replace only the indicated square's residual after block 6 with its value from the edited run. Since Black is moving, use `oriented(square, chess.BLACK)` to index the residuals.

| Original game | Original | Other pawn placement | e5 patch | b5 patch |
|---|---:|---:|---:|---:|
| 12, d6 and e7 | −0.623 | +2.935 | +1.213 | −0.647 |
| 18, d7 and e6 | +3.577 | −0.582 | +0.950 | +3.390 |

The e5 patch reverses game 12's first choice. In game 18 it closes much of the gap while leaving ...Nc6 first. Information at e5 thus affects the comparison, though the intervention does not isolate a unique concept encoded there.

### Pawn support and the choice of a one- or two-square advance

At `master-00019:14` the b3 pawn can replace White's c-pawn after c4 dxc4. Returning the b-pawn to b2 in the current planes switches T1 from c4 to c3. The c4 prior falls from 40.5% to 2.4%. The c4 minus c3 logit margin changes from +1.880 to −2.467. Replacing the b3 → c4 message alone in block 5, head 0 gives −0.254. Replacing only the c4 residual after that block gives −1.477, compared with +1.464 for c3 and +1.933 for c2. Moving the h6 pawn to h7 instead leaves c4 first at 47.5%. The [pawn-chain rules](rules/opening/caro_kann.py) check which advance has b-pawn support and verify the recapture after the central exchange.

At `master-00020:9` the four knights are out and both c-pawns have advanced two squares. Black can play ...d5 cxd5 Nxd5 Nxd5 Qxd5. T1 prefers ...d6 at 44.2%. Returning White's g2 bishop to f1 switches the top move to ...d5 and leaves ...d6 at 2.5%. The ...d6 minus ...d5 margin goes from +1.790 to −3.242. Patching the original run with the edited d5 residual after block 9 gives −1.786. The same patch at d7 gives +1.569. The [English Opening rules](rules/opening/english.py) recognize the difference in development. Swapping the side-to-move input plane alone left the leading choice unchanged at each of plies 6–13.

### A queen behind a pawn that can move with tempo

At `master-00020:48` the g5 pawn sits on both queens' diagonals. Each queen is screened by its e-pawn. After Nxg5, either ...e6 or ...e5 uncovers an attack on the knight. White has e4, attacking the bishop on f5 and simultaneously revealing the queen's defense of g5. The [rule](rules/material/knight_and_queen_diagonals.py) checks both clearances and the legal Qxg5 Qxg5 sequence. At ply 44 the [counterattack](rules/material/pawn_counterattack.py) also checks 36 immediate replies to g4. In the line ...hxg5 gxf5 both ...Bxf5 and ...gxf5 allow Nxg5.

Moving White's queen from d2 to e2 drops Nxg5 from 42.6% to 6.6%. The Nxg5 minus Rbc1 margin falls from +0.696 to −0.156. Copying just the edited g5 residual after block 9 gives −0.361, compared with +0.709 for e3. Moving the queen to d1 instead also removes the diagonal defense, yet Nxg5 stays first at 17.9%. Other factors influence the ranking.

To test the continuation, replay Nxg5 e6 e4 from the original position and each edit. Preserve the earlier snapshots and replace the piece planes of each new snapshot from ply 48 onward with its edited counterpart. T1 chooses ...Bf6 in the original line and ...Qxg5 with either queen edit (92.0% with Qe2 and 92.4% with Qd1). This supplies a concrete control for the legality of the defending recapture. It leaves open how much of the continuation T1 represents at the root.

### Who can recapture on c2 in Carlsen–Hermansson?

In `master-00021:39`, White's knight on d2 blocks the queen on f2. Black can play ...Rxc2 Rxc2 Qxc2. At `:41` Black can take either rook, and only the rook on c2 attacks Black's queen. Move the knight from d2 to f3 in the current planes, keeping the history fixed. White can now finish the exchange with Qxc2. Moving the white queen off the rank to g3 as well removes that defense.

| Black capture | Original | Knight on f3 | Knight on f3 and queen on g3 |
|---|---:|---:|---:|
| ...Rxc2 at ply 39 | 76.4% | 14.9% | 87.3% |
| ...Qxc2 at ply 41 | 73.8% | 0.4% | 70.1% |

Run `python queen_line_probe.py` to reproduce the [interventions](queen_line_probe.py). Compare the capture with ...Rfc8 at ply 39 and ...Qxa1+ at ply 41. Each patch below starts from the original run and takes the indicated contribution from the run with the knight on f3. Entries are capture minus alternative logit margins. The two individual messages and the full head output are from block 2, head 3. The residual is taken just after that block.

| Ply | Original | Knight on f3 | d2 → c2 | f2 → c2 | Head at c2 | Residual at c2 |
|---|---:|---:|---:|---:|---:|---:|
| 39 | +1.759 | −1.083 | +1.709 | +0.930 | +0.342 | −1.305 |
| 41 | +1.350 | −5.313 | +1.338 | −2.799 | −5.258 | −5.624 |

At ply 41 the attention weight from f2 to c2 increases from 0.046 to 0.241. Swapping this single contribution reverses the preference. With the queen on g3 in both inputs, the same patch changes the margin by less than 0.002. At ply 39 the f2 patch alone has a smaller effect. In both positions the reverse patch into the open line leaves the capture behind. The result supports a role for the queen's line to c2 without establishing that this head computes all the exchanges.

The [rules](rules/material/queen_on_seventh.py) check legal recaptures and whether both a rook and queen defend the knight. The [tests](tests/test_hermansson.py) change the defenders and also move the exchange to e5 with a pawn as the blocker. At ply 40, Nc4 opens the queen's line with tempo. Both captures of the knight allow profitable queen captures. Black can instead play ...Rxf2 Nxb2 Rxb2. The rule makes no claim that Nc4 forces a win.

### How much carries over through Carlsen–Hermansson?

I compared the move features in the queue readout with revision `b004616`, the starting point before game 6. For each of the 1,457 plies in games 1–21, I recorded every feature emitted for a legal move, regardless of score. Positions are distinct by piece placement, turn, castling rights and legal en passant square. This ignores history for counting duplicates. The actual predictions use the game history.

| New move features | Total | Seen in one position only | Seen in multiple games | Matched T1's top move in multiple games |
|---|---:|---:|---:|---:|
| Games 6–21 | 744 | 367 | 197 | 91 |
| Game 21 alone, relative to `75fe4b8` | 36 | 19 | 2 | 0 |

One function may emit multiple features. The [central pawn capture attacking a knight](rules/material/pawn_tempo.py) fired in 11 games and matched T1's top move in nine. The [queen-backed bishop skewer](rules/material/rook_and_queen_attack.py) introduced for Bh5 in game 11 correctly picked Bb6 in game 13 before fitting on that game. The two game 21 features seen in earlier games nominated other candidates there. A match alone does not establish that the rule makes the final prediction.

For a separate check, replay each game 6–21 with the last committed version before work on that game. In order, the revisions are `b004616`, `2726535`, `190b36e`, `f43631e`, `6ec683b`, `6d4d0bb`, `17c28d0`, `8ed358f`, `c3fc28e`, `6c0190f`, `1ebdeb0`, `7576428`, `f92ac82`, `c674440`, `f62c9ef` and `75fe4b8`. Use each revision's own rules and queue readout. Count a tie with no unique prediction as a miss. Exclude positions already seen earlier in the queue, including repeats within the same game. On the remaining 1,111 positions these versions picked T1's top move 180 times, compared with 136 for the fixed starting version. They gained 57 matches and lost 13. This measures transfer within the reviewed sequence. The rule changes and readout refits both contribute.

### Hitzgerova–Carlsen, Berlin development

At `master-00022:6` T1 castles (74%). After the knight takes e4, T1 selects Re1 (76%) and answers ...Nd6 with Nxe5 (78%). The [development rules](rules/opening/spanish_development.py) verify the immediate rook chase. In the played Qe2 line the queen guards e4 but blocks the rook. Black's bishop can attack f2 through d4 or reinforce e5. The Bc5 minus Bd6 logit margin is +1.91 at ply 7 and −1.84 at ply 9 after ...a6 Ba4. Undoing just ...a6 in the current planes at ply 9 gives +0.61. The rule checks the availability of a supported ...b5 chase against the bishop attacking the sole knight defender. That is one interpretation of the joint effect of the two moves.

At ply 16 d4 minus d3 is +1.79. Returning c3 to c2 gives −3.96 and returning Qe2 to d1 gives −1.33. The c-pawn can replace the d-pawn and the queen guards e4. At ply 20 a4 joins the queen against b5. By ply 24 T1 prefers dxe5 to axb5 (+0.73). Returning the knight on a5 to c6 restores ...Nxe5 and reverses the order (−0.89). In the unedited position T1's next two choices are ...dxe5 and Rd1, attacking the queen. All board edits here keep the past snapshots and auxiliary planes fixed.

### Why retreat a knight to e1?

The same knight can play Ne1 at four successive White roots in Hitzgerova–Carlsen. From e1 it can go to d3, attacking the bishop on c5 and both b4 and e5. One continuation in the T1 policy is Ne1 Bxd5 Rxd5 Nb7 Nd3 at ply 54. The [route rule](rules/material/knight_routes.py) checks for a guarded fork square and a safe route after a pass. It does not assume the opponent will allow the maneuver.

Run `python knight_route_probe.py` with the local T1 checkpoint. The entries are Ne1 minus Nh4 logit margins. The two middle pairs compare a current-board edit with replacing just the d3 → e1 message from the edited run in block 10 head 0. I chose the head after scanning that edge across blocks and heads at ply 54. The last column uses the message from a control edit h3 → h2.

| Ply | Original | Bc5 → a7 | Message | b4 → b5 | Message | Control message |
|---|---:|---:|---:|---:|---:|---:|
| 50 | 4.083 | 0.348 | 2.349 | 0.302 | 2.430 | 4.022 |
| 52 | 3.792 | −0.082 | 2.432 | −0.040 | 2.452 | 3.753 |
| 54 | 2.141 | −0.321 | 1.139 | −0.427 | 1.178 | 2.108 |
| 56 | 2.280 | −0.387 | 1.296 | −0.747 | 1.224 | 2.264 |

Blocking d3 with a white pawn at ply 54 gives −0.157 and swapping its message gives +0.960. This supports a contribution from a future destination to the current choice. The single message leaves Ne1 ahead in all four positions. The roots share most pieces and are closely related.

### A check before recapturing

After the played Nh4, ...g6 chases the knight once it reaches f5. Qg4 pins the g-pawn, ...Kh8 unpins it, and Nh6 opens the queen diagonal. At `master-00022:62`, moving the rook from d8 to e8 changes Nh6 minus Nfe3 from +0.89 to −4.42. In the actual ...Qxg4 position T1 prefers Nxf7+ (88%) over Nxg4 (6%). The knight forks king and rook, with hxg4 available after either king move. Returning h3 to h2 removes this resource and changes Nxf7+ minus Nxg4 from +2.62 to −0.88. The [intermezzo rule](rules/material/knight_intermezzo.py) verifies both branches. It does not claim that White wins a rook. After ...Kg7 hxg4, T1 selects ...Kxf7.

### The fork defense and the outside passer

At ply 75 the code originally chose ...Nh6 to guard f5 against Nf5+, forking king and rook. The pawn on g6 can already answer ...gxf5. Moving it to g5 changes the ...Nh6 minus ...c6 margin from −4.50 to +0.22, with ...Kf8 first overall. The [fork defense](rules/defense/knight_fork.py) now checks whether a pawn already answers all the jumps. At ply 77 the same edit barely affects ...Nh6 versus ...Ra8. The bishop now attacks the rook on c8. Returning White's passed pawn to a4 reverses ...Ra8 versus ...Rc7 at ply 77 and ...Ra7 versus ...Rc5 at ply 81.

At ply 80 Nxd5 attacks a bishop on c3 and a rook on c7. Moving either target away reduces the Nxd5 minus Bxd5 margin from +1.68 to +0.80 or +0.76. Moving both away gives −1.40. At ply 82 Nxc3 allows bxc3 Rxc3. Moving the rear rook from c1 to d1 reverses Nxc3 versus Ra2 (+0.28 to −2.22). In the game the a-pawn goes one step further and T1 puts Ra2 just ahead of Nxc3. The [center](rules/material/queenless_center.py) and [passed pawn](rules/material/passed_pawn_files.py) rules share this ending.

### Carlsen–Caoili, an attacked knight can fork before it falls

At `master-00023:9` T1 prefers ...Qc7 to ...Nc6 by 3.36 logit units. Returning a6 to a7 permits a knight jump to b5 without ...axb5 and reverses the order (−3.22). The [opening rules](rules/opening/sicilian_diagonals.py) check both Ndb5 and Ncb5. Later, White's bishop on d3 screens the queen's defense of d4. At ply 14 Be2 permits ...Bxd4 Qxd4 Qxd4 Bxd4. Moving the queen from d1 to b1 changes Be2 minus Nce2 from +1.30 to −0.91.

At ply 23 Black could take a knight on d4 immediately. But ...exd4 Qxg4 would give up Black's own knight. T1 plays ...Nxf2 first, attacking the queen and bishop. After Rxf2, ...Qxd4 pins the rook. The [fork rule](rules/material/knight_fork_exchange.py) tests the exchange on g4 after ...exd4. It chooses the direct capture when the knight is safe. Run `python fork_escape_probe.py` for current-board edits keeping the history fixed. None of the edited boards entered the fit.

| Current position | ...Nxf2 minus ...exd4 | Swap d1 → g4 into original | T1 and Python |
|---|---:|---:|---|
| Original | +1.972 | +1.972 | ...Nxf2 |
| Queen d1 → h1 | −4.752 | −5.088 | ...exd4 |
| Add white pawn e2 | −6.141 | −3.525 | ...exd4 |
| Pawn d7 → d6 | −6.075 | +1.999 | ...exd4 |
| Also bishop c8 → b7 | +3.152 | +1.985 | ...Nxf2 |

The queen on h1 still gets forked on f2. Both the queen move and the blocker remove White's diagonal attack on the knight. Replacing just the block 2 head 4 message from d1 to g4 reverses the original decision in both cases. I selected this head after testing the eight heads at this edge with the queen moved to e1. Advancing d7 instead frees the c8 bishop to defend the knight. The d1 message changes little in that case, even as the full policy reverses. Taking the bishop off the defense restores the preference for the fork.

### Rooks and the recurring f-file pin in Carlsen–Caoili

At plies 30, 32 and 34 Bc4 adds direct pressure on f7 while Black's queen on b6 pins the f-rook. At ply 36 Bb4 clears the a-file, allowing ...axb5 Rxa8 Qxa8 Bxd6. Bc3 clears the file too but after Bxe5 Black has ...dxe5. At ply 40 Rc7 attacks the queen with bishop cover. Moving the bishop on a5 to d2 reduces Rc7 minus Rxf7 from +5.04 to +0.10. Replacing just the c7 residual after block 8 gives −2.12, compared with +5.22 for c4. After ...Qa6 Bd2 the preferred ...Qb6 attacks c7 and restores the f2 pin. [F-file rules](rules/material/rook_on_f_file.py)

White's queen on h4 supports Rxf6 at plies 52 and 56. Moving it to g3 reverses both comparisons, against Bh6 (+0.34 to −3.57) and h3 (+2.10 to −2.10) respectively. After ...Qa7+ T1 chooses Qf2 with the option of ...Qxf2+ Rxf2 Rxf2 Kxf2. In the played Kf1 line, ...Qe7 attacks the rook on f6 in front of its queen while covering Black's rook on f7. Moving the h4 queen to h3 reverses ...Qe7 versus ...Rxf6+ from +2.49 to −5.29. The [exchange rules](rules/material/f_file_exchanges.py) check the recaptures and the relative pin.

### Petrov–Carlsen and the delayed knight tempo

In the Alapin at `master-00024:3`, T1 follows ...Nf6 with e5 Nd5 d4. White's c3 pawn prevents Nc3 against that knight or against the queen after the played ...d5 exd5 Qxd5. Moving c3 back to c2 changes ...Nf6 minus ...d5 from +1.44 to −0.98. Once both c-pawns have exchanged on d4, T1 favors Nc3, attacking the queen. At ply 15 ...Qd7 keeps pressure on d4, covers c6 and allows long castling. Putting the g4 bishop back on c8 changes ...Qd7 minus ...Qd8 from +2.47 to −2.25.

The played ...Bb4 pins the knight. T1 castles to release the attack. At ply 17 ...Qa5 lines up behind the pinning bishop. Returning b4 to f8 changes ...Qa5 minus ...Qd7 from +1.35 to −1.67. After a3 the same diagonal makes ...Bxc3 bxc3 Qxc3 possible. Returning a3 to a2 reverses ...Bxc3 versus ...Nf6 (+1.33 to −2.00). The [Alapin rules](rules/opening/alapin.py) check the pin, the alignment and the recaptures separately.

### When the bishop can trade with tempo

At `master-00024:22`, 24 and 26 the Four Knights pattern favored Ne5, with ...Nxe5 dxe5 attacking the remaining knight. T1 instead answers Ne5 with ...Bxe2 (58%, 53%, 50%). Vacating f3 lets that bishop exchange with tempo on the queen. The [knight rule](rules/opening/four_knights.py) checks for the intervening trade. In the first two positions T1 wants the b-file rook to use the loose pawn on b7. With the queen on c7 guarding b7 and attacking h2, T1 wants h3.

After h3, T1 slightly prefers ...Bf5 to ...Bh5 (+0.18). Moving the supporting pawn from e6 to e5 gives −2.71. The rook can capture on f5 but ...exf5 would win the exchange. If Nh4 chases the bishop, the knight vacates the diagonal from e4 to g2 and T1 prefers ...Be4 to ...Bg6 by +2.00. The [bishop rules](rules/flank/bishop_and_shelter.py) verify the route, the attack from e4 and the two pawn recaptures after the played ...Bg6 Nxg6. T1 gives ...hxg6 90%, leaving the f-pawn in front of the rook.

### Opening the c-file without losing b7

At `master-00024:33` T1 prefers ...Rac8. After ...a6 Rc5 Nd7 Rg5 the choice flips to ...Ne7. The following edits change only the current piece planes. Both candidates stay legal. The numbers are T1's ...Ne7 minus ...Rac8 logit difference.

| Starting ply | Original | Move only rook | Move only second knight | Move both |
|---|---:|---:|---:|---:|
| 33, Rb5 → g5 and Nf6 → d7 | −5.15 | −0.70 | −4.87 | +0.62 |
| 37, Rg5 → b5 and Nd7 → f6 | +1.00 | −4.96 | −0.23 | −4.66 |

In the second row, edits placing the rook on b5 also restore a6 to a7 to avoid ...axb5. Moving only a6 to a7 gives +0.89. At ply 33 T1 answers ...Ne7 with Rxb7 (78%). The knight leaves the f3 bishop's diagonal, so ...Qxb7 allows Bxb7. At ply 37 replacing just the b7 state after block 6 with the one from the rook edit changes the original +1.00 to −1.54. The [clearance rule](rules/material/fifth_rank_rook.py) checks for profitable captures on the newly exposed diagonal, even if a different attacker takes first. It also checks the knight's coverage of the rook entry and the queen's new target. The test with the second knight beside the pawn is an empirical approximation. No single swap of the f6 state explained the whole change.

### The same bishop matters on both sides of the queen trade

Run [diagonal_recapture_probe.py](diagonal_recapture_probe.py) with the fitted readout. At ply 42 White can take b7 because ...Qxb7 Bxb7 attacks the c8 rook. At ply 43 T1 prefers ...Qxc3, which attacks both the defender on f3 and the bishop on c1. Moving only c1 to d2 changes ...Qxc3 minus ...Nf5 from +0.41 to −5.16. [Queen trade rules](rules/material/third_rank_invasion.py)

| Current edit | Qxb7 minus Bd2 | Patch f3 → b7 | ...Qxc3 minus ...Qxb7 | Patch f3 → b7 |
|---|---:|---:|---:|---:|
| Original | +0.377 | +0.377 | +0.752 | +0.752 |
| Bishop to e2 | −4.345 | −0.860 | −6.265 | −0.477 |
| White knight on f3 | −5.665 | −0.672 | −5.911 | −0.587 |
| White pawn on e4 | −5.759 | +0.330 | −5.611 | +0.006 |
| Black pawn on d5 | −5.837 | −0.782 | −5.346 | −0.094 |
| Bishop to g2 | +2.149 | −0.784 | −3.424 | −0.464 |
| Bishop to e4 | +1.262 | −0.932 | −1.489 | −0.501 |

Each patch replaces one contribution in block 2 head 4 in the original run. The same head was involved in the d1 → g4 fork probe. Moving the bishop along its diagonal preserves the full network's preference for Qxb7 even though the patch from the now empty f3 square reverses it. Blocking e4 has a large effect that the single message misses. The code checks the legal recapture from any square. When the trade is unavailable, the rook behind the queen on c7 matters. With a black pawn on d5, moving the rook from c8 to a8 reverses Bd2 minus Bf4 (+2.38 to −2.73). After Bf4 Qxc3 Qxc3 a rook on c8 can recapture. Bd2 covers c3 itself. Two edits still give different first choices at this revision, c4 versus Bd2 with Be2 at ply 42, and ...Nf5 versus ...Qxb7 with Be4 at ply 43.

### Bishops on the rook's file

At ply 45 moving Bc1 to d2 allows Bxc3 and reverses ...Rxc3 minus ...Rc7 (+1.81 to −5.02). Moving it to f4 keeps ...Rxc3 first. At ply 47 ...Rb3 attacks the b7 bishop. After the played ...Rxa3 Bb4 the same move lines up both bishops. Moving b7 to g2 reverses ...Rb3 minus ...Ra4 at ply 49 (+3.11 to −0.76). At ply 48 moving the rook from f8 to e8 had reversed Bb4 versus Ra5 (+1.27 to −2.60), removing the pin on the e7 knight. After Bxe7 the two rooks can attack both bishops with ...Re8. Moving e7 to d6 reverses ...Re8 versus ...Rxb7 (+2.14 to −3.59). [Bishop pair rules](rules/material/paired_bishops.py)

### Rook exchanges and the pawn race in Petrov–Carlsen

At `master-00024:54` and 56 T1 offers Rb5 with ...Rxb5 Bxb5. At ply 54 Rb5 minus d5 changes from +0.13 to −3.88 with Ba5, while Be2 retains the recapture and gives +0.75. At plies 64, 68 and 70 a similar exchange on c8 is possible because Ba6 covers c8 too. Moving the bishop to a5 reverses Rc8 versus Rc4 (+0.23 to −0.33), Rc8+ versus h4 (+0.33 to −4.29) and Rc8+ versus Rc5 (+0.66 to −3.07). In contrast, the earlier ...Re8 position at ply 58 allows Rxe8+ Nxe8. Moving the f6 knight to d7 instead changes Rgc5 minus Rxe8+ from +0.20 to −6.06. Doubling offers ...Rxc8 Rxc8+.

The previous c-file invasion rule kept selecting Rc6. The e6 pawn has pawn cover here. At ply 66 transferring f7 to d5 changes Rc6 minus h4 from −3.33 to +5.56. In the earlier game at `master-00020:79` adding pawn cover on f2 changes ...Rc3 minus ...Qa7 from +0.66 to −0.82. The [invasion rule](rules/material/third_rank_invasion.py) checks for that cover.

At plies 65 and 67 h3 → h4 reverses ...g5 versus ...Ne4 (+0.23 to −2.28) and ...g5 versus ...Ne8 (+0.30 to −2.48). At ply 66 T1 plays h4 itself, enabling ...g5 hxg5. Moving Rc4 to c5 where the rook already covers g5 changes Rc8 minus h4 from −1.04 to +1.23. Moving back to c4 at ply 64 changes it from +1.34 to −0.90. This is a partial explanation. Moving the rook to c3 at ply 66 also favors Rc8 (+0.44).

At plies 77 and 87 ...Ne4 attacks f2 and g3, joining the rook on b3. Relocating f2 to a2 makes ...Rxg3 the top choice and reverses ...Ne4 versus ...Rb2+ from +0.13 and +0.22 to −4.45 and −4.62. The [ending rules](rules/rook_and_minor.py) use legal exchanges, checks and pawn coverage across these positions.

### Local exchanges, recaptures and history

Across the first 24 master games (1,698 roots), T1 chose an immediate recapture in 153 of the 188 positions offering one with nonnegative material balance on that square. Of the 15,301 moves losing material in the destination exchange, 41 were T1's first choice. These counts use legal captures on the square, with either player allowed to stop. They motivate [shared tactical features](rules/material/exchange_balance.py). They do not establish that T1 calculates the full exchange tree.

To separate move history from current attacks, take roots with just one such recapture and more than eight legal moves in game and ply order. Sample 56 with Python's random.Random(27).sample. Replace each of the seven past 13-plane snapshots with the current one and retain the auxiliary planes. The mean T1 prior for the recapture falls from 60.2% to 54.1%. It leads in 39 original and 38 edited positions. At `master-00013:53` the prior falls from 92.5% to 52.3%. The Python feature checks the actual previous capture when history is available.

Three current-board controls distinguish material gain from a single exchange of attackers.

* At `master-00005:6` Nxd4 minus Bb5 is +5.84. Moving Qd1 to b3 reverses it to −1.92. With the queen behind the knight, Nxd4 Nxd4 Qxd4 already wins the pawn. The bishop pressure on the sole defender is relevant when the pawn cannot be taken profitably.
* At `master-00004:36` dxc5 minus d5 is +2.37. The advance allows ...exd5 cxd5 Qxd5 Qxd5 Rxd5 Rxd5 Bxd5. Moving e6 to e5 removes that sequence and reverses the margin to −1.16.
* At `master-00019:70` Kh2 barely leads Rxf1 (+0.02). After Rxf1 Qxe3+ the rook no longer covers the queen. Replacing the queen with a bishop changes the margin to −3.18. Moving the attacking queen from d4 to d5 gives −4.19.

At `master-00014:76` both Rdf1 and Rb1 save the rook. Rdf1 leads by +0.19. Adding one white pawn on f2, f3 or f4 changes that margin to −0.14, −0.22 or −0.19. Rb1 becomes first each time. The rook escape feature checks for a file free of pawns.

### The pawn chain and the delayed recapture in Carlsen–Lahlum

At `master-00025:7` ...Qb6 and ...Nc6 are within one point. Moving b2 to b3 changes ...Qb6 minus ...Nc6 from +0.03 to −2.39. With the queen on b6, ...Nc6 attacks both d4 and e5. At ply 9 returning c3 to c2 changes ...Nc6 minus ...cxd4 from +3.73 to −0.03. At ply 10 White prepares b4 with a3. Returning the queen or knight to its original square changes a3 minus Be2 from +0.69 to −0.26 or −0.23.

At ply 11 ...Nh6 allows Bxh6 gxh6 on the way to f5. Moving g7 to g6 changes ...Nh6 minus ...Bd7 from +0.29 to −1.21, with ...Bg7 first. At ply 12 Bd3 contests f5. Returning the knight to g8 reverses Bd3 minus b4 from +0.61 to −0.39. After the played b4 the c-pawn takes on d4 under queen and knight cover. [Chain rules](rules/opening/advance_front.py)

At ply 14 T1's first choices in sequence are b5 Na5 Bxh6 gxh6 cxd4. The knight on c6 and queen on b6 both guard d4. The [intermediate move](rules/material/delayed_recapture.py) chases one defender and leaves time for an exchange of the other knight before recovering the pawn. The rule checks that the opponent cannot profitably take the trading bishop immediately, which matters when it starts on e3.

```sh
python policy_probe.py master-00025:14 b5 cxd4 h6g8 c1b2 c1d2 c1e3 b6d8 c6b8 f1e2 --patch 2 h6 --model results/queue-readout.json
```

With the knight moved from h6 to g8, b5 minus cxd4 changes from +0.695 to −2.947. Inserting that edited h6 state after block 2 into the original changes the margin to −4.209. The reciprocal swap recovers only part of the gap (−1.437). Other edits have little effect through this one token. Moving the c1 bishop to d2 keeps b5 first. Moving it to b2 or e3 puts cxd4 first. So does returning the queen or c6 knight to its starting square. All six changes agree on the top move in Python and T1. With Be2 instead of Bf1 both still prefer b5 over cxd4, but T1 now puts Bxh6 ahead of both.

### When the knight trades for the bishop

At `master-00025:17`, ...f6 exf6 gxf6 challenges the head of the chain with two knights already pressing the base. Move Bf1 to d3 and the bishop attacks the f5 knight. Now T1 chooses ...Nxe3 fxe3, trading the knight with tempo on the queen. An inserted bishop on c2, pawn on g4 or knight on h4 gives the same switch. On e2 the bishop does not attack f5 and T1 keeps ...f6. At ply 19 the same edits work in reverse.

```sh
python policy_probe.py master-00025:17 f6 Nxe3 f1d3 f1e2 c2B g4P h4N --patch 2 d3 --model results/queue-readout.json
python policy_probe.py master-00025:19 Nxe3 f6 d3f1 d3e2 d3e2,g4P --patch 2 d3 --model results/queue-readout.json
```

The d3 swap in the first experiment changes +1.37 to −2.01, compared with −4.25 for the entire edit. In the second experiment moving the bishop to f1 changes +3.03 to −1.59, and the d3 swap alone takes the original to −0.02. The [pawn break](rules/opening/advance_front.py) and [knight exchange](rules/material/knight_captures.py) follow the attack relation. Moving the c6 knight to b8 or g7 to g6 at ply 17 also reverses the pair. In those controls Python agrees on the pair and prefers another move overall.

At plies 18, 24 and 26 the network's continuations repeatedly include Nc3, Na4 attacking Qb6 and Nc5 under b4 and d4 cover. Moving the queen to c7 displaces Nc3 in all three. At ply 23 ...Bd7 Nc3 Rac8 clears the c-file for the rook and guards e6. Moving Ra8 to b8 reverses ...Bd7 versus ...f6 from +0.60 to −0.10. At ply 27 the same edit reverses ...Bd7 versus ...g6 from +0.44 to −0.19. [Open file rules](rules/opening/open_c_file.py)

At ply 25 ...Bxf6 adds pressure on d4, defended by Nf3. ...Rxf6 can also recover the pawn. Moving the knight to g5 or h4 changes ...Bxf6 minus ...Rxf6 from +2.51 to −1.42 or −0.62. Replacing the f3 token after block 2 with either edited token drops the original to +0.13. Moving it to d2 instead gives a similar patch effect but the whole network still prefers ...Bxf6 (+0.51). The [bishop rule](rules/material/bishop_rook_file.py) captures one contribution to this decision. The history-dependent recapture feature also matters to the full prediction here.

### New attacks on pieces

A pawn chase changes the ordering even when there is no immediate material gain. At `master-00025:32` b5 minus Rac1 is +0.64. Moving the knight from c6 to e7 or b8 flips the margin to −3.42 or −3.40. At ply 37 moving the c5 knight to a4 changes ...b6 minus ...Bxe5 from +0.74 to −0.52. At ply 39 ...b6 is ahead of ...Nc6 by +1.03, but the same edit only reduces its lead to +0.14.

For a [shared attack signal](rules/material/exchange_balance.py), require a newly attacked non-pawn and an actual profitable capture by the mover if the opponent passes. Discard checks and moves losing the local exchange. Across the 1,698 roots in games 1–24, T1 chose such a pawn attack on a minor piece in 102 of the 349 roots offering one. It chose attacks on queens in 66/333 and attacks on rooks in 65/266. It chose only two of 2,020 moves exposing a stationary queen to an exchange costing at least four points more than the move gained. These frequencies are evidence about relative preferences. A tactic elsewhere can outweigh them.

At plies 30 and 34 the queen and rook can line up on the pawnless c-file. The d-file is closed by d4 and d5. Removing d4 at ply 34 changes Rac1 minus Rad1 from +3.73 to −0.55 and puts Rad1 first. The central rook rule now checks for locked pawns. At ply 28 the e3 pawn also screens the king's diagonal. Moving e3 to e4 changes Kh1 minus Qe1 from −1.45 to +4.94, though Na4 is first overall.

### Rook deployment and the race against the bishop

At `master-00025:28` the queen can guard e3 and c3 from e1 with a route to g3. Returning g6 to g7 changes Qe1 minus Qc2 from +1.36 to −2.26. At ply 30 the rook joins the queen on the open c-file. Moving Qb6 to d8 changes Rac1 minus b5 from +1.02 to −1.10. At ply 31 ...Qc7 permits b5 with the knight on c6 blocking the queens' line. After ...Qd8 the queen instead guards c7. Moving Qc2 to b1 changes ...Qd8 minus ...Qc7 from +2.21 to −0.05. [C-file play](rules/opening/open_c_file.py)

At ply 34 moving the king from g7 to h8 changes Rac1 minus Ne5 from +1.24 to −0.12. The f6 bishop loses the king's cover. Ne5 opens Rf1 against it and allows ...Bxe5 dxe5. Moving the rook to e1 in that edit restores +1.71. The [rook and minor piece rules](rules/material/rook_and_minor_activity.py) leave some differences. With the king on g8 instead T1 still has Rac1 slightly ahead (+0.31). At ply 42 Rxf1 minus Bxf1 is +3.55. A white pawn on f2, f3 or f4 cuts it to +0.80, +0.86 or +0.64.

The [pawn race](rules/defense/pawn_check_race.py) at ply 35 is instructive. Follow T1 after the candidate ...e5 and it chooses g5 e4 gxf6+ Rxf6 Bxe4. The e-pawn forks the bishop and the knight defending g5. White takes with check before answering the fork. After ...Kg8 g5 the bishop has two safe king-covered retreats, g7 and h8. After ...Kh8 g5 it only has g7. Taking away g6 allows ...Kg8 Bxh7+ and flips ...Kg8 minus ...Kh8 from +0.96 to −2.06. Python also penalizes ...Kg8 on that edit but chooses ...e5 overall.

```sh
python policy_probe.py master-00025:35 Kg8 e5 f3d2 f3e1 d3e2 d3b5 f3B --patch 2 f3 --model results/queue-readout.json
```

| Current change | T1 margin | Edited f3 into original | Original f3 into edit | T1 and Python first |
|---|---:|---:|---:|---|
| Original | +1.894 | +1.894 | +1.894 | Kg8 |
| Nd2 | −1.900 | −0.171 | +1.733 | b6 |
| Ne1 | −1.857 | −0.179 | +0.834 | b6 |
| Be2 | +2.078 | +1.978 | +2.023 | Kg8 |
| Bb5 | +1.854 | +1.908 | +1.837 | Kg8 |
| Bf3 instead of Nf3 | −3.402 | −1.770 | +1.276 | b6 |

The f3 swaps after block 2 transfer the direction of the preference both ways. Moving the bishop off d3 removes the second target of the fork while keeping ...Kg8 first. The rule therefore checks the attack on a defender of the chasing pawn, keeping both captures in the witness when a fork occurs. The six-move line is one explanation compatible with the controls. The swaps alone do not establish that T1 represents that whole variation.

### Rook first, knight second

At `master-00025:45` ...Kg8 attacks the undefended f7 rook. Moving it to f6 reverses ...Kg8 minus ...Nc6 from +0.32 to −3.41. Qf2 then protects it from the king, and ...Qe8 adds a second attacker. If the queen is already on e8 at ply 46, Qf2 minus Rf6 changes from +0.50 to −5.72. [Rook defense](rules/material/rook_beside_king.py)

The game continued ...Nc6. At ply 48 T1 gives Qf4 74%. On the leading line Qf4 Nxe5, the obvious Qxe5 allows ...Kxf7 (93%). T1 prefers Rxh7 (57%) and after ...Kxh7 it takes the knight with Qxe5 (88%). The code also finds the legal alternative Rg7+ Kxg7 Qxe5+. The king can decline the offer. This is a tactical possibility, not a forced continuation.

```sh
python policy_probe.py master-00025:48 Qf4 Nd4 c6b8 c6c4 c6e7 e5 h7 --patch 2 c6 --model results/queue-readout.json
```

Qf4 minus Nd4 changes from +3.531 to −0.657 when the knight returns to b8. Moving the edited c6 state after block 2 into the original gives −0.216, with +1.058 for the reciprocal patch. Moving the knight to c4 preserves its jump to e5 and gives +3.06. Removing the pawn on e5 also retains Qf4 (+1.58), as does removing h7 (+2.89). Both T1 and Python choose Qf4 in all three controls and Nd4 with the knight on b8. Moving it to e7 instead opens a difference. T1 chooses Qf6 with the d8 queen blocked, and Python chooses Nd4.

After the played Rf6 the knight wins e5 with an attack on the bishop. It also threatens ...Nxg4 forking the queen and rook. At ply 50 Be2 minus Ba6 is +4.27. Removing g4 keeps Be2 first (+2.62), since ...Ng4 is still a fork. Moving h2 to h3 covers g4 and puts Ba6 first (−0.13). Python also drops the [defensive feature](rules/material/fork_after_chase.py) then, though its leading alternatives tie. Moving h2 to h4 keeps Be2 first (+4.74).

At ply 51 ...Qe7 attacks the rook, opens the back rank for ...Rf8 and keeps ...Qxf8 available. With Qf2 on c2 T1 simply takes on f6. The g-pawn can add cover on f6. At ply 53 ...Nf7 blocks the rook and controls g5. Moving h7 to h6 puts the pawn in control of that square and reverses ...Nf7 versus ...Kg7 from +2.06 to −4.69. [File contest](rules/material/file_contest.py)

A control on a previous game also helped interpret the rook position. At `master-00015:64` h3 opens the king's only exit from the back rank. Moving Bc6 to d7 uncovers g2 and changes h3 minus Re4 from +5.49 to −1.72. Moving the bishop to b7 keeps g2 covered and the margin at +5.02. In the new game g2 is vacant and safe, so this reason to advance the h-pawn does not apply.

### Exchanging rooks or drawing the queen away

At `master-00025:54` and `:58` the black queen on e7 attacks the white rook on f6 and can recapture after Rxf8+. Moving it to d6 keeps the recapture and removes the attack. Rxf8+ minus g5 changes from +1.33 to −0.17 at 54. Rxf8+ minus Bg4 changes from +1.16 to −0.02 at 58. From the other side ...Rxf6 allows gxf6 with tempo on the queen, or Qxf6 Qxf6 gxf6. At ply 55 the d6 edit changes ...Rxf6 minus ...Nf7 from +0.55 to −1.45. When the knight reaches f7, h4 enables ...Nxg5 hxg5 to replace the pawn defending f6. Returning the knight to d6 at 56 changes h4 minus Qg3 from +0.63 to −0.48 with Rxf8+ first. [File contest](rules/material/file_contest.py)

At ply 60 T1 gives Bxd7 37% and Rxf8+ 33%. The only recapture ...Qxd7 removes the defense of f8. Follow T1 and it gives Rxf8+ 93%, then after the only reply ...Kg7 gives Qf6# 56%. The queen needs the g5 pawn to guard f6. The [mate rule](rules/mates.py) checks all direct recaptures and every reply to the subsequent check. Black can decline with ...Rxf6, which is T1's first choice at 65%.

```sh
python policy_probe.py master-00025:60 Bxd7 Rxf8+ g5 g5h6 h7h6 h7 d4b3 d4c2 g8h8 f2f3 --patch 2 g5
```

Removing g5 changes the margin from +0.128 to −3.297. The edited g5 state after block 2 transfers −2.061 into the original. The reciprocal patch brings the edited margin back to −0.153. Moving g5 to h6 gives −2.952. Moving h7 to h6 instead gives the black king a second flight after Rxf8+ and changes the margin to −0.212. The mate line explains only part of the preference. Moving Nd4 to b3 leaves the line intact and also favors Rxf8+ (−0.591).

After the game continuation Rxf8+ Qxf8 Bxd7, a [checking queen trade](rules/material/queen_trade.py) preserves ...exd4. T1 follows ...Qxf2+ Kxf2 exd4, with 92% for the final capture. If ...exd4 comes first it favors Be6+ Kg7 Qb2. Moving Nd6 to b5 changes ...Qxf2+ minus ...exd4 from +0.31 to −0.91. Now Bxb5 is possible after the pawn takes, and the alternative ...Nxd4 after exchanging queens wins less locally than ...exd4 before the trade.

Replaying the earlier games exposed a competing counterattack at `master-00013:5` and `master-00016:5`. T1's line is ...d4 exf6 dxc3 fxg7 cxd2+ Qxd2 Qxd2+ Bxd2 Bxg7. The [cross-capture rule](rules/material/cross_captures.py) also checks dxc3 or bxc3 instead of fxg7 and finds ...gxf6. With the white knight on a3 instead of c3, the margin of ...d4 over ...Nfd7 falls from +1.406 to −5.790. Putting that c3 state after block 2 into the original board gives −5.464. The reciprocal patch reaches only −1.736. Python's legal exchange witness can use Kxd2 in place of Bxd2.

### Preparing the king advance in a minor ending

At `master-00025:67` the bishop covers f7 and the g5 pawn covers f6. The king can go via f8 to e7. With the pawn on g4, f6 opens and T1 switches from ...Kf8 to ...Kg7 (+0.75 to −0.54). Python then ties the two routes.

At ply 69 ...Nb5 attacks a3 and d4. Moving the pawn back to a2 reverses ...Nb5 versus ...Ke7 from +1.382 to −0.223. Patching the edited a3 state after block 2 into the original gives −0.635, the reciprocal patch +0.502. Both policies switch to ...Ke7. Only T1 keeps ...Nb5 with d4 on d3. At 70 Bxd5 creates a passed pawn, though the knight can take it. T1 prefers ...Nxa3, removing the guard of b4. With b4 on b3 both policies switch to ...Nxd4. [Pawn targets](rules/minor_endings.py)

```sh
python policy_probe.py master-00025:72 Be4 Ke3 h4 h4h3 d4b5 d4 b4b3 b4 a3 g5 --patch 2 d4 --model results/queue-readout.json
```

With the knight on d4 the first continuation after Ke3 is ...Nc2+ Kd3 Nxa3. After the second check T1 follows ...Nf5+ Kf4 Nxh4. Be4 covers both c2 and f5. The [bishop and knight rules](rules/bishop_knight_endings.py) check for legal pawn wins after the king's approach and for bishop captures on both jump squares. Removing h4 changes Be4 minus Ke3 from +1.417 to −2.183. Removing Nd4 gives −1.040. Patching its missing d4 state into the original produces −1.845 but the reciprocal patch only reaches −1.048. Both policies switch to Ke3 in those edits and when b4 moves to b3, directly under knight attack. Removing just b4, a3 or g5 retains Be4 in both policies. Moving h4 to h3 puts a4 first for T1 and Ke3 first for Python.

At ply 77 ...Ng7 allows ...Nf5 against h4. The bishop attacks the knight from d5. Relocating it to c4, b3 or a2 retains the attack and ...Ng7 stays first for both policies. On e4 the attack disappears and both select ...Kd6. At ply 78 T1 gives Kf4 only a small edge over Ke4 (+0.13). After Ke4 Nf5 h5, ...Ng3+ is T1's leading reply. In the parallel line Kf4 Nf5 h5 Ng3, T1 gives Kxg3 83%. Moving h4 to h3 reverses Kf4 versus Ke4 in both policies. At 79 T1 follows ...Ke6 Kd4 Nf5+ Bxf5+ Kxf5 if White enters on d4. With the bishop moved to f3 or b7 the immediate ...Nf5+ comes first in both policies.

### Gabrielsen–Carlsen, the c-pawn offer and bishop placement

At `master-00026:5` T1 has ...dxc4 just ahead of ...c6 (+0.16). After e3 the c-pawn break remains available. The knight on f6 covers e4. Moving it to g8 changes the margin to −2.66 and T1 selects ...e6. A knight on d2 instead of b1 permits an immediate recapture, also favoring ...e6 (−1.65). Python still needs the influence of the last c-pawn push to prefer ...dxc4 here. At ply 6 the [opening rules](rules/opening/queens_gambit.py) verify g3 Bb4+ Bd2 and g3 dxc4 Qa4+. Moving the black bishop to e7 flips both policies to Nc3, with g3 minus Nc3 falling from +0.51 to −3.00.

At 8 Bf4 puts pressure on c7. Moving the knight from c3 to a4 removes the route via b5, changing Bf4 minus g3 from +1.58 to −2.00. Putting it on b5 instead gives +1.91. Swapping the edited c3 state from the a4 board into the original after block 2 gives −1.75, and the reciprocal swap +2.63. Python reproduces Bf4 on the b5 edit but prefers Nc5 on the a4 edit.

At 12 ...b6 already supports the break ...c5. Moving that pawn back to b7 changes Be2 minus b3 from +0.96 to −1.53. Both policies switch to b3. A related [bishop exchange](rules/opening/bishop_development.py) in `master-00003:17` frees a bishop restricted by its own central pawn chain. Removing d5 changes ...Ba6 minus ...Bb7 from +4.53 to −0.87. With d5 on c5 the margin is −1.59. Taking the knight off f5 leaves ...Ba6 ahead by +1.54.

```sh
python policy_probe.py master-00026:17 Bb7 Nc6 e5f3 e5a4 e5 c3b1 c2d1 d3e2 --patch 2 e5 --model results/queue-readout.json
```

At 17 immediate ...Nc6 allows Nxc6 without a recapture. T1 follows ...Bb7 O-O Nc6 Nxc6 Bxc6. Moving Ne5 to f3 changes the margin from +5.721 to −2.256. Swapping in the edited e5 state changes the original to −2.343, and the reciprocal patch gives +3.984. Moving the knight to a4 or removing it gives −3.501 or −1.446. Both policies switch to ...Nc6 in all three edits. Moving Qc2 to d1 or Bd3 to e2 retains ...Bb7. With Nc3 on b1, T1 favors ...Bd6 overall while Python still prefers ...Bb7.

### Who challenges the outpost

In `master-00026:19`, ...Bd6 attacks Ne5 while keeping the exchange Bxa6 Nxa6 available. After the played ...Bxd3 Qxd3 T1 chooses ...Qd6. The queen also guards d5 and prepares ...Nc6. Removing Ba6 and replacing Bd3 with the queen from c2 at 19, with the original history, changes ...Bd6 minus ...Qd6 from +0.75 to −1.79. Both policies switch to ...Qd6. At 21 removing d5 changes ...Qd6 minus ...Qc7 from +1.01 to −0.03. Returning b6 to b7 gives the c6 square a pawn guard and both policies switch to ...Nc6. [Outpost and development rules](rules/material/central_outpost.py)

At 22 b3 allows ...c4 bxc4 against a chase of the queen. After the f-pawn advances, Bd2 also opens a route around the pawn chain. Following T1 at 24 gives Bd2 Rad8 Be1 Qb7 Bh4, attacking Nf6. This is a reason for Bd2 even before deciding which rook will come to c1.

```sh
python policy_probe.py master-00026:22 b3 Bd2 f2f3 f2f4 b8c6 f2f4,b8c6 d3d1 --patch 2 f2 --model results/queue-readout.json
```

Moving the f-pawn to f3 or f4 changes the margin from +1.530 to −1.746 or −1.072. Patching the edited f2 state after block 2 into the original gives −0.544 and −0.512. Reciprocal patches give −0.122 and +0.489. Both policies switch to Bd2 on the f3 edit. With f4 alone T1 favors dxc5 overall, though it still puts Bd2 ahead of b3. With the f4 and Nc6 edits together both choose Bd2. At 25 ...Rad8 puts the rook opposite the queen through two locked pawns. Moving Qd3 to c2 changes ...Rad8 minus ...cxd4 from +2.95 to −0.74, while Qd1 keeps +2.86. Both switches transfer.

Rechecking the [wing gambit](rules/flank/bishop_diagonals.py) in `master-00004:23` gave a different explanation for ...b5. After cxb5, T1 gives ...Bb7 65% and the previously modeled ...a6 11%. Its leading continuation Ne5 Qd5 f3 Qxb5 uses the clearance of the fifth rank and the bishop's support of d5. Moving c7 to c6 blocks the diagonal. Moving Qd8 to e7 removes the queen route. Both edits switch T1 to ...b6. In the new game the analogous two-square advance lacks this plan.

A replay of `master-00002:6` illustrates a difference between the immediate capture and the chase. T1 follows c4 Nb6 exd6. Putting the knight on b6 before White moves changes c4 minus exd6 from +1.947 to −4.866. Swapping the d5 state after block 2 into the original gives −4.160, while the reciprocal patch gives +0.546. The ranking fit now includes this earlier position as well as the previous example of the c-pawn chase.

### Two intermediate moves and a pawn fork

At `master-00026:27` T1 chooses ...dxc3 (51%) over ...Qxc6 (43%). The direct queen recapture leaves exd4. T1's line after ...dxc3 is Nxe7+ Qxe7 Qxc3 Rac8. The queen recovers the checking knight by moving along the seventh rank. Returning Nf6 to d7 blocks the queen's route and changes ...dxc3 minus ...Qxc6 from +0.17 to −4.37. Moving e3 to e2 gives −0.43 and putting the bishop on d2 instead of c1 gives −0.45. In the latter edit it can take on c3. Swapping the c1 state alone after block 2 does not explain that change. [Knight countercapture](rules/material/knight_countercapture.py)

At 29 ...Bb4 pressures the knight on c3 together with the queen. After the played ...Rfe8 f5 at 31 T1 prefers ...Ne4. Its reply to Nxe4 is ...dxe4 (90%), forking the queen and rook. The queen has the counterattack Qc3 (85%) against Qc6. The [fork rule](rules/material/knight_on_open_file.py) includes that resource. The move ...Ne4 also covers g5. After ...Bb4, T1 gives Bf4 and Bg5 a combined 69%, while ...Ne4 Bg5 allows ...Nxg5.

```sh
python policy_probe.py master-00026:31 Ne4 Bb4 f5f4 f5 f4P f4N f3e3 --patch 2 f4
```

The margin is +0.582. Removing the pawn on f5 gives +0.587, but moving it back to f4 gives −0.562. Patching the f4 state transfers −0.626 into the original and +0.161 into the edit. The f5 patches leave the direction unchanged. Adding a white knight on f4 also favors ...Bb4 (−1.333). Moving the rook from f3 to e3 removes the fork and gives −1.92.

At 32 Qb5 permits ...Qxb5 Nxb5, moving the knight away from the attacks of Ne4 and Qc6. Qb5 and Bf4 are very close (+0.04). Returning Nc3 to b1 changes the margin to −5.01, and advancing a7 to a6 allows ...axb5 (−5.48). After the played Bf4, ...Bf6 attacks d4 and uncovers Re8 against e4. After Nxe4 the pawn and rook recaptures get 60% and 33%. Removing d4 changes ...Bf6 minus ...Nxc3 from +1.77 to −1.30. At 34 Rc1 threatens to open the file against the queen, and after ...Nxc3 the rook can take and attack Qc6. T1 favors ...Qd7 over allowing this option.

### Who covers each end of the open file?

The knight at b5 in `master-00026:35` has two potential entries. T1 plays ...Re7 (36%). Against Nc7, which could fork the a8 and e8 rooks, this allows ...Rxc7 Bxc7 Qxc7. Moving the other rook with ...Rac8 lets White take the a-pawn with a fork. T1's continuation is Nxa7 Qa4 Nxc8 Rxc8. Removing a7 reverses the ...Re7 versus ...Rec8 margin from +1.71 to −1.60. After block 1, swapping the a7 state in each direction gives −1.36 and +1.57. The [rook defense](rules/material/knight_against_rooks.py) drops out in this edit, but the model misses T1's new favorite ...Ra4.

The following probes use the current board with the played history held fixed for T1. The optional Python readout uses stackless boards.

```sh
python policy_probe.py master-00026:37 Qd7 Qxc1+ f4g3 f3e3 f4e3 f4d2 b5a3 --patch 8 c1 --model results/queue-readout.json
python policy_probe.py master-00026:38 Nc7 Rxc8+ f4e3 f4d2 a8b8 --patch 8 c7 --model results/queue-readout.json
python policy_probe.py master-00026:40 Bxc1 Rxc1 e4 f5 d7c6 d7d8 --patch 6 f5 --model results/queue-readout.json
```

* At 37 the margin for ...Qd7 over ...Qxc1+ is +2.06. Moving Bf4 to g3 or interposing Rf3 on e3 breaks the defense of c1. The margins become −5.48 and −4.92. Patching the edited c1 state after block 8 gives −3.43 and −3.11. Moving the bishop to e3 or d2 maintains the defense and both policies still choose ...Qd7. The queen keeps attacking Nb5 and covers c7. An earlier hypothesis required an undefended f5 pawn, contradicted by the Be3 edit. With Na3 in place of Nb5, T1 shifts to ...Qa4 and Python to ...Qe8.
* At 38 these same bishop moves to e3 or d2 **remove** the defense of c7. Both policies switch from Nc7 to Nc3. After the e3 edit, swapping the c7 state after block 8 reverses the margin for Nc7 over Rxc8+ in both directions (+2.91 to −3.13 and −3.53 to +1.22). Nc7 Rxc7 Rxc7 Qxc7 Bxc7 illustrates the extra recapture. T1 prefers to move the attacked rook away with ...Rab8.
* At 40 T1 instead prefers the bishop to leave f4. The [recapture comparison](rules/material/open_file_exchanges.py) follows Bxc1 Qxf5 Rxf5 and Rxc1 Qxf5. Removing Ne4 opens the d3–f5 diagonal. Swapping the f5 state alone after block 6 transfers the preference for Rxc1 to the original (+0.35 to −1.57) and for Bxc1 to the edit (−1.58 to +0.24). Both policies also switch to Rxc1 if the f5 pawn is removed or Qd7 moves to c6 or d8.
* After the second rook takes over with ...Rc8, the knight's countercapture allows Bf4 again. T1 gives Nxa7 64% after Bf4 Qxf5. The queen has abandoned a7, and Nxa7 attacks the c8 rook.

At 36 and 44 Nc3 Nxc3 bxc3 supports d4. Taking that pawn down the open file loses material. At 36 the exchange can run another four plies through ...Qxc3 Qxc3 Rxc3 Rxc3. At 44 the shorter ...Rxc3 Qxc3 suffices. Moving Qd3 to d1 switches both policies to Na3. With the queen on e2 T1 still plays Nc3, a case the direct recapture rule misses.

At 45 ...Qa4 adds a second attack on d4 and hits Na3. At 46 Qb3 and Qd1 are close. T1 follows the latter with ...Qb4 Qb3, also offering the [queen trade](rules/material/queen_pressures_center.py). After Qb3 Qxb3 axb3, ...Bxd4 can be answered by Bxd4. T1 prefers ...h5, preventing g4 from supporting f5. Before the trade at 43, ...h6 (30.22%) and ...h5 (27.35%) are close. At both 43 and 49 T1 answers ...h5 g4 with ...hxg4.

### King entry and a knight's last safe exit

At `master-00026:50` T1 chooses g4 (51%). After an immediate Kf2 it gives ...Nxf5 82%. The king would cut off the rook's defense of f5. The [supporting pawn](rules/material/king_on_rook_file.py) frees the king to come forward. Putting the h7 pawn on h5 makes ...hxg4 available and flips g4 minus Rf2 from +0.80 to −4.52. Swapping the h5 state at block 2 gives −3.26 and +0.62. Both policies demote g4. T1 chooses Rf2 while the Python rules prefer Re1 in this edit.

After g4 T1 wants ...h5 both at 51 and at 53. In both positions the first reply is h3, providing a recapture against ...hxg4. The geometry of gxh5 changes with the king move. At 51 T1 replies ...Re8, and if forced to play ...Nxf5 instead gives Rxf5 96%. At 53 it plays ...Nxf5 (78%) since Kf2 blocks the rook. The [edge pawn rule](rules/flank/edge_pawn_break.py) checks for a recapture in the second line. At 51, removing the f5 pawn flips ...h5 versus ...Re8 from +0.30 to −1.23. The two swaps at h5 after block 9 yield −1.37 and +0.66. Both policies move to ...Re8.

At 54 T1 follows Ke2 b4 Nb1 Rc2+ Nd2 Rxb2 Kd3. After the played Ra1, ...b4 at 55 leaves Nb1 as the only locally safe knight move. Now ...Rc2+ Nd2 also allows ...Ne4+. At 58 the knight can block while its other exits are controlled by the b4 pawn. After the played Kf3, ...Ne4 covers the last safe exit. Against Nd2 it gives ...Nxd2+ 86%, and if Bxd2 then ...Rxd2 93%. After the played ...Rxb2 the knight has time for Nd2. [Knight exits and check](rules/material/cornered_knight.py)

```sh
python policy_probe.py master-00026:55 b4 h5 c8e8 --patch 2 c8 --model results/queue-readout.json
python policy_probe.py master-00026:58 Nd2 Kf3 b4b5 --patch 1 b4 --model results/queue-readout.json
python policy_probe.py master-00026:59 Ne4 Rxb2 b1d2 b4b5 b4 --patch 8 e4 --model results/queue-readout.json
python policy_probe.py master-00026:60 Nd2 Rxa6 b2c2 --patch 2 b2 --model results/queue-readout.json
python policy_probe.py master-00026:63 Nxd4+ Bxd4 f3g3 --patch 10 d4 --model results/queue-readout.json
```

| Ply and edit | Original margin | Edited margin | Edited state into original | Original state into edit | New top move in both policies |
|---|---:|---:|---:|---:|---|
| 55 Rc8 to e8 | +0.54 | −2.36 | −1.99 | +0.15 | ...h5 |
| 58 b4 to b5 | +0.75 | −1.68 | −1.38 | +0.50 | Kf3 |
| 59 Nb1 to d2 | +0.49 | −3.83 | −4.78 | +1.38 | ...Nb5 |
| 60 Rb2 to c2 | +1.17 | −0.55 | −1.47 | +0.83 | Rxa6 |
| 63 Kf3 to g3 | +2.25 | −0.44 | −0.67 | +2.26 | ...Bxd4 |

An exception at 59 is moving b4 back to b5. T1 still plays ...Ne4 when the knight has extra exits, while Python chooses ...h5. At 61 ...Nb5 adds a [checking capture](rules/material/checking_pawn_capture.py) after Rxa6. The king edit at 63 removes the check. The d4 swap at the final block shows that the destination state can change the relative scores even with the two source queries held fixed.

### Rook attacks after knight checks

At 66 the attacked knight can return to f3 and control d4. T1 follows Nf3 Nd4 Bxd4 Bxd4 Nxd4 if the other knight tries to block the d-pawn. Removing the b2 rook makes Nxb3 the first choice for both policies. At 67 and 69 T1 prefers ...Re2 to ...d4, threatening the loose bishop beside a knight that screens the king. Removing Nf3 reverses both comparisons, as does swapping just the final e2 state. This transfers to the [rook rule](rules/material/rook_against_minors.py) in the pairwise comparison. The top moves on those edits differ.

The [edge pawn](rules/flank/edge_pawn_break.py) supports g5. At 68, without g4 both policies switch from h4 to Rb6. At 70 Bf4 evades the pawn attack while covering g5. Returning d4 to d5 switches both policies to g5. At 76 moving the h-pawn back to h2 flips g5 versus Ne5 from +0.80 to −0.39 for T1.

At 71 ...Nc5 attacks the rook and gives access to e4. After the played Ra7 at 73, ...Ne4+ forces Kh3. The knight now supports ...Rf2, attacking Nf3 with Bf4 behind it. T1 gives ...Rxf4 59% after Ne5, and ...Rxf3+ 51% after g5. Its preferred rook move at 72 is Rb6. One continuation in the rules is Rb6 b3 g5 Ne4+ Kh3 Rf2 Rxb3. With g4 vacated, Kg4 is also legal. The knight check has a unique reply only in the first variation. T1 switches to Ra7 if the b-pawn is removed or moved back to b5. The current rule loses the Rb6 signal on removal but retains it on b5.

```sh
python policy_probe.py master-00026:69 Re2 d4 f3 --patch 10 e2 --model results/queue-readout.json
python policy_probe.py master-00026:73 Ne4+ d3 f3 --patch 2 f3 --model results/queue-readout.json
python policy_probe.py master-00026:79 Rf1 Ra3 e4c5 --patch 1 e4 --model results/queue-readout.json
python policy_probe.py master-00026:80 Rxf7 gxf6 e4c5 --patch 1 e4 --model results/queue-readout.json
```

At 79 ...Rf1 keeps the bishop in view. After gxf6 Nxf6+ Kg3 Nh5+ Kg2, ...Rxf4 wins the bishop. Starting with ...Rf2 allows Kxf2 on the second check, which T1 chooses with 99%. Both policies switch from ...Rf1 to ...Ra3 after Ne4 moves to c5. On the played board at 80 the threat is reflected in the close contest between Rxf7 (19.6%) and gxf6 (18.9%). Moving Ne4 to c5 changes the pairwise margin from +0.04 to −1.14. At 81 ...hxg5 removes the pawn attacking the bishop and attacks the opposing bishop. Removing Ne4 reverses ...hxg5 versus ...h5+ (+0.49 to −0.66). The [exchange rule](rules/material/rook_and_knight_checks.py) drops out but the code favors ...Rg1+ on that edit.

## Carlsen–Thorhallsson, Bergen 2001

At `master-00027:3` the c4 pawn controls d5. T1 follows ...d5 cxd5 (90%), but after ...c6 e3 d5 cxd5 it has ...cxd5 (92%). In the non-exchange line it develops the c8 bishop outside the chain with ...Bf5. The [preparation rule](rules/opening/queens_gambit.py) looks for the recapture and the bishop route before the opposing knights reinforce the center.

```sh
python policy_probe.py master-00027:3 c6 d5 c4c2 c4c3 c4 --patch 2 c4 --model results/queue-readout.json
python policy_probe.py master-00027:3 c6 e6 g1f3 b1c3 c8 --patch 9 c6 --model results/queue-readout.json
```

Returning the pawn to c2 changes ...c6 minus ...d5 from +3.41 to −2.22. Patching the c4 state into each run gives −1.28 and +0.37. The Python ranking switches too. A separate distinction is ...c6 versus ...e6. Moving either knight out, or removing the bishop on c8, changes T1's first choice to ...e6. Each c6 swap after block 9 transfers this preference in both directions. The preparation feature switches off but the current fallback is ...d5.

At 5 ...d6 supports c5 and restrains e5. Moving c5 back to c7 reverses ...d6 versus ...e6 (+0.27 to −2.61) and both policies play ...e6. After the played ...b5, Na3 would attack b5, but ...b4 chases that knight. T1 follows cxb5 a6 e3. On 7 moving b5 to a4 reverses ...a6 versus ...e6 (+4.00 to −4.61). The challenge allows either bishop or rook to take back on a6. [Flank gambit](rules/opening/flank_gambit.py)

```sh
python policy_probe.py master-00027:8 e3 bxa6 f1 f1g2 c8b7 --patch 2 f1 --model results/queue-readout.json
python policy_probe.py master-00027:8 e3 e4 f6g8 f2f3 --patch 2 f6 --model results/queue-readout.json
```

At 8 the point of opening the bishop diagonal is visible after e3 axb5 Bxb5 (90%). Removing Bf1 changes e3 versus bxa6 from +2.72 to −3.08. Patching f1 after block 2 gives −4.88 and +1.01. An exception is the ...Bb7 edit. T1 prefers bxa6 while the rules retain e3. After the longer e4, T1 gives ...Nxe4 91%. Returning Nf6 to g8 flips e3 versus e4 (+5.13 to −4.66), with f6 swaps giving −3.50 and +1.11. With f3 already played T1 and Python both prefer e4. In the actual game f3 allows ...axb5 without the bishop recapture, then e4 Nxe4 fxe4 keeps d5 defended.

At 11, 13 and 15 ...b4 controls both third-rank exits of Nb1. At 11 T1 answers Nc3 with ...bxc3 (93%) and Na3 with ...bxa3 (94%). At 13 it also blocks the attack on Qa5. Removing Nb1 switches T1 to ...e6 at 11 and ...Qb6 at 13. A related correction comes from `master-00007:23`. With f6 occupied the network develops ...Nh6. Removing e7 makes ...Nge7 available. This flips ...Nh6 versus ...Bg4 from +1.36 to −0.66. Exchanging the state of e7 after block 1 gives −0.59 and +1.37. The [rim development rule](rules/opening/fianchetto.py) now checks whether the e-file route is available.

### Carlsen–Thorhallsson, 14–21. Withdrawing a guard

The d5 pawn provides a control that changes twice in a few plies. At 14 Bd2 blocks Qd1 and e5 lets the attacked knight win d5 (...Nxd5 91%). At 16 Qb3 can recapture (...Nxd5 Qxd5 92%). At 20 Nc4 blocks that diagonal and ...Nxd5 is back to 68%. The [exchange rule](rules/material/exchange_balance.py) checks for profitable legal captures of a pawn before and after the defending piece moves. It also distinguishes a pawn escaping a losing capture from another piece preventing the capture.

```sh
python policy_probe.py master-00027:14 Na3 e5 d2c1 d1b3 --edge 10 7 d5 e4
python policy_probe.py master-00027:16 Na3 e5 f3f2 f3 --edge 5 0 f3 e4
python policy_probe.py master-00027:20 a3 e5 c4e3 --edge 10 7 d5 e4
```

At 14 the d2c1 edit changes Na3 minus e5 from +4.28 to −1.10. Swapping the d5 contribution to e4 in block 10 head 7 gives +0.97 and +0.82. The same edge at 20 drops the margin from +2.75 to +0.72 when Nc4 moves to e3, even though the full edit increases it to +4.58 and T1 switches to Bxa6. The edge accounts for part of the decision. At 16 returning the f-pawn to f2 reverses Na3 versus e5 (+0.49 to −2.38). Transferring f3 to e4 at block 5 head 0 gives −0.46. Both policies switch to e5. The knight chase receives less emphasis when the pawn already has pawn protection and holds the next link in the center.

Both at 14 and 16 T1 rates Na3 and Nc3 within two percentage points. After ...b4, Na3 has Nc4 supported by the bishop and hitting the queen. Nc3 has Na4 hitting the queen without that bishop support. With Qb6 moved to d8 at 16 both policies choose Bxb5. [Knight routes and pawn challenges](rules/opening/flank_gambit.py)

```sh
python policy_probe.py master-00027:17 b4 e6 b3d1 c5c6 --patch 2 b3 --model results/queue-readout.json
python policy_probe.py master-00027:19 Qb7 Bxc4 c5c6 b8c6 d5d4 --patch 2 c5 --model results/queue-readout.json
```

At 17 moving Qb3 back to d1 removes the loss on b5. T1 flips ...b4 versus ...e6 (+0.94 to −3.67). Swapping the b3 state after block 2 gives −2.88 and +0.33. Nc4 then escapes with tempo. At 19 ...Qb7 both supports b4 and attacks d5. Moving c5 back to c6 blocks that diagonal and removes a defender from b4. T1 switches to ...Bxc4 (+0.37 to −0.65), with c5 swaps after block 2 giving −1.39 and +0.26. At 20 T1 prefers a3 and after ...bxa3 gives Rxa3 55%.

### Carlsen–Thorhallsson, 22–32. Recaptures and development

At 22 Ne3 both leaves Ba6's diagonal and supplies a missing recapture. T1 follows ...exd5 Nxd5 Nxd5 Qxd5. Returning Ba6 to c8 changes Ne3 versus Nh3 from +1.04 to −1.04. Transferring a6 after block 2 gives −0.52 and +0.41. Python drops the bishop signal too, but chooses dxe6 on the edit.

```sh
python policy_probe.py master-00027:23 Be7 exd5 e3b3 e3R e3B --patch 2 e3 --model results/queue-readout.json
python policy_probe.py master-00027:25 Bd6 Be7 c7d8 --patch 4 c7 --model results/queue-readout.json
```

With Qe3, ...exd5 exd5+ opens the king file and T1 gives ...Kd8 89%. Leaving a rook on e3 preserves the preference for ...Be7 (+0.71), whereas a bishop reverses it (−1.51). Both e3 swaps with the bishop reverse the sign (−3.25 and +1.19). After Bxc4 the developing bishop can instead line up with Qc7 to meet e5 by ...Bxe5 (88%). Moving the queen to d8 flips ...Bd6 versus ...Be7 (+0.27 to −0.98). Both policies follow these changes. [Development during pawn exchanges](rules/opening/contested_chain.py)

At 26 and 28 Ne2 frees short castling while f3 blocks the usual route. Returning f3 to f2 gives Nf3 in T1. At 27 either adjacent pawn can capture on e6. Turning off only the moving side's kingside castling plane (105) takes ...dxe6 minus ...fxe6 from +0.76 to essentially zero. Moving e4 to d4 changes it to −0.26, and exchanging e4 after block 1 gives −0.46 and +0.19. Python ties the captures in this control. At 29 castling would leave Nf6 to exf6 (73%) despite the new rook defense.

```sh
python policy_probe.py master-00027:30 Qe4 Bxd5 b8c6 --patch 2 c6 --model results/queue-readout.json
python policy_probe.py master-00027:32 f4 Bxd5 c6b8 --patch 2 c6 --model results/queue-readout.json
```

At 30 Qe4 pins Nd5 to Ra8. Occupying c6 interrupts that line and switches the margin versus Bxd5 from +0.77 to −0.94. Swapping c6 gives −0.78 and +0.84. Python reverses the pair but selects Qe2 on the edit. At 32 the knight on c6 now matters at the end of Bxd5 exd5 Qxd5 Qxe5+ Qxe5 Nxe5. Removing it to b8 reverses f4 versus Bxd5 (+0.66 to −1.03, swaps −1.32 and +0.35). Both policies then choose Bxd5. [Recovering the pawn with check](rules/material/bishop_exchanges.py)

### Carlsen–Thorhallsson, 33–50. Two jobs for a knight

```sh
python policy_probe.py master-00027:35 Nxc4 bxa3 c6 c6b8 --patch 2 c6 --model results/queue-readout.json
python policy_probe.py master-00027:36 Rxa3 bxa3 c5 --patch 1 c5 --model results/queue-readout.json
python policy_probe.py master-00027:39 Nxc4 Qa7 c6 c6b8 --patch 2 c6 --model results/queue-readout.json
```

At 35 and 39 an immediate ...Qa7 allows Bxe6 dxe6 Qxc6+. T1 gives Bxe6 55% and Qxc6+ 91% after ...dxe6. The d7 pawn guards both e6 and c6. ...Nxc4 draws the queen away from c6 before ...Qa7. Removing Nc6 at 35 changes ...Nxc4 versus ...bxa3 from +0.70 to −1.68. Swapping c6 gives −1.73 and +0.41. At 39 the edit also reverses ...Nxc4 versus ...Qa7. In Python the gap shrinks to 0.04, still favoring the trade. A separate correction concerns ...d5 forking queen and bishop. T1 replies exd6 en passant in over 90% of both policies. The attack terms now check for that legal reply.

At 36 bxa3 lets a rook enter a4 with knight support. Rxa3 allows ...Rxa3 bxa3, trading the rooks first. Removing c5 opens the e7 bishop diagonal for ...Bxa3 (86%). Rxa3 versus bxa3 changes from +1.28 to −2.91, and exchanging c5 after block 1 transfers the full effect to two decimal places. Python also reverses the pair but selects b3 on this edit.

```sh
python policy_probe.py master-00027:46 Ra1 a4 c6b8 --patch 2 c6 --model results/queue-readout.json
python policy_probe.py master-00027:47 Ra8 Qxa3 c3d2 --patch 2 c3 --model results/queue-readout.json
python policy_probe.py master-00027:48 h3 a4 c6 --patch 2 c6 --model results/queue-readout.json
```

The other role of Nc6 is to interrupt Qc4's defense of a4. At 46 after a4 Nb4, Bxb4 allows ...cxb4+ (80%). Ra1 instead allows ...Nd5 which hits Bc3 and f4. T1 gives Bd2 84% there. Moving Nc6 back to b8 flips Ra1 versus a4 (+0.15 to −0.72). With Rd1, ...Qxa3 allows Rxd7. Putting Bc3 back on d2 blocks that line and reverses ...Ra8 versus ...Qxa3 (+0.79 to −0.77, swaps −0.06 and +0.75). At 48 h3 prepares Kh2 while keeping the d-file pressure. Removing Nc6 changes h3 versus a4 from +0.68 to −1.21. Both models switch on these three controls. [Edge-file pressure](rules/flank/queen_on_edge_file.py)

### Carlsen–Thorhallsson, 51–60. Recovering a rook with check

```sh
python policy_probe.py master-00027:52 hxg6 Rxd7 b7b8 --patch 1 b7 --model results/queue-readout.json
python policy_probe.py master-00027:54 Rxd7 Ra1 c6b8 e7 --patch 8 d7 --model results/queue-readout.json
python policy_probe.py master-00027:57 Kf8 Kg7 d7b7 --patch 1 d7 --model results/queue-readout.json
```

With Rb7 already covering d7, ...Qxa3 becomes attractive. T1 follows hxg6 hxg6 Rxd7 Rxd7 Qxe6+ Kf8 Qxd7. Putting the rook on b8 at 52 removes the recapture. T1 reverses hxg6 versus Rxd7 (+0.67 to −1.15). Python also reverses the pair but selects Ra1 on the edit.

[The rook offer](rules/material/rook_and_queen_deflection.py) removes d7's guard of e6, drawing the rook onto a square the queen can take after checking on e6. All four king moves then allow Qxd7. The first recapture is optional. T1 also gives ...Qb3 34%. With the knight on b8 a second recapture ...Nxd7 appears. This reverses Rxd7 versus Ra1 (+2.08 to −2.30) and exchanging only d7 after block 8 gives −1.16 and +1.40. With Be7 removed T1 still prefers Rxd7, but ...Rf7 can interpose, so the recovery rule no longer applies.

At 57 ...Kf8 defends the bishop. After ...Kg7 or ...Kh7, Qxd7 pins Be7. Moving the forked rook to b7 changes ...Kf8 versus ...Kg7 from +1.22 to −1.39. The d7 swaps after block 1 give approximately zero and +0.43. Python loses the pin distinction and ties the escapes on this edit.

### Shared move activity and three Sicilian controls

At Carlsen–Thorhallsson 61, ...Qe3+ leads ...Qc1+ by 0.64 logits. Each check has three replies. The former forces a king move while the latter permits Ne1. Removing Nf3 cuts the lead to 0.18. Swapping the f3 state from that edit after block 2 into the original brings it to 0.05. [Move activity](rules/activity.py) counts the legal replies and tests which pieces can respond. The same code describes quiet choices using development, guard changes and changes in reach outside enemy pawn control. The local exchange test gates credit for activity. These signals are behavioral approximations. The probe does not establish a literal reply counter in T1.

Three earlier positions initially regressed. At master-00018 ply 5, T1 favors ...cxd4 over ...d5 by 3.69 logits. Adding pawn support with c2c3 or e4e3 reverses the pair to −1.27 or −2.95. At the next ply, T1 prefers Nxd4 to Qxd4 by 2.30. Removing Nb8 changes the margin to −0.78. Exchanging only the b8 state after block 2 gives +0.79 in the original and +0.82 in the edited board. At master-00012 ply 8, the same removal takes +2.93 to −0.76. T1 plays ...Nc6 after Qxd4 in both positions. [The knight capture](rules/opening/center_tension.py) can meet that development with Nxc6, leaving the queen home. It also checks for an undefended central pawn. Moving Nc3 to b1 at ply 8 allows ...Nxe4 and takes the margin to −3.99.

```sh
python policy_probe.py master-00027:61 Qe3+ Qc1+ f3 --patch 2 f3
python policy_probe.py master-00018:5 cxd4 d5 c2c3 e4e3
python policy_probe.py master-00018:6 Nxd4 Qxd4 b8 b8a6 --patch 2 b8
python policy_probe.py master-00012:8 Nxd4 Qxd4 b8 c3b1 --patch 2 b8
```

With the queue through master-00027 ply 60 and the three corrections above, exact agreement on a 1,509-position development sample rose from 22.93% at 3293d95 to 30.48%. Ties for first fell from 20.48% to 0.40%. On a second sample of 1,584 positions, exact agreement rose from 23.36% to 29.48% and agreement within three points rose from 25.76% to 33.40%. The second sample gained 97 exact matches, improving in 48 games, declining in 10 and holding steady in 10. These are policy comparisons with T1 before search.

Each sample uses 56 master games from IDs 1000–12999 and 12 TCEC games from IDs 1–699. Python Random seeds 521107 and 83625 select the games, then an offset per game for a stride of four. The first 110 master games and seven case games are excluded by board, turn, castling rights and legal en passant. Positions are deduplicated on those fields within and across samples. Neither sample contributed labels to the fit. The first sample informed feature selection.

### Carlsen–Thorhallsson, 62–75. Check, pin and countercheck

At 62 Kh2 lets ...Qxf4 come with check. Kf1 allows the pawn capture with a pin on Nf3 but keeps the move. At 64 Qd7 places the queen immediately beside the pinned bishop. After the played Qb7, ...Kf8 guards e7 and lifts the pin that ...Kf7 would retain. At 67 T1 rates ...Qe6 and ...Kf8 just 0.21 percentage points apart. Kf2 adds cover to Nf3 while guarding g2. The c-pawn then advances under queen protection and beyond it. [King safety](rules/defense/queen_king.py) · [Passed pawns](rules/material/queen_passer.py)

With full game history held fixed, the table gives T1 logit differences in the stated order. The last two columns exchange only the indicated square's state after the given block.

| Ply | Pair | Edit | Block and square | Original | Edited | Into original | Into edit |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: |
| 62 | Kf1, Kh2 | f4f5 | 4 f4 | +1.07 | −0.14 | −0.13 | +1.59 |
| 65 | Kf8, Qc4+ | b7c6 | 2 b7 | +0.26 | −1.50 | −0.91 | −1.50 |
| 68 | Kf2, Qe4 | f3d2 | 2 f3 | +0.60 | −3.25 | −3.48 | +0.52 |
| 72 | Ke2, Kf2 | remove c3 | 1 c3 | +2.18 | −1.30 | −1.10 | +1.96 |
| 74 | Ke1, Kf2 | remove e7 | 1 e7 | +2.13 | −0.10 | −0.14 | +2.01 |
| 75 | Kh7, Kf7 | remove e5 | 1 e5 | +1.73 | −3.88 | −3.74 | +1.57 |

At 72 Ke2 can meet ...Qa2+ with Kd1, close enough to recapture after ...c2+ Qxc2 Qxc2+ Kxc2. T1 usually chooses ...Qxg2 instead of ...c2+. At 73 moving Nd4 back to f3 frees Qxc4, reversing ...Qc4+ versus ...Qa6+ from +1.06 to −5.13. Moving Qe4 to b7 as well restores +6.39.

After ...Qc4+, either Kf2 or Kg1 allows ...Bc5 to pin Nd4. Ke1 keeps Nf5+ legal. After ...Bc5 Nf5+ all six evasions permit Qxc4. T1 prefers to prevent this with ...Kh7. Now Nf5 permits ...Qxe4+ and the alternative ...Kf7 would allow e6+. The [discovery rules](rules/material/discoveries.py) verify the legal branches. Python reversed all six pairs in the table after fitting. Other moves can still lead on edits, including Nd4 without c3 and Kf6 without e5.

### Carlsen–Thorhallsson, 76–88. A knight in front of the passer

The [blockade rules](rules/material/queen_blockade.py) compare moving a defender with moving the knight itself. At 76 moving the queen to f3 lets ...Qd2+ force Kf1 Qxd4. Nc2 both blockades and stops the queen crossing c2 to reach d2, where the pawn on c3 would guard it. Qd3 keeps the knight safe but allows ...Qxg2. T1 prefers Nc2 to Qd3 by 1.00. Moving the passer to b3 reverses it to −0.50. Swapping the c2 state after block 6 gives −1.11 and +0.78. Python reverses that pair too, though it misses the smaller shift on g2g3.

...Qb1+ checks and attacks Nc2. Returning the knight to d4 changes its margin over ...Bg5 from +0.49 to −3.97. Swapping c2 after block 1 gives −3.52 and +0.57. The next king choices have a common constraint. Kf2 at 78 and Ke3 at 82 both allow ...Bc5+. Ke2 covers d3 on the defending queen's line to c2. Kg3 keeps the g-pawn covered. Removing Be7 cuts the Kg3 lead over Ke3 from +1.44 to +0.02. Swapping e7 after block 1 gives +0.02 and +1.27.

At 83 ...Bc5 can meet Nd4, Ne3 and Nb4 by taking the knight. In each case a queen recapture permits ...c2. The T1 margin over ...Qd1 reverses on c2d4, but Python still likes the bishop attack on the relocated knight. At 84 removing the passer reverses Kf3 versus Nd4 (+0.57 to −2.13). Swapping c3 after block 1 gives −1.93 and +0.47. At 86 Qd3 attacks c3 while guarding c2. After ...Qd2 Qxd2 cxd2 Ke2, immediate promotion loses to Kxd1. At 88 Qxc3 only works because Nc2 blocks the opposing queen on c1. Removing Nc2 changes Qxc3 versus Ke4 from +0.52 to −3.58. Swapping c2 after block 1 gives −3.50 and +0.51.

```sh
python policy_probe.py master-00027:76 Nc2 Qd3 c3b3 --patch 6 c2
python policy_probe.py master-00027:83 Bc5 Qd1 c2d4 --patch 2 c2
python policy_probe.py master-00027:88 Qxc3 Ke4 c2 --patch 1 c2
```

### Carlsen–Thorhallsson, 89–102. Checks and the repeated position

T1 gives ...Qf1+ a 1.62 percentage point lead over Python's ...Qd1+ at 89. At 90 Kg4 avoids the ...Bf2+ available after Kg3. Returning Bc5 to e7 reverses both models' choices. At 92 Kg3 is the only king escape that stops all [safe queen checks](rules/defense/queen_checks.py). The same holds for ...Kh6 at 95. Each alternative allows at least three. Here a safe check means the queen itself gives check and a local exchange on its destination would lose no material.

At 94 Qb7+ leaves Nc2 undefended. After ...Kh8, ...Kg8 or ...Kf8, Qc8+ also attacks the loose bishop on c5. After ...Kh6 the queen can return to e4, defending c2, e5 and g2 and attacking g6. Removing the queen on d1 that attacks Nc2 reverses Qe4 versus Qc8 at 96 from +2.795 to −0.577. Python loses the [blockade defense](rules/material/queen_blockade.py) signal but still narrowly favors Qe4 in that pair and chooses Qd5 overall on the edit.

The following T1 logit differences keep the played history fixed. The last two columns exchange only the edited source square's state after block 1.

| Ply | Pair | Edit | Original | Edited | Into original | Into edit |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 90 | Kg4, Kg3 | c5e7 | +0.347 | −0.907 | −0.858 | +0.136 |
| 94 | Qb7+, e6 | remove c5 | +1.961 | −1.315 | −1.265 | +1.981 |
| 97 | Qd2, Kg7 | remove c3 | +0.250 | −1.447 | −1.457 | +0.272 |
| 101 | Qd2, Kg7 | remove c5 | +1.404 | −2.504 | −2.386 | +1.546 |

```sh
python policy_probe.py master-00027:94 Qb7+ e6 c5 --patch 1 c5
python policy_probe.py master-00027:97 Qd2 Kg7 c3 --patch 1 c3
python policy_probe.py master-00027:101 Qd2 Kg7 c5 --patch 1 c5
```

At 93, 97 and 101 the same pieces occupy the same squares and Black has the same legal moves. ...Qd2 attacks both Nc2 and g2 while the queen and c3 pawn protect each other. The last move added a defender to g2 at 93 (Kg3) or to c2 at 97 and 101 (Qe4). At the latter two visits ...Kg7 would voluntarily invite the same check again.

| Ply | T1 lead of ...Qd2 over ...Kg7 with played history | Only last move | FEN alone | Played history with repetition planes zeroed |
| --- | ---: | ---: | ---: | ---: |
| 93 | +0.200 | +0.173 | −0.134 | +0.20 |
| 97 | +0.250 | +0.120 | −0.146 | +0.62 |
| 101 | +1.404 | +0.136 | −0.155 | +0.65 |

For the middle columns use `encode(board.copy(stack=1), repeat_fen=True)` and `stack=False`, preserving the clock. For the last column set `x[:, 12:104:13] = 0` on the full input. Removing repetition flags alone has opposite effects at 97 and 101. The [cycle rule](rules/repetition.py) distinguishes a voluntary king return from giving or answering check. A separate rule tracks the newly defended target. With six additional history-cleared inputs in the policy fit, Python reproduces the choice across all three history lengths at all three visits. These features approximate the observed choice. The swaps do not establish how T1 represents a defender or a repetition internally.

One earlier correction came from replaying the game after fitting. At 71 ...c3 clears the e6–a2 diagonal. T1 chooses ...Qa2+ after either Ke2 or Kf2. The [passer rule](rules/material/queen_passer.py) checks for those newly available queen checks.

### Nilssen–Carlsen, 0–42. Timing the pawn recovery

At 7 T1 answers ...Bb4+ with Bd2 (74%), occupying a square shared by both knights. Moving Nf3 to g1 reverses ...Bb4+ versus ...dxc4 from +1.40 to −1.99 logits. By ply 10 O-O keeps c3 free so that after ...dxc4, Qc2 attacks c4 and h7. Nc3 would obstruct the file. At 11 moving b7 to b6 removes the double push that could hold c4. T1 flips ...dxc4 versus ...c6 from +1.19 to −2.49.

At 13 ...a6 prepares to chase the queen after Qxc4. T1 anticipates the chase and chooses a4 at 14. After ...b5 axb5, ...axb5 opens Rxa8 and T1 instead chooses ...Bb7 (92%). After ...b5 it actually prefers Ne5 (50%) to axb5 (23%). The [edge lever](rules/opening/long_diagonal.py) recognizes the available rook tactic. At 20 Nc3 anticipates ...Nb4 Qb3 Nbd5 Nxd5. The knight can take the chaser once it blocks the attack on e6.

The table reports T1 logit differences. Each swap exchanges the source square's state after block 1, with the original history planes held fixed.

| Ply | Pair | Edit | Original | Edited | Into original | Into edit |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| 5 | Nf6, c6 | e6e7 | +2.21 | −3.30 | −0.98 | +2.18 |
| 13 | a6, c5 | c8d7 | +3.17 | −1.90 | −0.51 | +1.06 |
| 14 | a4, Qxc4 | a6a7 | +1.27 | −3.82 | −4.02 | +0.01 |
| 19 | Nc6, Qd5 | b7c8 | +5.77 | −0.11 | −0.78 | +5.03 |
| 25 | Nxf4, Rc8 | d2b1 | +1.99 | −1.45 | −0.49 | +0.01 |
| 27 | Rc8, c5 | c1b1 | +1.35 | −0.49 | −0.69 | +0.31 |
| 30 | Nb3, e3 | c1b1 | +0.47 | −0.95 | −0.57 | +0.53 |
| 36 | Nxc5, Qxc5 | g2g1 | +0.42 | −0.30 | −0.40 | +0.23 |

At 25 the knight on d2 blocks Qxf4. After ...Nxf4 the only recapture doubles pawns. Delaying with ...Rc8 lets Nb3 both open the diagonal and prepare Qxf4 (91% after ...Nxf4). Later Nb3 guards the pawn between the queens and frees the rook's file. At 36 Qxc5 permits ...Qb7+ (66%), uncovering Rc8's attack on the queen. Nxc5 avoids exposing her. [Queen-file tactics](rules/material/queen_file_clearance.py)

```sh
python policy_probe.py master-00028:14 a4 Qxc4 a6a7 --patch 1 a6
python policy_probe.py master-00028:25 Nxf4 Rc8 d2b1 --patch 1 d2
python policy_probe.py master-00028:36 Nxc5 Qxc5 g2g1 --patch 1 g2
```

### Nilssen–Carlsen, 43–94. King placement and rook support

Kf3 protects both doubled pawns, including f4 under attack by Nd5. At 44 removing f4 reverses T1's preference over Nd3 (+0.60 to −0.11 logits). At 46 and 48 it reverses the comparison with Rc6 and Ra6 respectively. At 48 the lead goes from +0.12 to −0.94. Swapping f4's state after block 1 gives −0.96 in the original and +0.15 in the edit. After e4 at 54 the chased knight can use ...Ne7 and ...Nc6 to defend both a5 and b4 against Rb5. T1 follows ...Ne7 Ke3 Nc6. The [rook ending rules](rules/rook_coordination.py) check the next post without assuming the opponent must allow it.

At 62 Ra7 pins f7 under a double attack. After ...Nh5 T1 gives Rxf7+ 30% and after ...Ne8 it gives Rxf7+ 54%. The preferred ...Kg8 lets Black play ...Nh5 after Rxf7. At 78 Ra4 permits ...Rxe4. Removing e4 reverses f3 versus Ra4 (+1.96 to −4.45, block 1 swaps −4.48 and +2.01). After f3 the king can approach the attacked knight while the pawn protects e4.

The a-pawn eventually has a clear path to promotion. From a6 it supports Rb7, which in turn guards a7 even against ...Rxa7. Shifting Rb7 to c7 preserves the rook's attack on a7 but loses the pawn's support from a6. It also uncovers the knight on b4. The table gives T1 logit differences and two-way swaps of b7 after block 1. This intervention does not isolate the different jobs of Rb7.

| Ply | Pair | Original | Rb7 to c7 | Into original | Into edit |
| --- | --- | ---: | ---: | ---: | ---: |
| 88 | a5, Kd4 | +1.60 | −0.27 | −0.22 | +1.07 |
| 92 | a6, Kc4 | +1.81 | −3.49 | −1.32 | +1.96 |
| 94 | a7, Ke5 | +0.94 | −1.85 | −0.60 | +0.45 |

```sh
python policy_probe.py master-00028:48 Kf3 Ra6 f4 --patch 1 f4
python policy_probe.py master-00028:78 f3 Ra4 e4 --patch 1 e4
python policy_probe.py master-00028:92 a6 Kc4 b7c7 --patch 1 b7
```

### Carlsen–Miellet Bensan, 2–98. Attacking a defender

The difference between 2.Nf3 and 2.d4 is +3.13 logits after ...c5. Replacing ...c5 with ...e6 on the current board gives −3.69, the same as the full French history in game 3. The [activity rules](rules/piece_activity.py) separate the uncontested pawn duo from a push onto an attacked square. After ...c5 the knight on f3 could recapture on d4 following d4 cxd4.

[Knight entries](rules/opening/outpost_contest.py) explain the early sequence. The bishop pins the guard of d5. At ply 15, ...b5 threatens ...b4 against both knights. Moving Na3 to b1 changes ...b5 versus ...Be6 from +1.06 to −4.29. If Black later takes the bishop with the queen, T1 follows ...Qxf6 Nd5 Qd8. Moving e5 to e6 covers d5, reversing ...gxf6 versus ...Qxf6 from +0.61 to −1.59. Swapping the e5 state after block 1 gives −0.51 in the original and +1.07 in the edit.

At 62, [Nd4](rules/material/interference.py) cuts the b2 queen off from the g7 bishop. After ...Qxd4 T1 chooses Rxd4 (93%), and after ...Ne5 it chooses Rxg7+ (85%). The black king can unpin the bishop to attack d4. T1's lead for Nd4 over Qxd3 drops from +0.86 to −5.44 when the king is already on h8. The g8 swaps give −5.51 and +1.00. Shifting Rg4 to f4 leaves the queen pin in place, but Qxg7+ now loses the queen. This also reverses ...Kh8 versus ...Re1+ one ply later (+0.86 to −0.94).

In the ending ...Nf7 defends d6 and h6. Moving the attacking rook off the sixth rank at 77 reverses ...Nf7 versus ...Rd8 (+0.77 to −3.23). At 86, providing knight cover for d6 with Ne5 to c4 reverses Ra6 versus Rh7 (+0.97 to −3.46). At 98, Kd3 permits ...Nf2+ Kc3 Nxd1+ Kxb4. Moving the rook away from d1 removes that fork and changes Kd2 versus Kd3 from +1.40 to −0.22. These comparisons support the local relations, without establishing how far T1 projects a line.

```sh
python policy_probe.py master-00029:17 gxf6 Qxf6 e5e6 --patch 1 e5
python policy_probe.py master-00029:62 Nd4 Qxd3 g8h8 --patch 1 g8
python policy_probe.py master-00029:98 Kd2 Kd3 d1a1 --patch 1 d1
```

### Stokke–Carlsen, 3–22. Preparing b4

At 3, reversing the g-pawn advance changes T1's ...g6 versus ...Nc6 margin from +0.65 to −0.70. Swapping g3 after block 1 gives −0.40 and +0.07. By 10, both sides have fianchettoed. T1 prefers Rb1 to d3 by +0.80. Moving a3 to a2 gives −0.16 and swapping the a3 state gives −2.10 and +1.19. Moving c5 to c7 gives −0.23 and the c5 swaps give −0.71 and +0.73. Both pawns participate in the [b-file exchange](rules/opening/symmetrical_english.py). After Rb1 e6 b4 cxb4 axb4 Nxb4, T1 gives Rxb4 90%.

At 11, ...e6 frees e7 for the knight, keeping the g7 bishop aimed at Nc3 if the b-pawn advances. T1 follows ...e6 b4 Nge7 (82% for the knight move). Moving Bg7 to f8 changes ...e6 versus ...Nf6 from +1.94 to −1.46, with g7 swaps of −1.34 and +1.05. After ...a5 two pawns contest b4. At 13, moving a5 back to a7 reverses ...Nf6 versus ...e6 from +0.53 to −0.84.

At 19, Nc2 blocks White's diagonal from d1 to a4. T1 answers ...a4 Nxa4 with ...Rxa4 (92%). Putting the knight back on e1 changes ...a4 versus ...Qc8 from +0.22 to −0.79. The c2 swaps give −1.09 and +0.72. After ...Rb8 d3, T1 instead follows ...Ne8 Bd2 Nc7, reaching a post that covers b5.

```sh
python policy_probe.py master-00030:10 Rb1 d3 c5c7 --patch 1 c5
python policy_probe.py master-00030:11 e6 Nf6 g7f8 --patch 1 g7
python policy_probe.py master-00030:19 a4 Qc8 c2e1 --patch 1 c2
```

### Hersvik–Carlsen, 24–129. Playing around a blocked center

With the e-pawns locked, [both wings](rules/flank/locked_center.py) offer exchanges. At 30 the a-rook can lift behind a4 while backing Bb2. Moving b5 to b7 changes Ra2 versus Qe2 from +0.60 to −1.02 (block 1 swaps −2.46 and −0.14). At 31 the a-file has closed. Moving a5 back to a4 reverses ...Rad8 versus ...Rfd8 (+1.46 to −0.90).

At 34, T1 follows Rf1 Rf8 f4 exf4 gxf4, leaving a rook behind the new pawn. Advancing e4 to e5 changes Rf1 versus h5 from +2.44 to −1.14. At 39, ...Bf6 permits Ng4 (44%) Be7 (50%) Nxe5 (52%). The knight hits the bishop and its new charge at once. By 41 White has occupied g4. Putting the queen back on h5 reverses ...Bf6 versus ...Bd6 (+0.83 to −1.50).

At 44, moving Qg4 to h5 reverses f4 versus Rgf1 (+0.95 to −0.66, g4 swaps −0.59 and +1.35). The local exchange f4 exf4 gxf4 Qxf4+ Qxf4 Nxf4 loses a pawn but clears the g-file for Rxg7+ (70%). T1 prefers ...c4 to taking on f4. At 47, after ...c4 dxc4 the d-file opens for ...Rd2+. In the line ...bxc4 Nxc4, it prefers ...Bb5 (75%), using the square the pawn just cleared. Moving b5 to b7 changes ...c4 versus ...exf4 from +2.02 to −0.23. The two lines are possible compensation, not forced wins.

In the [bishop ending](rules/bishop_and_passers.py), ...Ba6 at 101 escapes the king and meets Nc4 with ...Bxc4 (84%). With the knight moved from b2 to d1, ...Ba6 versus ...Bh5 changes from +0.98 to −1.16. At 127 ...Bg8 beats ...e3+ by 4.70 logits and T1 answers h7 with ...Bxh7 (96%). At 129 ...Bh7 blocks h6 and guards e4. Moving e4 to e5 changes ...Bh7 versus ...Kc4 from +0.14 to −0.39 (e4 swaps −1.52 and −0.05).

```sh
python policy_probe.py master-00031:44 f4 Rgf1 g4h5 --patch 1 g4
python policy_probe.py master-00031:47 c4 exf4 b5b7 --patch 1 b5
python policy_probe.py master-00031:129 Bh7 Kc4 e4e5 --patch 1 e4
```

### Carlsen–Plachkinova, 8–97. Counterattacks and the outside passer

At 8, T1 follows e3 b5 a4 b4 Nb1. Playing [a4 first](rules/opening/gambit_pawn.py) allows a4 b5 axb5 cxb5 Nxb5. Its lead over e3 falls from +3.06 to −2.95 if c6 goes back to c7 and to −2.52 if Nc3 goes back to b1. Swapping the c3 state after block 1 gives −1.81 and +0.32. At 16, Ne5 chases the bishop without exposing the queen. Returning Bg4 to f5 reverses Ne5 versus castling from +1.54 to −2.71 (g4 swaps −1.44 and +1.27). At 17 ...Bf5 meets Nd3 with ...Bxd3. After ...Bh5 the same knight retreat joins Qb3 against Bb4.

At 23 ...Qb6 defends the bishop and attacks d4. T1 answers Rfe1 with ...Qxd4 (54%). Moving Bb4 to d6 reverses ...Qb6 versus ...Rd8 from +0.67 to −3.82. At 25, after the queen went to e7, ...Rd8 attacks that pawn. Putting the queen back on c7 reverses ...Rd8 versus ...Nbd7 from +0.47 to −0.45 (e7 swaps −0.36 and +0.15).

The [edge counterattack](rules/material/cross_attacks.py) ...h6 at 49 allows gxf5 hxg5, taking the other bishop. Moving Bg5 back to f4 changes ...h6 versus ...Bc2 from +1.72 to −3.33. Swapping g5 gives −2.98 and +2.46.

At 80 Be1 R8d5 attacks both bishops with the rear rook aiming through Bb5 at its own passer. With the bishop on c6, T1 takes that rook in the corresponding line at 78. Moving Bb5 back to c6 at 80 reverses Be3 versus Be1 from +0.35 to −0.85 (b5 swaps −0.22 and +0.29). At 94, Bc5 and Bd6 both meet ...a3 with Bxa3. After Bd6 T1 chooses ...Rb6 Bc5. After Bc5 it answers ...Rb5 with Bxb5 (79%) using the [other bishop](rules/bishops_against_rook.py). The effect of moving that bishop to f3 is small, reducing the Bc5 lead from +0.28 to +0.07.

```sh
python policy_probe.py master-00032:8 a4 e3 c3b1 --patch 1 c3
python policy_probe.py master-00032:49 h6 Bc2 g5f4 --patch 1 g5
python policy_probe.py master-00032:80 Be3 Be1 b5c6 --patch 1 b5
```

### Weighell–Carlsen, 4–40. Which knight should move?

At 4 T1 prefers Nf3 to Qxd4 by 1.45 logits. Removing Nb8 changes that to −1.79. Swapping the b8 state after block 1 gives −2.16 in the original and +1.63 in the edit. Against ...Nc6 after Qxd4, T1 retreats the queen to d1 or d3. After [Nf3 Nc6](rules/opening/center_tension.py) it picks Nxd4 (91%). At 10 the same developing move now [protects the pawn](rules/opening/alapin.py). After Nc3 T1 chooses ...Qxd4 (88%). A queen trade would then leave Black a pawn up. After Nf3 Qxd4 it plays Nxd4 (84%). Returning Nc6 to b8 reverses Nf3 versus Nc3 from +3.58 to −2.12 (block 1 c6 swaps −0.93 and +1.16).

At 14 Bd2 unpins the knight attacking Qd5 and prepares Bxc3. Moving the queen to d8 changes Bd2 versus Nxe5 from +1.93 to −4.22. At 22 d5 attacks Nc6 and uncovers Bc3 against Nf6. Returning Nc6 to b8 changes d5 versus Qb3 from +3.32 to −1.38. At 25 ...Na5 forks queen and bishop. The other bishop can take, when T1 answers Bxa5 with ...Qxa5 (91%). Moving Bc4 to e2 reverses ...Na5 versus ...Bg4 from +0.64 to −0.66 (block 1 c4 swaps −1.61 and +1.66). At 26 the leading continuation is [f3 exf3 gxf3 Bxf3 Rdg1](rules/defense/line_defense.py), opening the g-file for the attacked rook. Moving g2 to g3 changes f3 versus Rde1 from +0.13 to −2.74.

At 36 moving h4 back to h2 removes the pawn recapture after Rg5 Qxg5. The Rg5 lead over d6 changes from +2.55 to −4.28. At 37 [both knights can check on d3](rules/defense/diagonal_screen.py). The Nfd3+ lead over Ned3+ is +0.87. Moving Bc3 to d4 keeps the diagonal intact (+1.15). Moving the d5 pawn to d4 blocks it (−1.41). Swapping the d4 state after block 2 gives −1.47 and +0.88. The two d4 variants and the c6 edit at 10 also have separate history-free T1 labels in the fit.

After Ned3+ Kb1 Qf4, T1 chooses Rxg7+ (65%). Bc3 rules out ...Kxg7. After Nfd3+ Kb1 Qf4 the knight still screens g7, and T1 answers Rxg7+ with ...Kxg7 (99%). Kb1 is a conditional probe, since T1 first prefers Bxd3 after Nfd3+. At 39 ...f6 forks the attacking rook and bishop while screening g7 again. At 40 moving the played f5 pawn to f6 reverses Rxg7+ versus d6+ from +0.27 to −2.80. These interventions support the diagonal interpretation. They do not establish that T1 explicitly calculates the whole line.

```sh
python policy_probe.py master-00033:10 Nf3 Nc3 c6b8 --patch 1 c6
python policy_probe.py master-00033:25 Na5 Bg4 c4e2 --patch 1 c4
python policy_probe.py master-00033:37 Nfd3+ Ned3+ d5d4 --patch 2 d4
```

### Carlsen–Flaata, 5–75. Forks, pawn cover and back-rank pins

At 5 T1 answers ...Nd4 with c3 (83%). Advancing that pawn to c4 changes ...Nce7 versus ...Nd4 from +4.74 to −3.74. Swapping the c2 state after block 1 gives −0.54 and +3.46. After [Nce7 Nf3](rules/opening/closed_center.py), T1 plays ...Ng6 (68%) to cover e5. At 8 h4 threatens h5. Returning g3 to g2 removes the pawn recapture after ...Nxh4, reversing h4 versus Nc3 from +1.89 to −1.27. Developing the bishop to c5 also flips that margin to −0.53.

At 17 T1 declines ...Bxb4. It chooses [Qa4+](rules/material/checking_forks.py) (89%) after the capture, with Qxb4 safe after all eight evasions. Returning c4 to c2 blocks the queen. The ...Bb6 lead over ...Bxb4 changes from +3.86 to −2.22, and swapping the c2 state after block 1 gives −4.29 and +4.37. Moving Qd1 to d2 instead gives −3.67.

At 25 moving b4 back to b3 reverses ...cxb6 versus ...axb6 from +0.24 to −3.04. After ...axb6 White can [expand on the open rook file](rules/opening/queenside_expansion.py). T1 answers a4 Rxa4 with Rxa4 (92%) and then ...Bxa4 with Qxa4 (96%). Moving Ra1 to b1 changes a4 versus Nc3 from +0.28 to −3.66 (a1 swaps −0.91 and +1.04). At 27 ...Qc8 backs ...Bh3, and after Bxh3 T1 chooses ...Qxh3 (92%). At 29 returning Qc8 to d8 reverses ...Bh3 versus ...Bg4 from +0.82 to −3.39. At 33 T1 prefers ...gxf6 over ...Rxf6 by +0.19. Moving Ng6 to e7 opens the sixth rank (−1.66). After ...Rxf6 Ne4 it now favors ...Rh6 or ...Rg6 instead of retreating along the f-file.

At 46 gxh4 allows ...Nf4+ (94%) followed by ...Nxe2. Moving Ng6 to e7 changes Kg1 versus gxh4 from +1.20 to −2.14 (g6 swaps −2.00 and +0.33). At 52 Ng5 forks queen and rook. Moving Rf7 to d7 changes Ng5 versus Rab1 from +2.51 to −2.03 (f7 swaps −1.46 and +2.63). At 53 ...Nf4 threatens the other queen. After Nxh3 T1 follows ...Nxe2+ Rxe2 Rxh3. Moving Qe2 to c2 flips ...Nf4 versus ...Qf5 from +1.30 to −6.25. On gxf4 T1 chooses ...Rg6 (57%), pinning the knight to its king.

At 60 T1 follows [d6 cxd6 Qd5+ Qf7 Qxf7+ Kxf7 Rxd6](rules/material/central_batteries.py). At 72 Rxf8+ forces ...Qxf8. T1 then plays [Rd8](rules/material/back_rank_pin.py) (91%), attacking the pinned queen with a second rook. At 75 ...Rf5 allows ...Rxf8 after Rxf8+. Moving g3 to g4 puts that rook under pawn attack and changes ...Rf5 versus ...Qxd8 from +2.10 to −0.43. These lines test legal consequences of T1's choices. The state swaps isolate sensitivity to individual squares.

```sh
python policy_probe.py master-00034:17 Bb6 Bxb4 c4c2 --patch 1 c2
python policy_probe.py master-00034:26 a4 Nc3 a1b1 --patch 1 a1
python policy_probe.py master-00034:52 Ng5 Rab1 f7d7 --patch 1 f7
```

### Carlsen–Stojanovski, 5–38. The two long diagonals

At 5 T1 follows [...d5 cxd5 Nxd5 Bg2](rules/opening/contested_d_file.py). Returning Nf6 to g8 changes ...d5 versus ...Nc6 from +1.40 to −4.30 logits. The block 1 f6 swaps give −3.05 and +0.46. At 9 both b2 and d2 can recapture after ...Nxc3. Moving b2 to b3 reverses ...Nc7 versus ...Nxc3 from +1.40 to −4.77. Swapping the b2 state gives −4.77 and +1.00. At 12 T1 prefers d3 to d4 by +3.96. After d4 cxd4 Nxd4 it chooses ...Nxd4 (90%). Returning the knight on c6 to b8 reverses d3 versus d4 to −4.00.

At 14 the queen moves to e4. T1 meets ...e5 with Nxe5 (70%). The line ...Nxe5 Qxe5+ explains a cost of exchanging. T1 actually prefers ...Be7 after Nxe5. At 15 it [chases the queen](rules/material/queen_and_knight_exchanges.py) with ...f5 before White can play Ne5. After the played ...g6, Ne5 Nxe5 Qxe5 attacks h8 and c5. Moving Qe4 to a4 reverses Ne5 versus castling from +2.61 to −1.91 (e4 swaps −1.14 and +2.47).

At 18 T1 prefers Nxd7 to Nxc6 by +3.94. After Nxc6 Bxc6 Qxc6+ it chooses ...bxc6 (99%). Moving b7 to b6 makes Qxc6+ safe and flips the root margin to −3.08. The b7 swaps give −2.50 and +3.31. At 25 ...Ne6 covers c5 against Be3. T1 follows Bxc5 with ...Nxc5 (88%). Moving Be3 back to c1 changes ...Ne6 versus ...Rfd8 from +2.22 to −0.25. Moving b2 to b3 instead removes the [recapture on c3](rules/material/long_diagonal_exchanges.py) and reverses ...Ne6 versus ...Bxc3 from +4.50 to −6.10 (b2 swaps −4.28 and +4.73).

At 27 ...Rfd8 backs Qd7 while keeping ...Rxc6 available. After ...Rcd8 T1 chooses Bxc6 and then ...bxc6 (87%). At 29 ...b6 protects c5 and lets Qd7 guard a7 when Nc6 moves. After ...Ned4 Bxd4 Nxd4 without ...b6, T1 picks Qxa7 (51%). With ...b6 and Rfd1 inserted, T1 chooses Qxd7 (65%) and answers Qxa7 with ...Qxa7 (78%). At 33 returning Rd8 to f8 changes ...Nxd4 versus ...cxd4 from +0.95 to −4.03 (d8 swaps −2.09 and +0.41). T1 then prefers ...Bxd4. The [knight recapture](rules/material/knight_screen.py) would leave Qd7 exposed. At 34 chasing the knight before exchanging queens allows ...Ne2+ (59%). Nxe2 then loses the queen to ...Qxa4 (92%).

At 38 moving the c8 rook to a8 reverses d4 versus Bxc6 from +1.44 to −4.25 (c8 swaps −1.55 and +1.84). T1 answers d4 with ...cxd4 (35%) and then plays Nb5 (66%). The pawn and knight have both cleared the c-file. After ...d3, T1 chooses Rxc6 (54%) and answers ...Rxc6 with Bxc6 (92%). From c6 the bishop attacks the other rook on d7.

Moving Rd7 back to d8 removes that tempo. Kf1 versus d4 goes from −0.26 to +1.24. In a fresh FEN evaluation T1 chooses [Kf1 Nb4 Ke2](rules/rook_coordination.py), giving the last move 73%. After ...Nb4, waiting allows ...Rxd3 Rxd3 Nxd3. Ke2 lets the king take the last knight. The same defense works after ...Ne5. These are conditional continuations. The edits and swaps test dependence on particular squares and cannot establish how far the network looks ahead.

```sh
python policy_probe.py master-00035:18 Nxd7 Nxc6 b7b6 --patch 1 b7
python policy_probe.py master-00035:25 Ne6 Bxc3 b2b3 --patch 1 b2
python policy_probe.py master-00035:33 Nxd4 cxd4 d8f8 --patch 1 d8
python policy_probe.py master-00035:38 d4 Bxc6 c8a8 --patch 1 c8
```

### Transfer to adjacent positions in games 34 and 35

The [variation probe](variation_probe.py) replaced the played move at each labeled root with T1's highest-ranked alternative and compared the two models' replies. It found 111 distinct inputs outside the label database with at least two legal replies. The readout and rules from `e72d080` agreed with T1 exactly 36 times and within three percentage points 39 times. After fitting games 34 and 35 together, these counts rose to 45 and 49. There were 21 new exact matches and 12 lost ones. These nearby branches share opening moves with the two games. Agreement here measures local transfer and gives no estimate of playing strength.
