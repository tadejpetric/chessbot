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
