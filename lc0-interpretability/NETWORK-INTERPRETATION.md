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
