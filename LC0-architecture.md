# Leela Chess Zero architecture notes

These notes describe the two BT4 checkpoints in `nets/`, including the policy-tuned variant. Other Lc0 checkpoints can use different input and embedding formats.

## Board encoding

The encoder emits 112 planes of 8 × 8 values. Read across the planes at a single square to get that square’s 112 raw features. The board and its history use the current side to move as “us.” When Black is to move, the ranks are flipped.

Channels 0–103 are eight consecutive blocks of 13. Block `h` starts at `13 × h`, with `h = 0` for the current position and `h = 7` for seven plies ago.

| Offset within block | Feature |
|---|---|
| 0–5 | Our pawn, knight, bishop, rook, queen, king, in that order |
| 6–11 | Their pawn, knight, bishop, rook, queen, king, in that order |
| 12 | Whether this position had already occurred at least once, copied to every square |

An empty square has zeros in all 12 piece channels. Missing snapshots depend on the engine’s history-fill setting.

Both BT4 checkpoints use `INPUT_CLASSICAL_112_PLANE`. The remaining channels are constant across the 64 squares for a given input.

| Channel | Feature |
|---:|---|
| 104 | Our queenside castling right |
| 105 | Our kingside castling right |
| 106 | Their queenside castling right |
| 107 | Their kingside castling right |
| 108 | Black to move |
| 109 | Raw halfmove clock, in plies since the last pawn move or capture |
| 110 | Always zero, formerly the move-count slot |
| 111 | Always one |

The all-ones plane helps convolutional models distinguish the board interior from zero padding. In BT4’s per-square affine projection, its contribution can be absorbed into the bias.

History gives the network examples of recent moves and short repetition cycles. The engine tracks rule state separately and generates legal moves, including en passant. With two consecutive snapshots, the network can infer a just-played double pawn push. Some other Lc0 input formats encode an explicit en passant mask. AlphaZero reported a small empirical benefit from including prior positions. The size of that benefit for BT4 and the best history length for BT4 are open in these notes.

[Position encoder](lc0/src/neural/encoder.cc#L134) · [AlphaZero history discussion](https://arxiv.org/pdf/2111.09259#page=6)

## BT4 embedding and Transformer

1. **Flatten the current piece placement.** Take channels 0–11 from all 64 squares in square order, yielding `64 × 12 = 768` input values.
2. **Generate board-dependent features.** A learned affine layer maps the 768 values to `64 × 512 = 32,768` outputs. Think of this as one `768 × 512` weight matrix per destination square, plus a bias for each output. Each square’s 512 features can depend on pieces anywhere on the board. The weights live in BT4 as `ip_emb_preproc_w` and `ip_emb_preproc_b`. This step has 25,165,824 weights plus biases.
3. **Embed each square.** Append its 512 generated values to its 112 raw features. A shared `624 × 1024` affine projection maps each square to width 1024, followed by Mish and layer normalization.
4. **Apply the embedding gates and feed-forward block.** Each square and channel has a learned scale and offset. A `1024 → 1536 → 1024` feed-forward block follows, with a residual connection and layer normalization.
5. **Run the Transformer.** The first attention block receives 64 tokens of width 1024. BT4 has 15 Transformer blocks with 32 attention heads. Smolgen adds board-dependent biases to the attention logits for pairs of squares.

The square order and square-specific projections give the model positional information at embedding time. The 512 generated features have learned meanings. BT4’s backend computes the dense embedding for each evaluated position. Stockfish-style NNUE instead maintains a feature accumulator that can be updated incrementally as pieces move.

[Weight-format loader](lc0/src/neural/loader.cc#L147) · [CPU embedding and encoder code](lc0/src/neural/backends/blas/network_blas.cc#L603) · [Lc0 Transformer architecture](https://lczero.org/blog/2024/02/transformer-progress/)

## Outputs and search

- **Policy** supplies a prior for every legal move in the input position. The engine extracts the legal moves’ logits and normalizes them together. One network evaluation gives the entire legal-move distribution.
- **Value** supplies a win/draw/loss estimate for the input position, from the side-to-move perspective. Evaluating a child position gives a new estimate from the child’s perspective.
- **Moves left** estimates the remaining game length in plies.
- **Search value** is maintained by the tree search for each explored move. It accumulates evidence from evaluated continuations.

Lc0’s classic search uses PUCT to allocate visits. It combines the current search value with an exploration bonus based on the policy prior and visit counts. The engine follows a path to a leaf, evaluates it if needed, and backs up the result along that path. It can batch several leaf evaluations. With 20 legal moves, the engine can search a promising branch several plies deep while other root moves still have zero visits.

For example, the policy may like a pawn capture. After the search finds a strong reply, it can rank the capture below a quiet move. The root value is a single estimate for the position, independent of how many legal moves appeared in the policy distribution.

In the self-play training loop, search visit distributions provide a policy target and game outcomes provide a value target. During play, the weights are fixed and the tree statistics update as search proceeds.

[Policy normalization](lc0/src/neural/wrapper.cc#L134) · [PUCT selection](lc0/src/search/classic/search.cc#L1705) · [Lc0 training](https://lczero.org/blog/2018/10/lc0-training/)
