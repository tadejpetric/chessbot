# A no-search LC0 case study

The project now includes [six additional positions](SUITE.md), with paired board edits, activation sweeps, and tactical regression tests. This report covers the original Morphy position.

The migrated Python rule engine exposes composable chess evidence, a proof chooser and a fitted checkpoint predictor. For adding strategies and evaluating games, see the [guide to adding a rule](CODEBASE.md#add-a-strategy), [architecture](ARCHITECTURE.md) and [network interpretation guide](NETWORK-INTERPRETATION.md).

Paul Morphy–Alonzo Morphy, New Orleans, 1849. White to move before move 20 after `19...Qc4`. The workspace dataset identifies this position as `master-13302`, ply 38. The game continued `20.Rxf7+ Kg8 21.Rf8#`. The experiment replays all 38 plies from the dataset PGN. [Dataset game](../datasets/lc0-positions/master-games.pgn#L284779) · [Position table](../datasets/lc0-positions/positions.tsv)

```text
8  r . . . . k . r
7  p p p . R p p p
6  . b . . . . . .
5  n . . Q . . . .
4  . . q . . . . .
3  B . . . . N . .
2  P . . . . P P P
1  . R . . . . K .
   a b c d e f g h

r4k1r/ppp1Rppp/1b6/n2Q4/2q5/B4N2/P4PPP/1R4K1 w - - 3 20
```

With the local `t1-256x10-distilled-swa-2432500` checkpoint, a single forward pass gives White **99.403% win, 0.475% draw, 0.122% loss** and **Q = +0.99281**, where Q is win probability minus loss probability. The root policy puts **26.36%** on **Rxf7+**, first out of 56 legal moves. A targeted activation swap singles out an attention message from **e6 to f7** that can reverse the preference between `Rxf7+` and `Rxc7+`. The message is sensitive to the queen's support of f7. The experiments also expose a gap in the model's treatment of the actual forced mate.

## What the two no-tree evaluations pick

The root policy assigns logits to source–destination pairs in a single evaluation. The engine filters to legal moves and normalizes their logits. The value head produces one WDL estimate for the input position. To test the other interpretation of “evaluate all possible moves,” we also evaluate each legal child once and rank by its value from White's perspective. The native LC0 `policyhead` and `valuehead` modes verify the choices. Both modes use no MCTS. Everything after those measurements is an experimental intervention or a chess-rule check. [LC0 instamove modes](../lc0-cpu-local/src/search/instamove/instamove.cc#L84)

| Move | Root policy | Child Q, White perspective | Chess idea and an immediate defense |
|---|---:|---:|---|
| **Rxf7+** | **26.36%** | +0.99188 | The capture opens the bishop diagonal and adds a rook check. Black must move the king. Both legal replies allow mate. |
| **Rxc7+** | 17.63% | **+0.99771** | The rook wins a pawn and attacks the queen on c4 while the bishop gives discovered check. `...Bc5` blocks the check and shields the queen. `...Kg8` also survives the next move. |
| **Qd7** | 11.34% | +0.99306 | Threatens `Re8#`. `...Bc5` blocks the bishop's line, so `Re8+` becomes a single check and `...Rxe8` is possible. |
| **Re4+** | 10.68% | +0.99766 | Discovered check and a direct attack on the queen along the fourth rank. `...Kg8` survives the next move. |
| **Rbe1** | 6.09% | +0.98796 | Supports the forward rook on the e-file. Black has time for `...c5`, which blocks the a3–f8 diagonal. |

These chess features explain why the alternatives merit consideration. The experiment directly traces part of the network's preference for `Rxf7+` over `Rxc7+`. The table leaves the remaining policy logits as observations. The near tie between `Rxc7+` and `Re4+` under child Q makes the selection criterion important.

## The forced line

White is two pawns down with the same complement of other pieces. The winning feature is the attack on the king. Moving the e7 rook to f7 opens the bishop's a3–f8 diagonal and gives a second check up the f-file. The queen supports f7 along d5–e6–f7, ruling out `Kxf7`.

- **`20...Kg8 21.Rf8#`.** The rook attacks g8 and vacates f7, uncovering a queen check along d5–g8. The a3 bishop protects the rook on f8. Black's g7 and h7 pawns occupy flight squares, and the rook controls h8.
- **`20...Ke8 21.Qd7#`.** The queen covers d8 and e8, the rook on f7 protects d7 and controls e7, and the bishop covers f8.

An exhaustive legal-move check finds zero immediate mates and exactly one first move that forces mate on White's next turn. The two branches are also independently derived by the symbolic program.

## What drives the network's outputs

[The NumPy forward pass](network.py) decodes the checkpoint tensors and runs the classical 112-plane encoder, fixed positional map, square gates, ten transformer blocks with Smolgen attention biases, and both readouts. This older transformer is smaller and easier to instrument than the BT4 models in the workspace notes. At the final policy readout, each move's logit is a scaled dot product of a source-token query and a destination-token key. The value head reads a concatenation of features from all 64 square tokens. In the native FEN-only comparison, all legal moves agree and the largest prior difference is 0.000270, consistent with the NumPy softmax and LC0's approximate exponential. Based on rounded native WDL, the full-history prediction is 994/5/1 per mille. The full history raises the Python prior of `Rxf7+` from 15.55% to 26.36%. [LC0 encoder](../lc0/src/neural/encoder.cc#L134) · [BLAS attention and readouts](../lc0-cpu-local/src/neural/backends/blas/network_blas.cc#L259) · [Legal-policy normalization](../lc0-cpu-local/src/neural/wrapper.cc#L134)

### Board interventions

Only the current piece-placement channels change. The seven past snapshots and auxiliary planes stay fixed. These positions are static counterfactuals, so their edited boards can disagree with their recorded histories. The table uses the edited board for legality. The pairwise margin is `logit(Rxf7+) − logit(Rxc7+)`, which is independent of the other legal moves included in the softmax.

| Current-board edit | White win | `Rxf7+` prior | Margin vs. `Rxc7+` | Top move | Does `Rxf7+` force mate next turn? |
|---|---:|---:|---:|---|---|
| None | 99.403% | 26.36% | +0.402 | Rxf7+ | Yes |
| Black bishop b6→e6 | 99.285% | 2.05% | −2.332 | Rxe6+ | No |
| Black bishop b6→d8 | 99.680% | 18.17% | +0.382 | Re4+ | Yes |
| Add black pawn on e6 | 96.020% | 8.80% | −0.925 | Qd7 | No |
| Add black pawn on d6 | 36.010% | 69.13% | +6.130 | Rxf7+ | No |
| Black pawn h7→h6 | 98.303% | 29.94% | +0.382 | Rxf7+ | No |
| Black pawn a7→a6 | 99.596% | 22.55% | +0.162 | Rxf7+ | Yes |

**Policy route through e6 and f7.** Occupying e6 cuts the queen's line to f7 and allows `...Kxf7`. Two different blockers reverse the pairwise preference. The bishop relocation changes no material and leaves White's estimated win probability high. Moving that same bishop to d8 preserves the queen's line and leaves the pairwise margin nearly intact, even though `Re4+` takes first place overall.

A swap of one square's residual vector at a time localizes the biggest late effect of the e6-bishop edit to f7, the root move destination. Copying that final f7 vector into the clean run takes the margin from **+0.402 to −2.162**. Copying the clean f7 vector in the other direction restores a positive margin (**−2.332 to +0.210**) while leaving the donor's other final tokens in place. The f7 patch affects the destination key for `Rxf7+` and leaves the comparison logit for `Rxc7+` unchanged by construction.

Among 960 tested sender/receiver/head/block combinations, the largest absolute effect on the pairwise margin came from **block 2, head 4** (blocks numbered from 1, heads from 0). We temporarily replaced the single term `attention[f7,e6] × V[e6]` in the head's output with the same term from the b6→e6 donor pass. The rest of the attention sum stayed fixed. The intervention uses the actual decoded tensors and both passes' activations. It changes no board planes or legal moves in the recipient pass.

| Clean-board intervention | `Rxf7+` logit | `Rxc7+` logit | Pairwise margin |
|---|---:|---:|---:|
| Unpatched | 2.309 | 1.907 | +0.402 |
| Swap edge weight only | 2.323 | 1.896 | +0.428 |
| Swap the value vector on that edge only | 2.096 | 2.014 | +0.082 |
| Swap the entire weighted message | 1.592 | 2.144 | **−0.553** |
| Read out only the induced change at final f7 | 1.562 | 1.907 | **−0.345** |
| Restore final f7 after the message swap | 2.346 | 2.144 | +0.201 |

The direct message intervention carries information from e6 to f7 early enough to change several later tokens. The final f7 vector alone carries enough of that change to flip the pairwise decision. Swapping the clean message back into the edited pass recovers 0.504 logit units of the margin, leaving it negative. These interventions link the queen-ray obstruction to a concrete route in this context. They leave the head's behavior on other positions and the upstream computation of the relevant features open. The weight-only swap holds the other contributions fixed, so the resulting sum can differ from a renormalized attention distribution. [All square interventions](results/square_patches.csv) · [All tested attention messages](results/attention_patches.csv) · [Targeted interventions](results/case.json)

**Value and the bishop's open diagonal.** A pawn on d6 blocks a3–f8, cuts off `Qd7#`, and removes the bishop's protection of f8 in the other branch. The win estimate falls from 99.403% to 36.010%. The comparison with a pawn on e6, which adds the same material, points to piece placement and the attack on the king as major drivers of the value. `Rxc7+` loses its discovered check on the edited board and falls sharply in the policy, while `Rxf7+` still checks with the rook. This is a case where the policy emphasizes a forcing move even as value sharply downgrades the position.

Swapping only the **d6** vector after block 3 from the pawn-on-d6 pass into the clean pass reduces the win estimate to **77.863%**. Swapping only the **f8** vector after block 6 reduces it to **96.230%**, moving win log-odds from **5.115 to 3.240**. The reciprocal f8 patch raises the edited board's win estimate from **36.010% to 60.122%**. The f8 square already contains the king and lies on the bishop's diagonal through e7. It is also the eventual rook mate square. These interventions show that the d6 edit influences the king token and that the king token contributes causally to value. A feature specifically encoding future `Rf8#` and a full account of the WDL output remain open.

### How far does the implicit look-ahead go?

The model routes information about an intervening square into a candidate destination and treats the king's exposure as important for root value. That supports computing conditions of a tactical continuation within the forward pass. The probes offered little support for the two exact finishing moves being represented at the root.

- With the e6-bishop donor, the largest absolute pairwise margin changes at future mate destinations f8 and d7 are **0.106** and **0.064** logit units across the square scans, versus **2.565** at the immediate destination f7. The model may carry information about future moves elsewhere. This patch only asks how much the chosen edit changes the signals at each square.
- The h7→h6 edit creates a legal `...Kh7` after `...Kg8 Rf8+`. This breaks the forced mate. `Rxf7+` still leads the policy, and its prior rises. In the corresponding square scans, the largest absolute margin changes at f8 and d7 are **0.061** and **0.011**.
- Native policy-only replay after the actual `20.Rxf7+ Kg8` picks **`21.Rxg7+`**. The Python policy assigns it **53.22%**, with mate **`21.Rf8#`** second at **13.26%**. This position's estimated win probability is only **77.04%**. On the other branch, after `20...Ke8`, both implementations pick the correct **`21.Qd7#`**. A correct root decision therefore coexists with a missed mate in the model's greedy continuation.

This one-board experiment provides evidence for a specific local computation useful to look-ahead. An explicit two-branch simulation inside the weights remains unverified. The distinction follows Jenner et al.'s use of counterfactual activations to test future-square relevance in LC0. The supplied articles motivated starting with readable computations in the weights and validating their role with interventions. [Evidence of Learned Look-Ahead](https://papers.nips.cc/paper_files/paper/2024/hash/37d9f19150fce07bced2a81fc87d47a6-Abstract-Conference.html) · [Neural Networks Are Already Clean](../articles/Neural%20Networks%20Are%20Already%20Clean.html) · [Sparks of Weight-Space Programming](../articles/Sparks%20of%20Weight-Space%20Programming_%20LLMs%20can%20natively%20read%20%26%20write%20neural%20network%20weights.html)

## The score-free program

`reasoning.choose_move(board)` accepts a `chess.Board`, the same board/history object passed to the neural encoder. For this position, the program identifies a legal rook capture that checks, opens a bishop check, and is guarded by a queen. It generates every legal reply to this double check and verifies that the rook or queen has a finishing mate in each branch. The CLI prints the move and both mating branches. There are no learned or hand-tuned chess scores, fixed square names, or FEN matches in the rules. The game position is only the default CLI input.

The proof procedure makes explicit the continuation that the model's root output only partially reflects. The original rule returns the reflected move on the color/rank mirror, still proves the motif after a7→a6, and abstains when the support ray or either branch is broken in the selected edits. Each new rule also returns its move with supporting board facts and variations. [Symbolic program](reasoning.py)

## Reproduce

From the workspace root, with Python 3.11+ and `protoc` available, create a local environment and generate the Python protobuf binding from the workspace schema. Use a protobuf runtime at least as new as the binding generated by your compiler.

```sh
cd lc0-interpretability
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
protoc -I ../lc0/proto --python_out=. ../lc0/proto/net.proto

.venv/bin/python reasoning.py
.venv/bin/python reasoning.py --fen 'r4k1r/ppp1Rppp/1b6/n2Q4/2q5/B4N2/P4PPP/1R4K1 w - - 3 20'

OPENBLAS_NUM_THREADS=1 .venv/bin/python experiment.py
```

The measured run used Python 3.14.8, NumPy 2.5.4 with OpenBLAS, python-chess 1.999 (chess 1.11.2), protobuf 7.36.1, and the workspace LC0 v0.34.0-dev BLAS binary. `experiment.py` took about a minute with a single BLAS thread. It can run with `--skip-native` when the local binary is unavailable. The input implementation is scoped to the legacy T1 classical format and the supplied played history. It can also reproduce LC0's repeated-history fill for this bare FEN. The study selected a position where the small checkpoint chose the played mate and then inspected the same position throughout, so the effects describe this case rather than a population of positions.

- [case.json](results/case.json) records the checkpoint hash, game prefix, all root priors and child evaluations, exact reply checks, counterfactuals, and native comparisons.
- [square_patches.csv](results/square_patches.csv) contains 2,112 square/boundary interventions across three donors. Boundary 0 is the completed embedding, and boundary 10 is the last encoder block output.
- [attention_patches.csv](results/attention_patches.csv) contains the scoped set of 960 individual message replacements for the b6→e6 donor. Both patch files report changes relative to the clean root in the `Rxf7+` vs. `Rxc7+` logit margin and in White win log-odds.
