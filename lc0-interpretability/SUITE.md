# Six more no-search LC0 case studies

All six positions come from the supplied master-game PGN and position table. Each was selected because it had a distinct chess mechanism and the T1 checkpoint's root policy agreed with the played move. This is a set of case studies selected for interpretability. It gives no estimate of how often the symbolic program agrees with LC0 on unscreened play.

The [original Morphy experiment](README.md) used the same `t1-256x10-distilled-swa-2432500` checkpoint and the same NumPy forward pass. Every clean input in this suite includes the actual played history. Native LC0 checks both no-tree decisions. `policyhead` evaluates the root once and ranks all legal moves by prior. `valuehead` evaluates each legal child once, with exact handling of a terminal result, and ranks by Q from the original mover's perspective. The follow-up evaluations shown below are separate probes, with no backup into the root.

| Case and position | Root W/D/L for the side to move | Policy choice and prior | Child-value choice |
|---|---:|---|---|
| Carlsen–Svidler, White to move on 37 | 44.88% / 52.57% / 2.55% | **Qc8#**, 48.44% | Qc8# |
| Kasparov–Andersson, White to move on 20 | 66.89% / 30.42% / 2.70% | **Nd6+**, 94.46% | Nd6+ |
| Fischer–Mecking, White to move on 20 | 30.64% / 56.14% / 13.22% | **Rxf6**, 92.87% | Rxf6 |
| Nakamura–Carlsen, Black to move on 27 | 8.47% / 46.35% / 45.18% | **Ng6**, 95.69% | Ng6 |
| Hou–Zhang, White to move on 43 | 92.05% / 7.36% / 0.60% | **Qg4**, 50.89% | Qg4 |
| Carlsen–Agdestein, Black to move on 38 | 97.20% / 2.42% / 0.38% | **Rc1+**, 24.99% | Rc1+ |

## Measurements

For each case, the first piece relocation disrupts the named tactic. At least one further relocation preserves it. Only current placement channels are edited. The original history and auxiliary planes stay fixed, and the edited board supplies its own legal moves. These are static counterfactuals, so some edited inputs are inconsistent with the recorded prior positions. Even matched relocations change other chess geometry. The strongest claims below use the exact legal consequence and the activation intervention together.

Each primary donor supplies **704 single-square residual swaps** over boundaries 0–10 and **960 individual attention-message swaps** over ten blocks, eight heads, and 12 case-specific source and receiver pairs. A message swap replaces one term `A[head, receiver, sender] × V[head, sender]` in the clean sum with its donor counterpart. The rest of the attention sum stays fixed. The tables use the difference between two fixed raw policy logits, target minus rival. This isolates those logits from legal-policy normalization. If an edit makes the exact rival move illegal, its raw output remains in the JSON as a diagnostic and must not be interpreted as a legal preference. Value effects are tracked in win log-odds and reported with WDL. Head numbers start at zero and block numbers start at one. Boundary 0 is the completed embedding.

The largest effects below are selected from these within-case sweeps. An attention message changes an output under intervention, but its source may already incorporate distributed context. A square supporting a later move can also be relevant to the current position. This experiment uses the causal patching approach applied to LC0 by Jenner et al. and checks the motifs against explicit legal lines. [Evidence of Learned Look-Ahead](https://papers.nips.cc/paper_files/paper/2024/hash/37d9f19150fce07bced2a81fc87d47a6-Abstract-Conference.html)

## 1. Back-rank mate with a newly opened guard

**Carlsen–Svidler, `master-02577`, ply 72.** The queen on f5 reaches c8 and checks across the eighth rank. The move vacates f5 and opens the bishop's e4–f5–g6–h7 diagonal, closing the king's only potential escape. `Qh7+ Kf8` gives check without closing the back rank. `Rxh5` removes the h5 pawn and threatens along the h-file, but `...Rh2+` is the network's preferred reply at 43.0%, followed by `...Qh2+` at 34.9%. Exact child handling scores `Qc8#` as a win. The root value favors a draw at 52.57%, even with mate available. [Game in dataset](../datasets/lc0-positions/master-games.pgn#L55423)

**Causal probes.** Moving the bishop **e4→f3** preserves the check while opening `...Kh7`. White's win estimate falls from **44.88% to 12.25%**, yet `Qc8+` rises from **48.44% to 66.42%** and the margin over `Rxh5` increases from **+0.831 to +1.762**. The control **e4→d3** preserves the opened diagonal and mate. Its win estimate is **25.36%**, which shows the value is sensitive to additional aspects of the bishop placement.

Replacing just the e4 embedding with the donor's empty square reduces win log-odds by **3.507** while adding **2.059** to the move margin. The largest tested message effect on the margin is **g8→c8**, block 10 head 1, adding **0.222**. Most of that change is reproduced when only the edge's attention weight is replaced. Restoring final c8 restores the original margin. This connects the king token to the checking destination. Its direction is evidence for the checking move remaining attractive after the escape opens. The symbolic rule checks the escape explicitly and declines `Qc8+` in the disrupted case. [Result and patch data](results/suite/back_rank/)

## 2. Royal knight fork with a reply-independent capture

**Kasparov–Andersson, `master-11509`, ply 38.** White has no queen. After **`Nd6+`**, the d6 knight attacks both e8 and the queen on b7. The only legal replies are `Kf8`, `Ke7`, and `Kd7`; `Nxb7` follows each, with no immediate recapture on b7. `Rd1` aligns the rook with the d-file, but Black can move the queen or carry on with the material advantage. Its White child Q is **−0.999**, compared with **+0.565** for `Nd6+`. On all three fresh follow-up passes, **`Nxb7` ranks first with 91.6–93.3%**. [Game in dataset](../datasets/lc0-positions/master-games.pgn#L248079)

**Causal probes.** Moving the queen **b7→c7** leaves the knight check legal and removes the prize. The `Nd6+` prior falls from **94.46% to 1.93%**, White win from **66.89% to 0.02%**, and the margin over `Rd1` from **+6.205 to −0.666**. Moving the bishop **d8→e7** instead preserves the apparent fork but permits `...Bxd6`. The policy still ranks `Nd6+` first at **9.26%** amid a diffuse distribution, and White win is **0.08%**. Moving **h7→h6** preserves the tactic and leaves the prior at **94.40%**.

The largest margin edge is **b7→d6**, block 10 head 0. Its attention weight goes from **0.828 to 0.065** in the queen-moved pass. Swapping the message reduces the clean margin by **2.793** and the win estimate to **48.25%**. This patch leaves a positive margin, and the clean message alone fails to rescue the donor preference. The queen square is relevant to the immediate fork and is also the future capture square. This is consistent with the checkpoint using information about the prize, and the continuation passes show it can execute the capture. The symbolic rule proves every reply and checks that the knight survives its capture. [Result and patch data](results/suite/royal_fork/)

## 3. Absolute pin changes which recapture is legal

**Fischer–Mecking, `master-08502`, ply 38.** The g3 rook pins the queen on g7 to the king on g8. **`Rxf6`** takes the f6 rook. The queen attacks f6 geometrically but cannot play `Qxf6`, which would expose g8. It can move along the pin ray with `...Qxg3`, and `hxg3` then recaptures it. Native policy after `Rxf6` prefers `...Qxg3`, with a **55.8%** prior in Python. After that reply the model favors `hxg3` at **94.0%**. **`Rxg7+`** instead exchanges the g3 rook for the queen and lets `...Kxg7` resolve the pin, leaving the f6 rook in place. The model gives `Rxf6` child Q **+0.511** and `Rxg7+` **−0.992**. White's queen and material deficit explain why creating this capture changes the practical outlook. [Game in dataset](../datasets/lc0-positions/master-games.pgn#L183574)

**Causal probes.** Moving **Kg8→h8** makes `...Qxf6` legal. White win drops from **30.64% to 0.41%** and the margin over the same g3→g7 probe move reverses from **+3.868 to −1.699**. Moving **a5→a4** keeps the pin and leaves `Rxf6` first at **92.26%**. A harder control moves the pinner **g3→g4** along the same ray. `Qxf6` is still illegal, so the symbolic program still finds `Rxf6`. LC0 now prefers `Rxg7+` from g4, and its win estimate is just **0.03%**. The knight and pawns cannot recapture a queen on g4 as the h2 pawn could on g3, so the local pin test has outlived important surrounding tactics.

The strongest tested policy message is **g8→g7**, block 7 head 6. The swap moves the clean margin **−1.624**, mostly by raising the rival `Rxg7+` logit **+1.481**. The `Rxf6` logit falls only **0.143**. Another g8→g7 edge, block 5 head 5, has the largest tested value effect and moves White win from **30.64% to 19.95%**. The strongest late square effect on value is the **g7 queen token** after block 7, with **−2.441** win log-odds. This is evidence that the king–defender relation contributes to both heads. The score-free rule asks whether the apparent recapture is legal, which also preserves legal captures along the pin line. [Result and patch data](results/suite/absolute_pin/)

## 4. A forcing defense rejects a legal but losing escape

**Nakamura–Carlsen, `master-02922`, ply 53.** White's g3 queen checks the king along the g-file. Black can play **`Ng6`** or `Kh8`. `Ng6` interposes and `Qxg6+` can be met by `hxg6`. `Kh8` leaves **`Qg7#`**, supported by the h6 bishop. The unrestricted fresh pass after `Kh8` chooses `Qg7#` with **58.5%**. The root gives Black Q **−0.367**, while the child values for `Ng6` and `Kh8` from Black's perspective are **+0.052** and **−0.977**. White's threats drive the poor estimate, and the safer move markedly improves it. [Game in dataset](../datasets/lc0-positions/master-games.pgn#L62884)

**Causal probes.** Moving **Bh6→f4** allows **`Kh8 Qg7+ Kxg7`** and also admits `Kf8` at the root. Black win rises from **8.47% to 32.71%**. `Ng6` remains first but falls from **95.69% to 75.50%** and its margin over `Kh8` falls from **+3.099 to +1.196**. The control **b6→a6** leaves `Qg7#` intact and `Ng6` at **96.13%**.

Replacing the **g7 token** after block 4 reduces the clean margin by **2.311**. The strongest tested message sends **g7→h8** in block 10 head 4 and raises only the rival's logit by **0.960** in the pair, with almost no direct value effect. Restoring g6, the preferred move's final destination, does not remove this effect, which reached the rival's destination. This is evidence for a signal from the future mating square to the currently tempting king escape. Since g7 lies on the current checking ray as well, what the token encodes about a hypothetical queen on g7 remains unresolved. The symbolic rule keeps the alternatives open if more than one evasion survives the opponent's next move. [Result and patch data](results/suite/only_evasion/)

## 5. Quiet move prepares a mating square

**Hou–Zhang, `master-10687`, ply 84.** **`Qg4`** gives no check. It lines the queen up with g7, next to the king’s corner. The f6 pawn protects g7. All **20** Black replies leave **`Qg7#`**, including `Kh7` and `Re7`. After `...Re7`, Black's f7 pawn blocks its own rook from capturing on g7. The immediate check **`Qe8+`** instead allows `...Kh7`, after which White has no mate in one. The root gives `Qe8+` **23.54%** and the quiet move **50.89%**. The all-child value test also prefers `Qg4` with Q **+0.991**. Fresh policy passes after **all 20 replies** choose `Qg7#` with priors ranging from **70.2% to 92.4%**. Native LC0 confirms each choice. [Game in dataset](../datasets/lc0-positions/master-games.pgn#L230877)

**Causal probes.** Moving **f6→f5** removes the queen's guard, so **`Qg4 Kh7 Qg7+ Kxg7`** is legal. The `Qg4` prior falls from **50.89% to 0.16%**, and White win drops from **92.01% to 71.02%**. Moving the black rook **d7→g8** independently breaks the route, allowing `...Rxg4`. `Qg4` then receives **0.22%**, with White win at **16.03%**. Moving **a2→a3** preserves the tactic and leaves `Qg4` first at **49.59%**.

The largest measured effects reveal two connected routes. Donor message **f6→g7**, block 5 head 0, drops White win to **60.04%** and the move margin from **+0.771 to −2.232**. Donor message **g7→g4**, block 10 head 1, takes the margin to **−2.537**. In the second swap, the change in message content alone is enough to reverse the preference, while changing only the edge weight leaves a margin of **+0.006**.

To test the two edges together, the experiment first changes just the early f6→g7 message. It then extracts the resulting late g7→g4 message and transplants **only that late message** into a clean pass. The margin becomes **−0.543**, sufficient to reverse `Qg4` versus `Qe8+`. Restoring the clean late message in the early-patched pass recovers **1.585** logit units, to **−0.648**. The intervening blocks may use other tokens too. The result traces a contribution from the pawn through a message to the future mate square and a later message from that square to the immediate move. The token could encode a future queen, or it could carry attack and support features that matter to the next decision. The symbolic rule makes the tactical plan explicit by proposing the quiet threat and verifying each legal reply. [Result and patch data](results/suite/quiet_threat/)

## 6. Front-rook sacrifice clears the file for the rear rook

**Carlsen–Agdestein, `master-00274`, ply 75.** The c2 rook can check with **`Rc1+`**. White's only answer is **`Bxc1`** from e3. The second rook on c7 then has a clear path to c1 and delivers **`Rxc1#`**. The king's own f2, g2 and h2 pawns close its escapes. **`Qa1+`** gives a superficially similar back-rank check, but **`Rb1`** is a viable interposition. It is the network's choice after `Qa1+` at **99.4%**. **`d4`**, the runner-up at **20.21%**, attacks the e3 bishop without forcing a reply to the king. Its Black child Q is **+0.992**, compared with **+0.999** for `Rc1+`. A fresh pass after the forced capture of the first rook assigns **89.5%** to `Rxc1#`. [Game in dataset](../datasets/lc0-positions/master-games.pgn#L5645)

**Causal probes.** Moving the rear rook **c7→d7** drops the `Rc1+` prior from **24.99% to 0.46%**, and Black win falls from **97.24% to 73.96%**. The move also creates a new direct capture on d6, which contributes to the changed policy. A second edit **d5→c5** leaves both rooks where they started but blocks the rear rook's path, and the prior likewise falls to **0.62%**. The control **g5→g4** preserves the tactic and leaves `Rc1+` first at **21.32%**.

The largest square effect on the pairwise policy margin is at **c1** after block 9, reducing it by **4.821**. A clean c1 vector transplanted back into the edited pass brings its margin over `Qa1+` to **+1.014**, close to the clean **+1.046**. In the scoped message scan, **c7→c1**, block 8 head 0, reduces the margin by **1.084**, just enough to flip the pairwise preference. Restoring final c1 recovers most of that single edge's effect. The c7 source can influence the root even though its rook has no move to c1 until the front rook leaves c2. Because first and third plies use the same destination, this tests the effect of the rear rook on that destination representation and leaves an explicit internal `Bxc1` prediction unverified. The program checks that the sacrifice may be accepted and that every legal reply still allows mate. [Result and patch data](results/suite/rook_sacrifice/)

## The extended score-free program

`reasoning.explain_move(board)` returns a move, a rule name, the supporting facts, and legal witness or refutation lines. `choose_move(board)` keeps the original interface and returns just the move or `None`. Rules share a legality oracle from python-chess. They apply in order of what they prove.

1. Immediate mate, including back-rank mate.
2. Forced mate next turn via a queen-supported rook double check, a checking sacrifice, or a quiet rook or queen threat.
3. The sole check evasion that avoids immediate mate.
4. A knight fork that wins a queen without an immediate recapture of the knight.
5. A capture whose apparent defenders are pinned and have no legal recapture.

Any tier that proves two distinct moves abstains without an arbitrary tiebreaker. The fork, defense, and pin rules establish specific tactical facts. Their scope ends at the stated tactical fact. The original Morphy output is preserved. The tests cover the causal chess conditions in each rule, color and rank reflection, legal movement along a pin ray, and cases where the motif must stop firing after a small edit. Each test includes a short comment explaining the mechanic it protects. [Program](reasoning.py) · [Regression tests](test_reasoning.py)

## Reproduce

Use the [original setup commands](README.md#reproduce) to install the dependencies and generate the protobuf binding. From `lc0-interpretability/` run:

```sh
.venv/bin/python -m unittest -v
OPENBLAS_NUM_THREADS=1 .venv/bin/python suite_experiment.py
OPENBLAS_NUM_THREADS=1 .venv/bin/python suite_experiment.py --case quiet_threat
.venv/bin/python reasoning.py --fen '7k/q2r1p2/5P1p/2pN4/2P1Q3/1p5P/P5P1/7K w - - 1 43'
```

The full suite writes one JSON file and two CSVs per case under [results/suite](results/suite/). JSON records the checkpoint hash, PGN prefix, all legal priors, all child values, independent follow-up passes, edits, proofs, and native comparisons. The two CSVs contain the exhaustive square sweep and scoped message sweep. Use `--skip-native` if the workspace binary is unavailable. The symbolic program and tests need only python-chess and the checked-in dataset.
