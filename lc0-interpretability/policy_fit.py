"""Offline fitting of one scalar per named chess feature.

Rows of the sparse table are legal moves. No network internals, board
identifiers or move identifiers become columns of the fitted readout.
"""

from collections import Counter

import numpy as np
from scipy import sparse
from scipy.optimize import linprog, minimize


def feature_table(rows, names):
    columns = {name: index for index, name in enumerate(names)}
    starts, indices, values = [0], [], []
    for row in rows:
        for name, value in row.items():
            if value:
                indices.append(columns[name])
                values.append(value)
        starts.append(len(values))
    return sparse.csr_matrix((values, indices, starts), shape=(len(starts) - 1, len(names)), dtype=float)


def fit_queue_policy(model, examples, epochs, *, rank_locations=None, exact_locations=()):
    """Fit the entire legal policy before asking for particular first choices."""
    moves, priors, starts = [], [], []
    for target, features, *_ in examples:
        starts.append(len(moves))
        for move, prior in target.policy.items():
            moves.append(features.moves.get(move, {}))
            priors.append(prior)
    names = sorted({name for row in moves for name in row})
    if not names:
        return
    table = feature_table(moves, names)
    target = np.asarray(priors)
    board = np.repeat(np.arange(len(starts)), np.diff([*starts, len(moves)]))

    def loss(weights):
        # Cross entropy against T1, with unit L2 regularization. Subtract
        # a separate maximum per board for numerical stability.
        logits = table @ weights
        logits -= np.maximum.reduceat(logits, starts)[board]
        exp = np.exp(logits)
        sums = np.add.reduceat(exp, starts)
        error = exp / sums[board] - target
        value = np.log(sums).sum() - logits @ target + .5 * (weights @ weights)
        return value, table.T @ error + weights

    result = minimize(loss, np.zeros(len(names)), jac=True, method="L-BFGS-B",
                      options={"maxiter": 2 * epochs, "ftol": 1e-10})
    model.policy = dict(zip(names, result.x.tolist(), strict=True))
    # With many common activity terms, allow a smaller logit lead and
    # charge more for changes that would affect many unrelated positions.
    prioritize_moves(model, examples, margin=.015, reuse_power=1.5, rank_locations=rank_locations,
                     exact_locations=exact_locations, policy_rows=(table, board, target))


def prioritize_moves(model, training_examples, *, margin=.15, reuse_power=1., rank_locations=None,
                     exact_locations=(), policy_rows=None):
    """Keep the teacher choice on reviewed strategies and allow close alternatives elsewhere."""
    counts = Counter()
    comparisons = []
    needs_fit = False
    for target, features, _, _, location in training_examples:
        # Count reuse across the entire training set. Limiting the ranking
        # constraints should not make a widely shared rule cheap to change.
        for move in target.policy:
            counts.update(features.moves.get(move, {}).keys())
        if rank_locations is not None and location not in rank_locations:
            continue
        peak = max(target.policy.values())
        # Reviewed strategy tests depend on the specific move. Keep the
        # tolerance for ordinary examples, including the rest of the game.
        tolerance = 0. if location in exact_locations else .03
        good, others = [], []
        for move in sorted(target.policy, key=target.policy.get, reverse=True):
            terms = features.moves.get(move, {})
            group = good if peak - target.policy[move] <= tolerance else others
            group.append(terms)
        scores = sorted(map(model.policy_score, good + others), reverse=True)
        if len(scores) < 2:
            continue
        if scores[0] - scores[1] < margin or max(map(model.policy_score, good)) < scores[0]:
            needs_fit = True
        comparisons.append((good, others, good[0], True))
    if needs_fit:
        costs = {name: count ** reuse_power for name, count in counts.items()}
        refine_policy(model, model.policy, costs, comparisons, margin, policy_rows=policy_rows)


def choose_winners(table, starts, board, accepted, weights, costs, margin):
    """Find a feasible ordering and resolve conflicts between near ties.

    For fixed winners the constraints are linear. Minimize weighted absolute
    changes with a slack variable per position. A near tie is cheaper to
    relax than a clear preference. If another acceptable move wins there,
    compare that move to its rivals on the next pass. Add only the strongest
    challenger per position at a time.
    """
    winner = starts.copy()
    tried = np.zeros(len(board), bool)
    tried[winner] = True
    active = np.zeros(len(board), bool)
    flexible = np.add.reduceat(accepted, starts) > 1
    penalties = np.where(flexible, 1e4, 1e8)
    current = weights
    diff = table[winner[board]] - table
    for _ in range(40):
        gaps = diff @ current
        gaps[np.diff(diff.indptr) == 0] = np.inf
        worst = np.minimum.reduceat(gaps, starts)
        if worst.min() > 1e-6:
            break
        new = (gaps == worst[board]) & (gaps <= 1e-6)
        if not np.any(new & ~active):
            if not np.any(flexible):
                break
            # The remaining cheap slack has not found another winner.
            penalties.fill(1e8)
            flexible.fill(False)
        active |= new
        rows = diff[active]
        size = len(costs)
        count = rows.shape[0]
        slack = sparse.csr_matrix((np.ones(count), (np.arange(count), board[active])),
                                  shape=(count, len(starts)))
        # Signed displacement is represented by two nonnegative variables.
        lp = linprog(np.r_[costs, costs, penalties], A_ub=sparse.hstack([-rows, rows, -slack]),
                     b_ub=rows @ weights - margin, method="highs-ds")
        if not lp.success:
            break
        current = weights + lp.x[:size] - lp.x[size:2*size]
        scores = table @ current
        changed = False
        for index in np.flatnonzero(lp.x[2*size:] >= margin * .99):
            end = starts[index+1] if index+1 < len(starts) else len(board)
            candidates = np.arange(starts[index], end)
            choices = candidates[accepted[candidates]]
            best = choices[np.argmax(scores[choices])]
            if tried[best]:
                continue
            active[winner[index]] = True
            active[best] = False
            winner[index] = best
            tried[best] = True
            changed = True
        if changed:
            diff = table[winner[board]] - table
    return current, diff


def policy_metric(table, board, target):
    """Cost of changing relative scores of moves that T1 considers plausible.

    A step d costs ||d||² plus the sum of within-board variances of the
    logit changes Xd under T1's policies. A change common to all candidates
    cancels. Build the covariance from sparse first and second moments.
    """
    weighted = table.multiply(target[:, None]).tocsr()
    group = sparse.csr_matrix((np.ones(len(board)), (board, np.arange(len(board)))))
    means = group @ weighted
    covariance = (table.T @ weighted - means.T @ means).toarray()
    return covariance + np.eye(table.shape[1])


def project(weights, costs, diff, starts, board, margin, policy_rows=None):
    """Minimize squared displacement for the chosen ordering.

    Only columns that distinguish candidates need to participate. Whiten
    these columns by the cost metric, then normalize each comparison.
    The dual lets later constraints retract unnecessary corrections.
    """
    columns = np.unique(diff.indices)
    if policy_rows is not None:
        table, groups, target = policy_rows
        metric = policy_metric(table[:, columns], groups, target)
        transform = np.linalg.inv(np.linalg.cholesky(metric)).T
    else:
        transform = sparse.diags(1. / np.sqrt(costs[columns]))
    active = np.zeros(len(board), bool)
    multipliers = np.zeros(len(board))
    current = weights
    valid = np.diff(diff.indptr) > 0
    for _ in range(32):
        gaps = diff @ current
        gaps[~valid] = np.inf
        worst = np.minimum.reduceat(gaps, starts)
        if worst.min() > 1e-6:
            return current
        new = (gaps == worst[board]) & (gaps <= 1e-6)
        if not np.any(new & ~active):
            break
        active |= new
        rows = diff[active]
        scaled = rows[:, columns] @ transform
        if sparse.issparse(scaled):
            norms = np.sqrt(np.asarray(scaled.power(2).sum(axis=1)).ravel())
            matrix = scaled.multiply((1 / norms)[:, None]).tocsr()
        else:
            norms = np.linalg.norm(scaled, axis=1)
            matrix = scaled / norms[:, None]
        rhs = (margin - rows @ weights) / norms

        def dual(x):
            step = matrix.T @ x
            return .5 * (step @ step) - rhs @ x, matrix @ step - rhs

        result = minimize(dual, multipliers[active], jac=True, method="L-BFGS-B",
                          bounds=[(0., None)] * len(rhs),
                          options={"maxiter": 600, "ftol": 1e-12, "gtol": 1e-9})
        multipliers[active] = result.x
        current = weights.copy()
        current[columns] += transform @ (matrix.T @ result.x)
    return None


def refine_policy(model, fitted, counts, comparisons, margin, *, policy_rows=None):
    """Rank distinct candidates, retaining a feasible fit if refinement stalls."""
    moves, starts, acceptable = [], [], []
    for good, others, preferred, _ in comparisons:
        # A duplicated row can never be the unique best move. Prefer a
        # distinguishable alternative in the teacher's acceptable group.
        choices = [row for row in good if row not in others and good.count(row) == 1]
        if not choices:
            continue
        if preferred in choices:
            choices.insert(0, choices.pop(choices.index(preferred)))
        starts.append(len(moves))
        moves.extend(choices)
        acceptable.extend([True] * len(choices))
        rivals = others + [row for row in good if row not in choices]
        moves.extend(rivals)
        acceptable.extend([False] * len(rivals))
    if not starts or not counts:
        return False

    names = sorted(counts)
    weights = np.array([fitted.get(k, 0.) for k in names], float)
    costs = np.array([counts[k] for k in names], float)
    starts = np.asarray(starts)
    board = np.repeat(np.arange(len(starts)), np.diff(np.r_[starts, len(moves)]))
    table = feature_table(moves, names)
    feasible, diff = choose_winners(table, starts, board, np.array(acceptable), weights, costs, margin)
    projected = project(weights, costs, diff, starts, board, margin, policy_rows)
    result = feasible if projected is None else projected
    model.policy = {**fitted, **dict(zip(names, result.tolist(), strict=True))}
    return bool(np.all((diff @ result)[np.diff(diff.indptr) > 0] > 1e-6))
