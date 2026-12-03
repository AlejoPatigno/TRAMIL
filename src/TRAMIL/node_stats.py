"""Node-level statistics of r27 (Ec. 126-129): permutation p, pooled within-group correlation with its Fisher lower
bound and Holm level, the node criterion with the label-stratified subject bootstrap (Ec. 85), and the within-group
skill score. Arrays are subject-major: S_hat and S have shape (M, K), y has shape (M,) in {0, 1}.

Readings: the Holm level of a node is alpha / (m - rank) with rank 0-based in the order of the one-sided Fisher p for
rho_jj <= 0.3 (levels only, no early stop of the step-down); the bootstrap recomputes the group means on every
resample, resampling subjects within each label (Ec. 85); the quantile of Ec. 128 is the alpha-quantile of
r_jj - r_jk for every other node k of `compare`, and the criterion needs the smallest of them above zero.
"""
import numpy as np
from scipy.stats import norm

__provenance__ = {
    "revision": "research-concept-residual-semantic-prior-bipartite-mil-r27.md",
    "sections": ["1.2"],
    "equations": [126, 127, 128, 129],
    "invariants": [
        "permutation_p_counts_ties_and_adds_one",
        "pooled_within_group_corr_known_answer",
        "stated_m52_thresholds_bring_the_bound_to_0_3",
        "one_sided_p_is_half_at_the_null_and_agrees_with_the_bound",
        "holm_levels_follow_the_order_of_the_one_sided_p_values",
        "within_group_skill_score_known_answers",
    ],
}

RHO0, R_MIN, LOWER_MIN = 0.3, 0.5, 0.3
_EPS = 1e-12


def permutation_p(observed, null):
    """Ec. 126: (1 + #{null >= observed}) / (1 + R_pi)."""
    null = np.asarray(null, float)
    return float((1 + np.sum(null >= observed)) / (1 + len(null)))


def _center(a, y):
    """Subtract the group means (groups given by y) over the subject axis; a (..., M, K), y (..., M)."""
    out = np.array(a, float)
    for g in np.unique(y):
        m = (y == g)[..., None]
        out = out - m * ((out * m).sum(-2, keepdims=True) / m.sum(-2, keepdims=True))
    return out


def _corr(hat_c, s_c):
    num = np.einsum("...mj,...mk->...jk", hat_c, s_c)
    den = np.sqrt(np.einsum("...mj,...mj->...j", hat_c, hat_c)[..., :, None]
                  * np.einsum("...mk,...mk->...k", s_c, s_c)[..., None, :])
    return num / den


def within_group_corr(S_hat, S, y):
    """Ec. 127: r^w_jk, predicted node j (rows) against true instrument k (columns), pooled within groups."""
    y = np.asarray(y)
    return _corr(_center(S_hat, y), _center(S, y))


def fisher_lower(r, M, alpha):
    """Ec. 127: tanh(artanh r - z_{1-alpha} / sqrt(M - 4))."""
    r = np.clip(r, -1 + _EPS, 1 - _EPS)
    return np.tanh(np.arctanh(r) - norm.isf(alpha) / np.sqrt(M - 4))


def fisher_p_greater(r, M, rho0=RHO0):
    """One-sided p-value for rho <= rho0 from the Fisher z with sqrt(M - 4)."""
    r = np.clip(r, -1 + _EPS, 1 - _EPS)
    return norm.sf((np.arctanh(r) - np.arctanh(rho0)) * np.sqrt(M - 4))


def holm_levels(p, alpha=0.05):
    """Holm level alpha / (m - rank) of each p, ranks by increasing p, returned in the input order."""
    p = np.asarray(p, float)
    lv = np.empty(len(p))
    for rank, i in enumerate(np.argsort(p, kind="stable")):
        lv[i] = alpha / (len(p) - rank)
    return lv


def stratified_bootstrap_indices(y, B, rng):
    """Ec. 85: B resamples of the subject indices, drawn with replacement within each label. Shape (B, M)."""
    y = np.asarray(y)
    cols = []
    for g in np.unique(y):
        pool = np.flatnonzero(y == g)
        cols.append(rng.choice(pool, size=(B, len(pool)), replace=True))
    return np.concatenate(cols, axis=1)


def node_criterion(S_hat, S, y, nodes, compare=None, alpha=0.05, B=9999, rng=None, idx=None):
    """Ec. 127-128 for each node in `nodes` (Holm among them); `compare` (default nodes) is the set of instruments k
    the diagonal must beat. Pass `idx` (from stratified_bootstrap_indices) to share the resamples across models.
    Returns one dict per node: node, r, lower, level, p, gap_q, meets, descriptive."""
    S_hat, S, y = np.asarray(S_hat, float), np.asarray(S, float), np.asarray(y)
    nodes = list(nodes)
    compare = nodes if compare is None else list(compare)
    M = len(y)
    r = within_group_corr(S_hat, S, y)
    if idx is None:
        idx = stratified_bootstrap_indices(y, B, rng or np.random.default_rng(0))
    rb = _corr(_center(S_hat[idx], y[idx]), _center(S[idx], y[idx]))  # (B, K, K)
    rjj = np.array([r[j, j] for j in nodes])
    p = fisher_p_greater(rjj, M)
    levels = holm_levels(p, alpha)
    out = []
    for n, j in enumerate(nodes):
        gaps = [np.quantile(rb[:, j, j] - rb[:, j, k], alpha) for k in compare if k != j]
        gap_q = float(min(gaps)) if gaps else float("inf")
        lower = float(fisher_lower(rjj[n], M, levels[n]))
        meets = bool(rjj[n] >= R_MIN and lower >= LOWER_MIN and gap_q > 0)
        out.append(dict(node=j, r=float(rjj[n]), lower=lower, level=float(levels[n]), p=float(p[n]), gap_q=gap_q,
                        meets=meets, descriptive=bool(lower > 0 and not meets)))
    return out


def group_reference(S_tr, y_tr, y_te):
    """Per test subject, the mean of each instrument over the TRAINING subjects of the subject's own group."""
    S_tr, y_tr = np.asarray(S_tr, float), np.asarray(y_tr)
    means = {g: S_tr[y_tr == g].mean(0) for g in np.unique(y_tr)}
    return np.stack([means[g] for g in np.asarray(y_te)])


def skill_score_within_group(S_hat, S, ref, omega=None):
    """Ec. 129: 1 - sum_b w_b sum_j (s_hat - s)^2 / sum_b w_b sum_j (ref - s)^2 over the columns given (target nodes);
    ref comes from group_reference, built per outer fold and stacked over folds."""
    S_hat, S, ref = (np.asarray(a, float) for a in (S_hat, S, ref))
    w = np.ones(len(S)) if omega is None else np.asarray(omega, float)
    sse = lambda a: float((w[:, None] * (a - S) ** 2).sum())  # noqa: E731
    return 1.0 - sse(S_hat) / sse(ref)
