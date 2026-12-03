"""PoC E0d: favorable-scenario kill test of the r27 claims on synthetic MODMA-shaped bags (experiments v12, exp:E0 part
E0d; proposal r27, Ec. 91, 117, 120, 123-129). Synthetic bags only; nothing here reads a MODMA or E-DAIC statistic.

One unit = one (level, data set). The observed label set and the R_pi = 99 label permutations are trained together as
ONE batched model per arm and per fold (marker_residual.fit, leading dimension P = 100): the members share bags, folds,
initialisation and shuffling; only targets and class weights differ. Units are independent, one JSON each, so the run
resumes and splits across processes or sessions (python -m TRAMIL.poc_e0d --levels generous --seeds 9201,9202).
"""
import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy.stats import rankdata
from sklearn.model_selection import StratifiedKFold

from TRAMIL import marker_residual as mr
from TRAMIL import node_stats as ns
from TRAMIL.poc_e0 import OUT, _clean, _fmt
from TRAMIL.poc_e0c import _plain

__provenance__ = {
    "revision": "research-concept-residual-semantic-prior-bipartite-mil-r27.md",
    "sections": ["1.2"],
    "equations": [91, 117, 120, 123, 124, 125, 126, 127, 128, 129],
    "invariants": [
        "generator_matches_its_stated_correlations",
        "the_label_permutation_unit_moves_y_and_the_totals_together",
        "batched_null_member_zero_equals_the_unbatched_observed_run",
        "oracle_beats_chance_on_a_strong_signal_fixture",
        "ec91_rule_uses_the_95th_smallest_null_and_the_bootstrap_lower_bound",
        "decision_rule_on_hand_built_counts",
        "unit_and_run_resume_skip_finished_units_and_the_report_has_both_tables",
    ],
}

K, K_T, D_M, D_X, N_INST = 6, 3, 3, 32, 18
D_J, C_CORR, CTRL_SHIFT, XI_SD = 2.0, 0.6, 0.5, 0.5
LEVELS = {"literature": dict(rho=0.45, kappa=0.5), "generous": dict(rho=0.75, kappa=1.2)}
PERM_PRIOR_SEED, INNER_SEED0, INNER_FOLDS, OUTER_FOLDS = 2026, 7301, 3, 5

FULL_CFG = dict(smoke=False, seeds=list(range(9201, 9211)), levels=["generous", "literature"], n_subj=52, n_pos=23,
                R_pi=99, B_boot=2000, epochs=400, patience=40, lr=3e-3, wd=1e-4, batch=8, mu_a=0.0, zeta=1.0)
SMOKE_CFG = dict(smoke=True, seeds=[9201, 9202], levels=["generous", "literature"], n_subj=16, n_pos=7, R_pi=4,
                 B_boot=60, epochs=3, patience=2, lr=3e-3, wd=1e-4, batch=8, mu_a=0.0, zeta=1.0)

READINGS = """Readings of the pre-registered E0d spec (v12), fixed before any E0d run:
- Generator (per seed and level, paired across levels: the same seed draws the same normals and only rho, kappa change):
  52 subjects (23 with y = 1, order shuffled), 18 questions, K = 6 (nodes 0-2 target, 3-5 negative control). Target totals
  s_bj = 2.0 y + w_bj with w equicorrelated normal (c = 0.6); control totals s_bj = 0.5 y + e_bj, e independent. Speech
  latent h_bj = rho w_bj + kappa y_b + sqrt(1 - rho^2) eps_bj. Question q probes target node q // 6; markers
  m_bq = gamma h_{b, q // 6} + eps (gamma one fixed unit 3-vector, unit noise). Acoustic x_bq = G m_bq + v u^a_b + nu
  with G (32x3, unit columns), v (unit, orthogonal to col(G)), nu ~ N(0, 0.5^2 I) as in E0c and u^a_b ~ N(0, 1) a
  per-subject acoustic signal independent of every node. Seeds 9201-9210; levels: literature (rho 0.45, kappa 0.5),
  generous (rho 0.75, kappa 1.2).
- Prior R of the model: routed target column value 1 else 0 (question q to node q // 6); the three control columns are
  constant 0.5 (operator-approved reading: no routing for the controls).
- Outer split: one 5-fold stratified split on the observed y, seeded by the data-set seed. Inside each outer training
  set, 3 stratified inner folds (seed 7301 + outer fold) serve (i) the per-member epoch selection with the first term of
  Ec. 121 on the inner held-out fold and (ii) the inner out-of-fold totals of the Ec. 124 head (zeta = 1, target nodes
  only, L2 on theta only). The outer model trains on the whole outer training set.
- CHOSEN epoch rule: the outer model of member p trains for the median of that member's 3 inner best epochs (per-member
  stop, marker_residual.fit stop_at). The inner fits stop early with patience 40 (max 400) and restore the best epoch;
  a batched member may keep training past its own patience while another member has not stalled, and its best epoch is
  still restored, which can only find a slightly better epoch than the unbatched run (identical when no early stop).
- Standardization (Ec. 119): targets on the OUTER training subjects (per member, so a permuted member standardizes its
  permuted targets); markers and acoustic inputs on the OUTER training instances. The inner folds reuse these outer-train
  statistics (nothing from the outer test fold enters). Predicted totals are mapped back to original units for H5 and
  the skill score. Class weights omega: balanced from the outer training labels of each member (n / (2 n_class)), 1 for
  every subject when a training set holds one class.
- Optimizer: AdamW lr 3e-3, weight decay 1e-4, batch 8, max 400 epochs, patience 40 (the E0c settings); mu_a = 0 (E0c
  selected mu_a = 0, frozen). Hidden width 32, k_pool is not used (the prior is the fixed routing).
- DECLARED favorable deviation: the E1 inner hyperparameter search is replaced by fixed values. The E1 knobs that do not
  exist in this synthetic model: the PCA dimension k and the marker dropout p_m (there is no PCA stage and no dropout);
  lr, weight decay and mu_a are fixed.
- Permutation null (Ec. 126, R_pi = 99): each permutation reassigns the (y_b, s_b) pair of a donor subject as one unit
  (member 0 is the observed label set). The folds are stratified on the OBSERVED y and are the same for every member;
  member r trains on the donor labels and totals of its training subjects and its pooled out-of-fold AUROC is computed
  against its own permuted labels of the held-out subjects (experiments v13; Ojala & Garriga 2010). A permuted member
  whose outer training set holds a single class cannot fit the head: constant score 0.5, counted in guard_single_class
  (it cannot occur at M = 52 because the training set holds 41 of 52 subjects with 23 / 29 per class).
- Ec. 91 per arm: pass iff the one-sided 5% quantile of the pooled out-of-fold AUROC over B = 2000 label-stratified
  subject-bootstrap resamples (the same resamples for every arm and for H5, Ec. 85) exceeds the 95th smallest of the
  99 null AUROCs. p = (1 + #{null >= observed}) / 100 (Ec. 126). H-A and H-B: Holm over {p_full, p_mk} at 0.05 (the
  smaller p against 0.025, the larger against 0.05 only if the smaller passes), each arm also passing Ec. 91.
- Arms: (a) full model, (b) markers-only (Ec. 123), (c) oracle: per target node a closed-form simple linear regression
  of the standardized true total on the planted latent h_bj, fitted on the training subjects, then the Ec. 124 head with
  the same inner / outer construction and its own 99-member null, (d) permuted target (Ec. 125): the full model with the
  rows of R permuted by one fixed-seed pi (seed 2026), observed labels only, descriptive, no null.
- H5 per arm on the out-of-fold predicted totals (M = 52): node_criterion over the 3 target nodes (Ec. 127-128, Holm
  over the 3 nodes, B = 2000 shared resamples); the arm meets H5 when at least 2 of 3 target nodes meet Ec. 128.
  Also reported: the same quantities for the control nodes (model arms), eta^m of Ec. 122 on the pooled out-of-fold
  subjects, the Ec. 129 skill score (balanced class weights of the observed labels), the median within-group r and the
  median Fisher lower bound over the target nodes.
- Decision rule, read once per level after all data sets: validity at the generous level (oracle meets Ec. 91 and H5 in
  at least 8 of 10 data sets, else INVALID); kill rule (full model H-A and H5 in at least 8 of 10, else the r27 idea is
  discarded); literature level: power only, and H5 is flagged unattainable at published effect sizes when the oracle
  meets H5 in fewer than 8 of 10. A data set that does not finish counts as a failure."""


# ---------------------------------------------------------------- generator, prior, permutations, folds
def make_data(seed, level, n_subj=52, n_pos=23, lam=0.0):
    """One data set. Arrays: y (B,), S (B,6), h (B,3), M (B,18,3), X (B,18,32), ua (B,) plus G, v, gamma.
    lam > 0 (E0e) makes the acoustic signal label-informative: ua = lam * y + N(0, 1); lam = 0 is E0d exactly."""
    lv, rng, B = LEVELS[level], np.random.default_rng(seed), n_subj
    G = rng.standard_normal((D_X, D_M))
    G /= np.linalg.norm(G, axis=0)
    v = rng.standard_normal(D_X)
    v -= G @ np.linalg.lstsq(G, v, rcond=None)[0]
    v /= np.linalg.norm(v)
    gamma = rng.standard_normal(D_M)
    gamma /= np.linalg.norm(gamma)
    y = rng.permutation(np.r_[np.ones(n_pos, int), np.zeros(B - n_pos, int)])
    w = math.sqrt(C_CORR) * rng.standard_normal(B)[:, None] + math.sqrt(1 - C_CORR) * rng.standard_normal((B, K_T))
    e, eps = rng.standard_normal((B, K - K_T)), rng.standard_normal((B, K_T))
    me, ua, nu = rng.standard_normal((B, N_INST, D_M)), lam * y + rng.standard_normal(B), rng.standard_normal((B, N_INST, D_X))
    S = np.concatenate([D_J * y[:, None] + w, CTRL_SHIFT * y[:, None] + e], axis=1)
    h = lv["rho"] * w + lv["kappa"] * y[:, None] + math.sqrt(1 - lv["rho"] ** 2) * eps
    M = h[:, np.arange(N_INST) // (N_INST // K_T)][..., None] * gamma + me
    X = M @ G.T + ua[:, None, None] * v + XI_SD * nu
    return dict(seed=seed, level=level, y=y, S=S, h=h, M=M, X=X, ua=ua, G=G, v=v, gamma=gamma)


def routing_prior():
    """(18, 6): question q routes to target node q // 6 with value 1, else 0; the 3 control columns are 0.5."""
    R = np.zeros((N_INST, K))
    R[np.arange(N_INST), np.arange(N_INST) // (N_INST // K_T)] = 1.0
    R[:, K_T:] = 0.5
    return R


def permuted_prior(R, seed=PERM_PRIOR_SEED):
    """Ec. 125: the rows (question positions) of R reassigned by one fixed-seed permutation pi."""
    pi = np.random.default_rng(seed).permutation(len(R))
    return R[pi], pi


def make_perms(B, R_pi, seed):
    """(R_pi + 1, B) donor indices; row 0 is the identity (the observed label set)."""
    rng = np.random.default_rng(seed + 1000003)
    return np.vstack([np.arange(B)] + [rng.permutation(B) for _ in range(R_pi)])


def permute_units(y, S, perms):
    """Label-permutation unit of Ec. 126: member r takes the (y, s) pair of donor perms[r, b] for subject b."""
    return np.asarray(y)[perms], np.asarray(S)[perms]


def outer_folds(y, seed):
    return [(tr, te) for tr, te in StratifiedKFold(OUTER_FOLDS, shuffle=True, random_state=seed)
            .split(np.zeros(len(y)), y)]


def _inner_splits(tr, y_obs, f):
    skf = StratifiedKFold(INNER_FOLDS, shuffle=True, random_state=INNER_SEED0 + f)
    return [(tr[a], tr[b]) for a, b in skf.split(np.zeros(len(tr)), y_obs[tr])]


def class_weights(Y, tr):
    """(P, B) balanced weights from each member's outer training labels; 1 when a training set holds one class."""
    n = len(tr)
    n1 = Y[:, tr].sum(1).astype(float)
    n0 = n - n1
    ok = ((n1 > 0) & (n0 > 0))[:, None]
    w1, w0 = n / (2 * np.maximum(n1, 1))[:, None], n / (2 * np.maximum(n0, 1))[:, None]
    return np.where(ok, np.where(Y == 1, w1, w0), 1.0)


# ---------------------------------------------------------------- Ec. 124 head, AUROC, Ec. 91
def head_scores(P_in, Y_tr, P_te, zeta=1.0):
    """Ec. 124 per member: P_in (P, B_tr, Kt) inner out-of-fold totals, Y_tr (P, B_tr), P_te (P, B_te, Kt).
    Returns (scores (P, B_te), number of members whose training set holds one class: constant score 0.5)."""
    score, bad = np.full(P_te.shape[:2], 0.5), 0
    for p in range(len(P_in)):
        if len(np.unique(Y_tr[p])) < 2:
            bad += 1
            continue
        t0, t = mr.fit_logistic_head(P_in[p], Y_tr[p], zeta)
        score[p] = mr.head_proba(P_te[p], t0, t)
    return score, bad


def auroc(scores, y):
    """Rank AUROC along the last axis; scores (..., M), y (M,) or (..., M) in {0, 1}."""
    scores, y = np.asarray(scores, float), np.asarray(y)
    n1 = y.sum(-1)
    return (np.where(y == 1, rankdata(scores, axis=-1), 0).sum(-1) - n1 * (n1 + 1) / 2) / (n1 * (y.shape[-1] - n1))


def q95_of(null):
    """The 95th smallest of the null AUROCs (R_pi = 99): index ceil(0.95 R) - 1 of the sorted nulls."""
    null = np.sort(np.asarray(null, float))
    return float(null[math.ceil(0.95 * len(null) - 1e-9) - 1])


def summarize_scores(scores, Y, idx, R_pi=None):
    """Ec. 91 and Ec. 126 for one arm: scores (P, M), member 0 observed, members 1.. the null.
    Y (P, M) holds each member's own label set (experiments v13): member r is scored against Y[r]. A single (M,)
    label vector scores every member against it."""
    Y = np.asarray(Y)
    a = auroc(scores, Y)
    obs, null = float(a[0]), a[1:]
    assert R_pi is None or len(null) == R_pi
    y_obs = Y[0] if Y.ndim == 2 else Y
    lower = float(np.quantile(auroc(np.asarray(scores)[0][idx], y_obs[idx]), 0.05))
    q95 = q95_of(null)
    return dict(auroc=obs, null=null.tolist(), lower=lower, q95=q95, ec91=bool(lower > q95),
                p=ns.permutation_p(obs, null))


def holm_pair(p_a, p_b, alpha=0.05):
    """Holm over two p-values: the smaller against alpha / 2, the larger against alpha only if the smaller passed."""
    lo_is_a = p_a <= p_b
    lo, hi = (p_a, p_b) if lo_is_a else (p_b, p_a)
    pass_lo = lo <= alpha / 2
    pass_hi = pass_lo and hi <= alpha
    return (pass_lo, pass_hi) if lo_is_a else (pass_hi, pass_lo)


def decide(counts, n=10, thr=None, finished=None):
    """The decision rule from counts of data sets. keys: oracle_gen (oracle meets Ec. 91 and H5 at the generous level),
    full_ha_gen, full_h5_gen, oracle_lit_h5. thr defaults to ceil(0.8 n) (8 of 10)."""
    thr = math.ceil(0.8 * n - 1e-9) if thr is None else thr
    valid = counts["oracle_gen"] >= thr
    if not valid:
        kill = "not evaluated (INVALID)"
    else:
        kill = "supported" if counts["full_ha_gen"] >= thr and counts["full_h5_gen"] >= thr else "discard"
    return dict(valid=bool(valid), kill=kill, h5_unattainable=bool(counts["oracle_lit_h5"] < thr),
                complete=finished is None or finished >= n)


# ---------------------------------------------------------------- arms
def _tt(a):
    return torch.as_tensor(a, dtype=mr.DTYPE)


def _train_stats(S, tr):
    mu, sd = S[:, tr].mean(1, keepdims=True), S[:, tr].std(1, keepdims=True)
    return mu, np.where(sd > 0, sd, 1.0)


def neural_oof(arm, D, Y, S, folds, cfg, R=None):
    """Full model (arm 'full', prior R) or markers-only ('mk') over members Y (P, B), S (P, B, K); member 0 is the
    observed label set. Returns score (P, B) pooled out-of-fold, and for member 0 the out-of-fold totals pred (B, K) in
    original units with their marker / acoustic parts Sm, Sa, the guard count and the epochs of the outer models."""
    P, B, _ = S.shape
    score, pred = np.full((P, B), 0.5), np.zeros((B, K))
    Sm, Sa, bad, epochs = np.zeros((B, K)), np.zeros((B, K)), 0, []
    kw = dict(mu_a=cfg["mu_a"], lr=cfg["lr"], wd=cfg["wd"], batch=cfg["batch"], seed=D["seed"])
    sl = lambda a, i: None if a is None else a[i]  # noqa: E731
    for f, (tr, te) in enumerate(folds):
        mu, sd = _train_stats(S, tr)
        Sz, om = _tt((S - mu) / sd), _tt(class_weights(Y, tr))
        mx, sx = mr.fit_scaler(D["X"][tr])
        mm, sm = mr.fit_scaler(D["M"][tr])
        Xz = None if arm == "mk" else _tt(mr.apply_scaler(D["X"], mx, sx))
        Mz, Rt = _tt(mr.apply_scaler(D["M"], mm, sm)), (None if R is None else _tt(R))
        new = lambda: (mr.MarkerResidual(K, D_M, D_X, P=P, seed=D["seed"]) if arm == "full"  # noqa: E731
                       else mr.MarkersOnly(K, D_M, P=P, seed=D["seed"]))
        oof, best = np.zeros((P, B, K_T)), []
        for gtr, gva in _inner_splits(tr, D["y"], f):
            m = new()
            mr.fit(m, sl(Xz, gtr), Mz[gtr], Rt, Sz[:, gtr], omega=om[:, gtr], epochs=cfg["epochs"],
                   patience=cfg["patience"], val=dict(X=sl(Xz, gva), M=Mz[gva], S=Sz[:, gva], omega=om[:, gva]), **kw)
            best.append(m.history["best_epoch"])
            with torch.no_grad():
                oof[:, gva] = m.parts(sl(Xz, gva), Mz[gva], Rt)["s"][..., :K_T].numpy()
        stop = np.maximum(1, np.rint(np.median(best, axis=0)).astype(int))
        m = new()
        mr.fit(m, sl(Xz, tr), Mz[tr], Rt, Sz[:, tr], omega=om[:, tr], epochs=cfg["epochs"], stop_at=stop, **kw)
        with torch.no_grad():
            parts = m.parts(sl(Xz, te), Mz[te], Rt)
        sz = parts["s"].numpy()
        score[:, te], nb = head_scores(oof[:, tr], Y[:, tr], sz[..., :K_T], cfg["zeta"])
        bad += nb
        pred[te] = sz[0] * sd[0] + mu[0]
        Sm[te], Sa[te] = parts["Sm"][0].numpy() * sd[0], parts["Sa"][0].numpy() * sd[0]
        epochs.append(stop[0].item())
    return dict(score=score, pred=pred, Sm=Sm, Sa=Sa, guard=bad, epochs=epochs)


def _ols(h, Sz, itr, ite):
    """Per-node simple regression of Sz (P, B, 3) on h (B, 3), fitted on itr and evaluated on ite: (P, len(ite), 3)."""
    hm = h[itr].mean(0)
    hc = h[itr] - hm
    sm = Sz[:, itr].mean(1)
    slope = np.einsum("bj,pbj->pj", hc, Sz[:, itr] - sm[:, None]) / (hc ** 2).sum(0)
    return sm[:, None] + slope[:, None] * (h[ite] - hm)


def oracle_oof(D, Y, S, folds, cfg):
    """Arm (c): the planted latents h_bj through a closed-form linear fit per target node, then the Ec. 124 head."""
    P, B, _ = S.shape
    St, h = S[..., :K_T], D["h"]
    score, pred, bad = np.full((P, B), 0.5), np.zeros((B, K_T)), 0
    for f, (tr, te) in enumerate(folds):
        mu, sd = _train_stats(St, tr)
        Sz, oof = (St - mu) / sd, np.zeros((P, B, K_T))
        for gtr, gva in _inner_splits(tr, D["y"], f):
            oof[:, gva] = _ols(h, Sz, gtr, gva)
        pz = _ols(h, Sz, tr, te)
        score[:, te], nb = head_scores(oof[:, tr], Y[:, tr], pz, cfg["zeta"])
        bad += nb
        pred[te] = pz[0] * sd[0] + mu[0]
    return dict(score=score, pred=pred, guard=bad)


def _fit_arms(D, Y, S, folds, cfg):
    R, out, sec = routing_prior(), {}, {}
    Rp, _ = permuted_prior(R)
    for name, fn in (("full", lambda: neural_oof("full", D, Y, S, folds, cfg, R)),
                     ("mk", lambda: neural_oof("mk", D, Y, S, folds, cfg)),
                     ("oracle", lambda: oracle_oof(D, Y, S, folds, cfg)),
                     ("perm", lambda: neural_oof("full", D, Y[:1], S[:1], folds, cfg, Rp))):
        t0 = time.perf_counter()
        out[name] = fn()
        sec[name] = time.perf_counter() - t0
    return out, sec


# ---------------------------------------------------------------- per-unit summary
def _h5(pred, S, y, idx):
    """H5 on the out-of-fold totals: Ec. 127-128 over the target nodes (and the control nodes when predicted)."""
    t = ns.node_criterion(pred[:, :K_T], S[:, :K_T], y, nodes=range(K_T), idx=idx)
    out = dict(nodes=t, n_meet=int(sum(n["meets"] for n in t)), controls=None)
    out["meets"] = out["n_meet"] >= 2
    out["median_r"] = float(np.median([n["r"] for n in t]))
    out["median_lower"] = float(np.median([n["lower"] for n in t]))
    if pred.shape[1] == K:
        out["controls"] = ns.node_criterion(pred[:, K_T:], S[:, K_T:], y, nodes=range(K - K_T), idx=idx)
    return out


def _summary(D, folds, o, scores_summary, idx, with_shares):
    y, S = D["y"], D["S"]
    arm = dict(scores_summary, h5=_h5(o["pred"], S, y, idx), guard_single_class=int(o.get("guard", 0)),
               oof_pred=o["pred"][:, :K_T].tolist())
    ref = np.zeros((len(y), K_T))
    for tr, te in folds:
        ref[te] = ns.group_reference(S[tr, :K_T], y[tr], y[te])
    n1 = y.sum()
    omega = np.where(y == 1, len(y) / (2 * n1), len(y) / (2 * (len(y) - n1)))
    arm["skill_score"] = ns.skill_score_within_group(o["pred"][:, :K_T], S[:, :K_T], ref, omega)
    if with_shares:
        arm["eta_m"] = mr.explained_shares(o["Sm"], o["Sa"])[0][:K_T].tolist()
        arm["epochs"] = o["epochs"]
    return arm


def run_unit(level, seed, cfg, folds=None):
    """One (level, data set): all four arms, the three Ec. 91 nulls, H5 and the Holm decisions. Returns a dict."""
    t0 = time.perf_counter()
    D = make_data(seed, level, cfg["n_subj"], cfg["n_pos"])
    y = D["y"]
    Y, S = permute_units(y, D["S"], make_perms(len(y), cfg["R_pi"], seed))
    folds = outer_folds(y, seed) if folds is None else folds
    idx = ns.stratified_bootstrap_indices(y, cfg["B_boot"], np.random.default_rng(seed))
    o, sec = _fit_arms(D, Y, S, folds, cfg)
    arms = {}
    for name in ("full", "mk", "oracle"):
        arms[name] = _summary(D, folds, o[name], summarize_scores(o[name]["score"], Y, idx, cfg["R_pi"]), idx,
                              name != "oracle")
    pf = auroc(o["perm"]["score"][0], y)
    arms["perm"] = _summary(D, folds, o["perm"], dict(auroc=float(pf), p=None, ec91=None), idx, True)
    pa, pb = holm_pair(arms["full"]["p"], arms["mk"]["p"])
    arms["full"]["holm"], arms["mk"]["holm"] = bool(pa), bool(pb)
    arms["full"]["meets_H"], arms["mk"]["meets_H"] = bool(pa and arms["full"]["ec91"]), bool(pb and arms["mk"]["ec91"])
    arms["oracle"]["meets_valid"] = bool(arms["oracle"]["ec91"] and arms["oracle"]["h5"]["meets"])
    return dict(level=level, seed=seed, true_totals=D["S"][:, :K_T].tolist(), y=y.tolist(), arms=arms,
                seconds=dict(sec, total=time.perf_counter() - t0),
                settings={k: cfg[k] for k in ("n_subj", "n_pos", "R_pi", "B_boot", "epochs", "patience", "lr", "wd",
                                              "batch", "mu_a", "zeta", "smoke")})


# ---------------------------------------------------------------- resumable runner, aggregation, report
def _run_and_save(level, seed, cfg, runs_dir):
    path = Path(runs_dir) / f"{level}_{seed}.json"
    if path.exists():
        return str(path), False
    js = _clean(_plain(run_unit(level, seed, cfg)))
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(js), encoding="utf-8")
    os.replace(tmp, path)
    return str(path), True


def _init_worker():
    torch.set_num_threads(1)


def _med(xs):
    xs = [x for x in xs if x is not None]
    return float(np.median(xs)) if xs else None


def aggregate(runs_dir, cfg, seeds=None):
    """Counts and medians over every (level, seed) of the registered grid; a missing unit counts as a failure."""
    seeds, units = list(cfg["seeds"] if seeds is None else seeds), {}
    for lv in cfg["levels"]:
        for s in seeds:
            f = Path(runs_dir) / f"{lv}_{s}.json"
            if f.exists():
                units[(lv, s)] = json.loads(f.read_text(encoding="utf-8"))
    rows, n = {}, len(seeds)
    for lv in cfg["levels"]:
        us = [units[(lv, s)] for s in seeds if (lv, s) in units]
        for name in ("oracle", "full", "mk", "perm"):
            a = [u["arms"][name] for u in us]
            sh = [_med(x["eta_m"]) if x.get("eta_m") else None for x in a]
            rows[(name, lv)] = dict(
                finished=len(us), n_ec91=sum(bool(x["ec91"]) for x in a) if name != "perm" else None,
                n_H=sum(bool(x["meets_H"]) for x in a) if name in ("full", "mk") else None,
                n_h5=sum(bool(x["h5"]["meets"]) for x in a), p=_med([x["p"] for x in a]),
                r=_med([x["h5"]["median_r"] for x in a]), lower=_med([x["h5"]["median_lower"] for x in a]),
                share=_med(sh), n_valid=sum(bool(x.get("meets_valid")) for x in a))
    g, li = rows.get(("full", "generous")), rows.get(("full", "literature"))
    counts = dict(oracle_gen=rows[("oracle", "generous")]["n_valid"] if "generous" in cfg["levels"] else 0,
                  full_ha_gen=g["n_H"] if g else 0, full_h5_gen=g["n_h5"] if g else 0,
                  oracle_lit_h5=rows[("oracle", "literature")]["n_h5"] if li else 0)
    finished = min(rows[("full", lv)]["finished"] for lv in cfg["levels"])
    out = decide(counts, n=n, finished=finished)
    out.update(counts=counts, n=n, finished=finished, thr=math.ceil(0.8 * n - 1e-9),
               per_level={lv: dict(finished=rows[("full", lv)]["finished"], n=n,
                                   complete=rows[("full", lv)]["finished"] >= n) for lv in cfg["levels"]})
    out.update({lv: out["per_level"][lv] for lv in cfg["levels"]})
    return out, rows, units


_ARM_NAMES = {"oracle": "Oracle", "full": "Full model", "mk": "Markers-only", "perm": "Permuted target"}


def _markdown(js):
    d, rows, thr, n = js["decision"], js["rows"], js["decision"]["thr"], js["decision"]["n"]
    na = lambda v, f=lambda x: str(x): "n/a" if v is None else f(v)  # noqa: E731
    L = ["# PoC E0d: favorable-scenario kill test on synthetic MODMA-shaped bags", "",
         "**Pre-registered synthetic check; no MODMA or E-DAIC file is read. A decision is read only when every data "
         "set has finished.**" + (" **SMOKE rehearsal, not a result.**" if js["smoke"] else ""), "",
         f"Data sets finished: " + ", ".join(f"{lv} {d[lv]['finished']}/{n}" for lv in js["levels"]) + ".", "",
         READINGS, "", "## Arms by level", "",
         "| Arm and level (E0d) | Data sets meeting Ec. 91 | Data sets meeting H-A or H-B under Holm | "
         "Data sets meeting H5 on two or more target nodes | Median permutation p | "
         "Median within-group r, target nodes | Median lower bound, target nodes | Median marker share |",
         "|---|---|---|---|---|---|---|---|"]
    for lv in ("generous", "literature"):
        for name in ("oracle", "full", "mk", "perm"):
            r = rows.get((name, lv))
            if r is None:
                continue
            L.append(f"| {_ARM_NAMES[name]}, {lv} | {na(r['n_ec91'], lambda x: f'{x}/{n}')} | "
                     f"{na(r['n_H'], lambda x: f'{x}/{n}')} | {r['n_h5']}/{n} | {na(r['p'], lambda x: _fmt(x, 3))} | "
                     f"{na(r['r'], lambda x: _fmt(x, 3))} | {na(r['lower'], lambda x: _fmt(x, 3))} | "
                     f"{na(r['share'], lambda x: _fmt(x, 3))} |")
    c = d["counts"]
    outcome = lambda ok: "met" if ok else "not met"  # noqa: E731
    L += ["", "## Decision", "", "| Decision (E0d) | Count | Threshold | Outcome |", "|---|---|---|---|",
          f"| Validity: oracle at the generous level | {c['oracle_gen']}/{n} | {thr}/{n} | "
          f"{'valid' if d['valid'] else 'INVALID'} |",
          f"| Kill rule: full model H-A at the generous level | {c['full_ha_gen']}/{n} | {thr}/{n} | "
          f"{outcome(c['full_ha_gen'] >= thr) if d['valid'] else 'not evaluated (INVALID)'} |",
          f"| Kill rule: full model H5 at the generous level | {c['full_h5_gen']}/{n} | {thr}/{n} | "
          f"{outcome(c['full_h5_gen'] >= thr) if d['valid'] else 'not evaluated (INVALID)'} |",
          f"| Attainability of H5 at the literature level | {c['oracle_lit_h5']}/{n} | {thr}/{n} | "
          f"{'H5 unattainable at published effect sizes' if d['h5_unattainable'] else 'attainable'} |", "",
          f"**Verdict at the generous level: {'INVALID' if not d['valid'] else d['kill']}**"
          + ("" if d["complete"] else f" (INCOMPLETE: {d['finished']} of {n} data sets finished; missing ones count "
                                     "as failures)") + ".", "",
          "## Per data set", "", "| Level | Seed | Arm | AUROC | Lower bound | 95th smallest null | p | Ec. 91 | "
          "H5 nodes met | r (3 target nodes) | eta^m |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for (lv, s), u in sorted(js["units"].items()):
        for name in ("oracle", "full", "mk", "perm"):
            a = u["arms"][name]
            L.append(f"| {lv} | {s} | {_ARM_NAMES[name]} | {_fmt(a['auroc'], 3)} | {na(a.get('lower'), lambda x: _fmt(x, 3))} | "
                     f"{na(a.get('q95'), lambda x: _fmt(x, 3))} | {na(a['p'], lambda x: _fmt(x, 3))} | "
                     f"{na(a['ec91'])} | {a['h5']['n_meet']} | {', '.join(_fmt(x['r'], 2) for x in a['h5']['nodes'])} | "
                     f"{na(a.get('eta_m') and _med(a['eta_m']), lambda x: _fmt(x, 2))} |")
    return "\n".join(L + [""])


def run_e0d(out_dir=OUT, smoke=False, levels=None, seeds=None, workers=None, aggregate_seeds=None):
    """Run the missing (level, seed) units of the selection, then aggregate every unit on disk into poc_e0d.json/.md.
    levels / seeds select what THIS call runs (default: all); aggregate_seeds sets the registered grid read back."""
    cfg = SMOKE_CFG if smoke else FULL_CFG
    out_dir = Path(out_dir)
    tag = "_smoke" if smoke else ""
    runs = out_dir / f"e0d_runs{tag}"
    runs.mkdir(parents=True, exist_ok=True)
    todo = [(lv, s) for lv in (levels or cfg["levels"]) for s in (seeds or cfg["seeds"])
            if not (runs / f"{lv}_{s}.json").exists()]
    if workers and workers > 1 and len(todo) > 1:
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker) as ex:
            for fut in [ex.submit(_run_and_save, lv, s, cfg, runs) for lv, s in todo]:
                fut.result()
    else:
        for lv, s in todo:
            _run_and_save(lv, s, cfg, runs)
    decision, rows, units = aggregate(runs, cfg, aggregate_seeds)
    js = _clean(_plain(dict(smoke=smoke, levels=cfg["levels"], readings=READINGS, decision=decision,
                            rows={f"{a}|{lv}": v for (a, lv), v in rows.items()},
                            units={f"{lv}_{s}": u for (lv, s), u in units.items()})))
    md = _markdown(dict(smoke=smoke, levels=cfg["levels"], decision=decision, rows=rows, units=units))
    (out_dir / f"poc_e0d{tag}.json").write_text(json.dumps(js, indent=1), encoding="utf-8")
    (out_dir / f"poc_e0d{tag}.md").write_text(md, encoding="utf-8")
    from TRAMIL.e1_run import _stamp  # shard.json for the remote smoke verdict; no-op outside the runner
    _stamp(dict(smoke=smoke, decision=js["decision"]))
    return dict(js, decision=decision)


def time_one_unit(level="generous", seed=9201, cfg=None):
    """Times ONE outer fold (every arm, the 100-member nulls, 3 inner fits + 1 outer fit per batched arm) at the given
    config in this process with torch's current thread count, then scales: x5 folds = one unit, x20 units."""
    cfg = FULL_CFG if cfg is None else cfg
    D = make_data(seed, level, cfg["n_subj"], cfg["n_pos"])
    Y, S = permute_units(D["y"], D["S"], make_perms(len(D["y"]), cfg["R_pi"], seed))
    folds = outer_folds(D["y"], seed)
    t0 = time.perf_counter()
    _, sec = _fit_arms(D, Y, S, folds[:1], cfg)
    one = time.perf_counter() - t0
    unit, total = one * OUTER_FOLDS, one * OUTER_FOLDS * 20
    return dict(level=level, seed=seed, torch_threads=torch.get_num_threads(), parallelism="one process, no unit parallelism",
                seconds_one_fold=one, seconds_by_arm_one_fold=sec, projected_one_unit_seconds=unit,
                projected_20_units_single_process_seconds=total,
                projected_20_units_split_seconds={str(k): total / k for k in (2, 4)},
                note="fold 0 only, x5 folds x20 units; ideal split over N single-thread processes assumes no contention")


def parse_selector(argv=None, env=None):
    env = os.environ if env is None else env
    ap = argparse.ArgumentParser(description="E0d resumable runner: run a subset of (level, seed) units.")
    ap.add_argument("--levels", default=env.get("E0D_LEVELS"), help="comma list: generous,literature")
    ap.add_argument("--seeds", default=env.get("E0D_SEEDS"), help="comma list of seeds, e.g. 9201,9202")
    ap.add_argument("--workers", default=env.get("E0D_WORKERS"), help="processes (1 torch thread each)")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args(argv)
    return dict(levels=a.levels.split(",") if a.levels else None,
                seeds=[int(s) for s in a.seeds.split(",")] if a.seeds else None,
                workers=int(a.workers) if a.workers else None, smoke=a.smoke)


if __name__ == "__main__":
    import sys
    if "--time" in sys.argv:
        print(time_one_unit())
    else:
        sel = parse_selector([a for a in sys.argv[1:] if a != "--time"])
        r = run_e0d(**sel)
        print(r["decision"])
