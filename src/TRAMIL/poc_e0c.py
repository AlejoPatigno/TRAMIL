"""PoC E0c: fixes the residual penalty mu_a of Ec. 121 by the pre-registered rule (experiments v12, exp:E0 part E0c;
proposal r27, Ec. 120-122). Synthetic bags only; nothing here reads a MODMA or E-DAIC statistic.

For each seed the five grid values are trained together as ONE batched model (marker_residual.fit, mu_a vector), which
is exactly equal to five independent fits because the members share bags, init and shuffling and only mu_a differs.
"""
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from TRAMIL import marker_residual as mr
from TRAMIL.poc_e0 import OUT, _clean, _fmt

__provenance__ = {
    "revision": "research-concept-residual-semantic-prior-bipartite-mil-r27.md",
    "sections": ["1.2"],
    "equations": [117, 119, 120, 121, 122],
    "invariants": [
        "grid_batch_member_equals_training_that_value_alone",
        "selection_rule_takes_the_smallest_value_meeting_both_conditions",
        "planted_structure_G_unit_columns_v_orthogonal_and_known_shares",
    ],
}

K, D_M, D_X, N_INST = 3, 3, 32, 18
SHARES = (0.2, 0.5, 0.8)  # a_j^2 / (a_j^2 + c_j^2)
XI_SD = 0.5
GRID = (0.0, 0.01, 0.1, 1.0, 10.0)
TOL, FIRST_TERM_SLACK, SEED_FRACTION = 0.10, 1.05, 0.8

FULL_CFG = dict(smoke=False, seeds=[9101, 9102, 9103, 9104, 9105], grid=list(GRID), n=(52, 52, 200), epochs=400,
                patience=40, lr=3e-3, wd=1e-4, batch=8)
SMOKE_CFG = dict(smoke=True, seeds=[9101, 9102], grid=[0.0, 1.0, 10.0], n=(16, 16, 32), epochs=3, patience=2,
                 lr=3e-3, wd=1e-4, batch=8)

READINGS = """Readings of the pre-registered E0c spec (v12), fixed before any E0c run:
- Generator: per seed one fixed G (32x3, unit-norm columns), v (unit, orthogonal to col(G)) and gamma (unit 3-vector),
  shared by the train, validation and held-out splits. Per bag: u^m, u^a ~ N(0, 1) shared by the three nodes; marker
  m_bi = gamma u^m + eps (eps ~ N(0, I_3)); x_bi = G m_bi + v u^a + nu (nu ~ N(0, 0.5^2 I_32)); target
  s_bj = a_j u^m + c_j u^a + xi_bj.
- CHOSEN scale: a_j^2 + c_j^2 = 1 with a_j^2 in {0.2, 0.5, 0.8}, so a_j = sqrt(share_j), c_j = sqrt(1 - share_j);
  CHOSEN xi_bj ~ N(0, 0.5^2) (noise variance 0.25 against a noise-free target variance of 1).
- eta_true_j = a_j^2 / (a_j^2 + c_j^2): the share of the between-subject variance of the NOISE-FREE target
  a_j u^m + c_j u^a carried by u^m (u^m and u^a independent, unit variance). xi is excluded because it is not a
  between-subject signal either part can explain. It equals {0.2, 0.5, 0.8} by construction.
- Standardization on the training split only: acoustic and marker components over the training instances (Ec. 11, 119),
  node totals over the training subjects. eta^m is computed on the held-out bags with Ec. 122.
- Prior R (Ec. 117 stand-in): fixed routing, question i of 18 goes to node i // 6 (6 questions per node):
  R_ij = 1 if routed else 0. With mu_R = 0 it only feeds the attention of Ec. 20; the mu_R term of Ec. 121 is omitted.
- Optimizer: AdamW, lr 3e-3, weight decay 1e-4, batches of 8 bags, up to 400 epochs, early stop after 40 epochs
  without a validation improvement (E0b rule), best validation epoch restored; the validation criterion is the first
  term of Ec. 121 (class weights 1: the synthetic bags carry no label). lr is fixed, not searched (no HPO in E0c).
- Metrics per seed and grid value: eta^m_j, eta^a_j, share error = mean_j |eta^m_j - eta_true_j|, held-out first term
  of Ec. 121 on standardized targets.
- Rule (read once): mu_a is the smallest grid value with share error <= 0.10 in at least ceil(0.8 * n_seeds) seeds (4
  of 5) AND seed-mean held-out first term <= 1.05 x its value at mu_a = 0; else mu_a = 0 and the shares of E2 are
  reported as not interpretable."""


def routing_prior():
    R = np.zeros((N_INST, K))
    R[np.arange(N_INST), np.arange(N_INST) // (N_INST // K)] = 1.0
    return R


def make_data(seed, n=(52, 52, 200)):
    """Splits train/val/test with X (n, 18, 32), M (n, 18, 3), S (n, 3) plus the latents; structure shared by splits."""
    rng = np.random.default_rng(seed)
    G = rng.standard_normal((D_X, D_M))
    G /= np.linalg.norm(G, axis=0)
    v = rng.standard_normal(D_X)
    v -= G @ np.linalg.lstsq(G, v, rcond=None)[0]
    v /= np.linalg.norm(v)
    gamma = rng.standard_normal(D_M)
    gamma /= np.linalg.norm(gamma)
    eta = np.array(SHARES)
    a, c = np.sqrt(eta), np.sqrt(1.0 - eta)
    out = dict(G=G, v=v, gamma=gamma, a=a, c=c, eta_true=a ** 2 / (a ** 2 + c ** 2))
    for split, m in zip(("train", "val", "test"), n):
        um, ua = rng.standard_normal(m), rng.standard_normal(m)
        M = um[:, None, None] * gamma + rng.standard_normal((m, N_INST, D_M))
        X = M @ G.T + ua[:, None, None] * v + 0.5 * rng.standard_normal((m, N_INST, D_X))
        xi = XI_SD * rng.standard_normal((m, K))
        out[split] = dict(X=X, M=M, S=um[:, None] * a + ua[:, None] * c + xi, um=um, ua=ua, xi=xi)
    return out


def select_mu_a(grid, err, first):
    """The pre-registered rule. err, first: (n_seeds, n_grid) share errors and held-out first terms."""
    grid, err, first = list(grid), np.asarray(err, float), np.asarray(first, float)
    need = math.ceil(SEED_FRACTION * err.shape[0] - 1e-9)
    base = first[:, grid.index(0.0)].mean()
    rows = []
    for g, mu in enumerate(grid):
        n_ok = int((err[:, g] <= TOL + 1e-12).sum())
        ratio = float(first[:, g].mean() / base)
        rows.append(dict(mu_a=mu, seeds_within_tol=n_ok, first_term_ratio=ratio,
                         meets=bool(n_ok >= need and ratio <= FIRST_TERM_SLACK + 1e-12)))
    hit = next((r for r in rows if r["meets"]), None)
    return dict(mu_a=hit["mu_a"] if hit else 0.0, interpretable=hit is not None, rows=rows, need_seeds=need,
                verdict="supported" if hit else "not supported (mu_a = 0, shares of E2 not interpretable)")


def _prepare(d):
    """Standardize with the training split only and return torch float64 tensors."""
    tr = d["train"]
    mx, sx = mr.fit_scaler(tr["X"])
    mm, sm = mr.fit_scaler(tr["M"])
    ms, ss = tr["S"].mean(0), tr["S"].std(0)
    t = lambda a: torch.as_tensor(a, dtype=mr.DTYPE)  # noqa: E731
    return {k: dict(X=t(mr.apply_scaler(d[k]["X"], mx, sx)), M=t(mr.apply_scaler(d[k]["M"], mm, sm)),
                    S=t((d[k]["S"] - ms) / ss)) for k in ("train", "val", "test")}


def fit_seed(d, cfg, grid=None, seed=0):
    """Train the grid as one batched model and read the held-out bags once. Returns arrays over the grid."""
    grid = list(cfg["grid"] if grid is None else grid)
    p, R = _prepare(d), torch.as_tensor(routing_prior(), dtype=mr.DTYPE)
    model = mr.MarkerResidual(K, D_M, D_X, P=len(grid), seed=seed)
    mr.fit(model, p["train"]["X"], p["train"]["M"], R, p["train"]["S"], val=p["val"], mu_a=torch.tensor(grid),
           epochs=cfg["epochs"], patience=cfg["patience"], lr=cfg["lr"], wd=cfg["wd"], batch=cfg["batch"], seed=seed)
    te = p["test"]
    with torch.no_grad():
        parts = model.parts(te["X"], te["M"], R)
    eta_m, eta_a = mr.explained_shares(parts["Sm"], parts["Sa"])
    err = (eta_m - torch.as_tensor(d["eta_true"])).abs().mean(-1)
    return dict(grid=grid, eta_m=eta_m.numpy(), eta_a=eta_a.numpy(), share_error=err.numpy(),
                first_term=mr.first_term(model, te["X"], te["M"], R, te["S"]).numpy(),
                best_epoch=model.history["best_epoch"], epochs_run=len(model.history["val"]))


def time_one_fit(cfg=None, seed=None):
    """Seconds of one single fit (P = 1, mu_a = 0) and of one grid-batched fit (P = 5), and the projected full E0c."""
    cfg = FULL_CFG if cfg is None else cfg
    d = make_data(cfg["seeds"][0] if seed is None else seed, cfg["n"])
    t0 = time.perf_counter()
    one = fit_seed(d, cfg, grid=[0.0])
    t1 = time.perf_counter()
    grid = fit_seed(d, cfg)
    t2 = time.perf_counter()
    per_epoch = (t2 - t1) / grid["epochs_run"]
    return dict(seconds_single=t1 - t0, epochs_single=one["epochs_run"], seconds_batched_grid=t2 - t1,
                epochs_batched_grid=grid["epochs_run"],
                projected_full_seconds=len(FULL_CFG["seeds"]) * per_epoch * FULL_CFG["epochs"],
                projected_note="upper bound: 5 seeds x seconds per batched epoch x max epochs (no early stop)")


def _markdown(js):
    sel, grid = js["selection"], js["settings"]["grid"]
    L = ["# PoC E0c: marker-residual penalty mu_a on synthetic bags", "",
         "**Pre-registered synthetic check; no MODMA or E-DAIC file is read.**"
         + (" **SMOKE rehearsal, not a result.**" if js["smoke"] else ""), "", READINGS, "",
         "## Per seed (held-out bags)", "",
         "| Seed | mu_a | eta^m (3 nodes) | eta^a | Share error | Held-out first term | Best epoch |",
         "|---|---|---|---|---|---|---|"]
    for s, r in js["per_seed"].items():
        for g, mu in enumerate(grid):
            L.append(f"| {s} | {mu:g} | {', '.join(_fmt(x, 3) for x in r['eta_m'][g])} | "
                     f"{', '.join(_fmt(x, 3) for x in r['eta_a'][g])} | {_fmt(r['share_error'][g], 3)} | "
                     f"{_fmt(r['first_term'][g], 4)} | {r['best_epoch'][g]} |")
    L += ["", "## Grid summary (mean and range over seeds)", "",
          "| mu_a | Share error mean | Share error range | Seeds within 0.10 | Held-out first term mean | "
          "Ratio to mu_a = 0 | Meets both |", "|---|---|---|---|---|---|---|"]
    for g, row in enumerate(sel["rows"]):
        m, rg = sel["mean"]["share_error"][g], sel["range"]["share_error"][g]
        L.append(f"| {grid[g]:g} | {m:.3f} | [{rg[0]:.3f}, {rg[1]:.3f}] | "
                 f"{row['seeds_within_tol']}/{len(js['per_seed'])} | {sel['mean']['first_term'][g]:.4f} | "
                 f"{row['first_term_ratio']:.3f} | {'yes' if row['meets'] else 'no'} |")
    L += ["", f"**Selected mu_a = {sel['mu_a']:g}**; interpretable shares: {sel['interpretable']}; "
              f"verdict: {sel['verdict']}.", ""]
    return "\n".join(L)


def _plain(o):
    if isinstance(o, dict):
        return {k: _plain(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_plain(v) for v in o]
    return _plain(o.tolist()) if isinstance(o, np.ndarray) else o


def run_e0c(out_dir=OUT, smoke=False):
    cfg = SMOKE_CFG if smoke else FULL_CFG
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    per_seed = {str(s): fit_seed(make_data(s, cfg["n"]), cfg) for s in cfg["seeds"]}
    err = np.array([per_seed[str(s)]["share_error"] for s in cfg["seeds"]])
    first = np.array([per_seed[str(s)]["first_term"] for s in cfg["seeds"]])
    sel = select_mu_a(cfg["grid"], err, first)
    sel["mean"] = dict(share_error=err.mean(0), first_term=first.mean(0))
    sel["range"] = dict(share_error=np.stack([err.min(0), err.max(0)], 1),
                        first_term=np.stack([first.min(0), first.max(0)], 1))
    js = _clean(_plain(dict(smoke=smoke, readings=READINGS, per_seed=per_seed, selection=sel, settings=dict(
        seeds=cfg["seeds"], grid=cfg["grid"], n=list(cfg["n"]), epochs=cfg["epochs"], patience=cfg["patience"],
        lr=cfg["lr"], wd=cfg["wd"], batch=cfg["batch"], eta_true=list(SHARES)))))
    (out_dir / "poc_e0c.json").write_text(json.dumps(js, indent=2), encoding="utf-8")
    (out_dir / "poc_e0c.md").write_text(_markdown(js), encoding="utf-8")
    return js


if __name__ == "__main__":
    import sys
    r = run_e0c(smoke="--smoke" in sys.argv)
    print(r["selection"]["mu_a"], r["selection"]["verdict"])
