"""PoC E0e: E0d with a label-informative acoustic signal (experiments v14, exp:E0 part E0e; proposal r28).

The only generator change is u^a_b = lam * y_b + xi_b (poc_e0d.make_data, lam keyword). The oracle regresses each target
node's total on the planted latents [h_bj, u^a_b]. Everything else (folds, batched nulls, Ec. 91, H5, Holm) is E0d's;
on top of it every unit reports the paired AUROC contrast full - mk (and oracle - mk) on the shared bootstrap resamples.
Synthetic bags only. Resumable like E0d: python -m TRAMIL.poc_e0e --levels generous --seeds 9301,9302
"""
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from TRAMIL import node_stats as ns
from TRAMIL import poc_e0d as d0
from TRAMIL.poc_e0 import OUT, _clean, _fmt
from TRAMIL.poc_e0c import _plain
from TRAMIL.poc_e0d import K_T, auroc, make_data, outer_folds, permute_units, make_perms

__provenance__ = {
    "revision": "research-concept-residual-semantic-prior-bipartite-mil-r28.md",
    "sections": ["1.2"],
    "equations": [91, 117, 120, 123, 124, 125, 126, 127, 128, 129],
    "invariants": [
        "lam_zero_reproduces_the_e0d_generator",
        "oracle_design_includes_the_acoustic_signal",
        "paired_contrast_on_shared_bootstrap_resamples",
        "decision_rule_on_hand_built_counts",
    ],
}

LEVELS = {"literature": dict(rho=0.45, kappa=0.5, lam=0.5), "generous": dict(rho=0.75, kappa=1.2, lam=1.0)}
FULL_CFG = dict(d0.FULL_CFG, seeds=list(range(9301, 9311)))
SMOKE_CFG = dict(d0.SMOKE_CFG, seeds=[9301, 9302])

READINGS = """Readings of the pre-registered E0e spec (v14), fixed before any E0e run:
- Generator: E0d's, with ONE change: the per-subject acoustic signal is u^a_b = lam * y_b + xi_b, xi_b ~ N(0, 1)
  independent of everything else (lam = 0 reproduces E0d byte-identically; the RNG draw order is unchanged). ASSUMPTION:
  xi_b is E0d's own standard normal draw for u^a_b, so the paired seeds share every other array. Levels: literature
  (rho 0.45, kappa 0.5, lam 0.5), generous (rho 0.75, kappa 1.2, lam 1.0). Seeds 9301-9310, paired across levels; every
  other setting equals E0d's FULL_CFG (52 subjects, 23 positives, R_pi 99, B 2000, 400 epochs, patience 40, lr 3e-3,
  wd 1e-4, batch 8, mu_a 0, zeta 1). Prior, folds, nulls, standardization and the Ec. 124 head are E0d's.
- Arms: (a) full, (b) markers-only, (c) oracle: per target node an OLS regression of the standardized true total on the
  planted latents [h_bj, u^a_b] (the oracle reads u^a_b as well as h), fitted on the training subjects of each fold,
  then the Ec. 124 head with its own 99-member null, (d) permuted target (descriptive).
- Paired contrast: on the SAME B bootstrap resamples used for Ec. 91, diff = AUROC(full) - AUROC(mk) of the observed
  (member 0) out-of-fold scores against the observed labels; reported: the pooled difference, its 5% quantile q05
  (one-sided lower bound) and contrast_met = q05 > 0. The same for oracle - mk (descriptive ceiling).
- Decision, read once per level after all data sets. Generous: validity = the oracle meets Ec. 91 in at least 8 of 10
  data sets, else INVALID and no model criterion is read; if valid, "supported" iff the full model meets H-A under Holm
  (with Ec. 91) in at least 8 of 10 AND contrast_met (full - mk) in at least 8 of 10, else "not supported" (r28 returns
  to proposal deliberation). A data set that does not finish counts as a failure for both counts. Literature: the
  counts are reported as power, no verdict. H-B, H5 tiers, eta^m and oracle - mk are descriptive at both levels."""


# ---------------------------------------------------------------- oracle with the acoustic signal
def _design(D):
    """(B, 3, 2): per target node j the regressors [h_bj, u^a_b]."""
    return np.stack([D["h"], np.repeat(D["ua"][:, None], K_T, 1)], -1)


def _ols_multi(Z, Sz, itr, ite):
    """Per-node OLS (intercept + Z[:, j]) of Sz (P, B, 3) fitted on itr, evaluated on ite: (P, len(ite), 3)."""
    out = np.empty((Sz.shape[0], len(ite), K_T))
    for j in range(K_T):
        coef = np.linalg.lstsq(np.c_[np.ones(len(itr)), Z[itr, j]], Sz[:, itr, j].T, rcond=None)[0]
        out[:, :, j] = (np.c_[np.ones(len(ite)), Z[ite, j]] @ coef).T
    return out


def oracle_oof(D, Y, S, folds, cfg):
    """Arm (c) of E0e: E0d's oracle with the design [h, u^a] instead of h."""
    P, B, _ = S.shape
    St, Z = S[..., :K_T], _design(D)
    score, pred, bad = np.full((P, B), 0.5), np.zeros((B, K_T)), 0
    for f, (tr, te) in enumerate(folds):
        mu, sd = d0._train_stats(St, tr)
        Sz, oof = (St - mu) / sd, np.zeros((P, B, K_T))
        for gtr, gva in d0._inner_splits(tr, D["y"], f):
            oof[:, gva] = _ols_multi(Z, Sz, gtr, gva)
        pz = _ols_multi(Z, Sz, tr, te)
        score[:, te], nb = d0.head_scores(oof[:, tr], Y[:, tr], pz, cfg["zeta"])
        bad += nb
        pred[te] = pz[0] * sd[0] + mu[0]
    return dict(score=score, pred=pred, guard=bad)


def _fit_arms(D, Y, S, folds, cfg):
    R, out, sec = d0.routing_prior(), {}, {}
    Rp, _ = d0.permuted_prior(R)
    for name, fn in (("full", lambda: d0.neural_oof("full", D, Y, S, folds, cfg, R)),
                     ("mk", lambda: d0.neural_oof("mk", D, Y, S, folds, cfg)),
                     ("oracle", lambda: oracle_oof(D, Y, S, folds, cfg)),
                     ("perm", lambda: d0.neural_oof("full", D, Y[:1], S[:1], folds, cfg, Rp))):
        t0 = time.perf_counter()
        out[name] = fn()
        sec[name] = time.perf_counter() - t0
    return out, sec


# ---------------------------------------------------------------- paired contrast, decision
def paired_contrast(score_a, score_b, y, idx):
    """AUROC(a) - AUROC(b) on the shared resamples idx (B, n): pooled difference, 5% quantile, q05 > 0."""
    y = np.asarray(y)
    diff = auroc(np.asarray(score_a)[idx], y[idx]) - auroc(np.asarray(score_b)[idx], y[idx])
    q05 = float(np.quantile(diff, 0.05))
    return dict(diff=float(auroc(score_a, y) - auroc(score_b, y)), q05=q05, met=bool(q05 > 0))


def decide(counts, n=10, thr=None, finished=None):
    """Generous-level rule. counts: oracle_gen (oracle meets Ec. 91), full_ha_gen, contrast_gen. thr = ceil(0.8 n)."""
    thr = math.ceil(0.8 * n - 1e-9) if thr is None else thr
    valid = counts["oracle_gen"] >= thr
    kill = ("INVALID" if not valid else "supported" if counts["full_ha_gen"] >= thr and counts["contrast_gen"] >= thr
            else "not supported")
    return dict(valid=bool(valid), kill=kill, complete=finished is None or finished >= n)


# ---------------------------------------------------------------- per-unit run
def run_unit(level, seed, cfg, folds=None, contrast_fn=None):
    """One (level, data set): E0d's four arms and decisions plus the paired contrasts full - mk and oracle - mk."""
    t0 = time.perf_counter()
    lam = LEVELS[level]["lam"]
    D = make_data(seed, level, cfg["n_subj"], cfg["n_pos"], lam=lam)
    y = D["y"]
    Y, S = permute_units(y, D["S"], make_perms(len(y), cfg["R_pi"], seed))
    folds = outer_folds(y, seed) if folds is None else folds
    idx = ns.stratified_bootstrap_indices(y, cfg["B_boot"], np.random.default_rng(seed))
    o, sec = _fit_arms(D, Y, S, folds, cfg)
    arms = {}
    for name in ("full", "mk", "oracle"):
        arms[name] = d0._summary(D, folds, o[name], d0.summarize_scores(o[name]["score"], Y, idx, cfg["R_pi"]), idx,
                                 name != "oracle")
    arms["perm"] = d0._summary(D, folds, o["perm"], dict(auroc=float(auroc(o["perm"]["score"][0], y)), p=None, ec91=None),
                               idx, True)
    pa, pb = d0.holm_pair(arms["full"]["p"], arms["mk"]["p"])
    arms["full"]["holm"], arms["mk"]["holm"] = bool(pa), bool(pb)
    arms["full"]["meets_H"], arms["mk"]["meets_H"] = bool(pa and arms["full"]["ec91"]), bool(pb and arms["mk"]["ec91"])
    cf = paired_contrast if contrast_fn is None else contrast_fn  # E0f passes its two-level contrast
    contrast = {f"{a}_mk": cf(o[a]["score"][0], o["mk"]["score"][0], y, idx) for a in ("full", "oracle")}
    return dict(level=level, seed=seed, true_totals=D["S"][:, :K_T].tolist(), y=y.tolist(), arms=arms,
                contrast=contrast, seconds=dict(sec, total=time.perf_counter() - t0),
                settings=dict({k: cfg[k] for k in ("n_subj", "n_pos", "R_pi", "B_boot", "epochs", "patience", "lr", "wd",
                                                   "batch", "mu_a", "zeta", "smoke")}, lam=lam))


# ---------------------------------------------------------------- resumable runner, aggregation, report
def _run_and_save(level, seed, cfg, runs_dir, unit_fn=None):
    path = Path(runs_dir) / f"{level}_{seed}.json"
    if path.exists():
        return str(path), False
    js = _clean(_plain((run_unit if unit_fn is None else unit_fn)(level, seed, cfg)))
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(js), encoding="utf-8")
    os.replace(tmp, path)
    return str(path), True


def aggregate(runs_dir, cfg, seeds=None):
    """Counts and medians over the registered grid; a missing unit counts as a failure in every count."""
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
            ct = [u["contrast"][f"{name}_mk"] for u in us] if name in ("full", "oracle") else []
            rows[(name, lv)] = dict(
                finished=len(us), n_ec91=sum(bool(x["ec91"]) for x in a) if name != "perm" else None,
                n_H=sum(bool(x["meets_H"]) for x in a) if name in ("full", "mk") else None,
                n_h5=sum(bool(x["h5"]["meets"]) for x in a), p=d0._med([x["p"] for x in a]),
                r=d0._med([x["h5"]["median_r"] for x in a]), lower=d0._med([x["h5"]["median_lower"] for x in a]),
                share=d0._med([d0._med(x["eta_m"]) if x.get("eta_m") else None for x in a]),
                n_contrast=sum(c["met"] for c in ct) if ct else None,
                contrast_diff=d0._med([c["diff"] for c in ct]) if ct else None,
                contrast_q05=d0._med([c["q05"] for c in ct]) if ct else None)
    cnt = lambda name, lv, k: rows[(name, lv)][k] if lv in cfg["levels"] else 0  # noqa: E731
    counts = dict(oracle_gen=cnt("oracle", "generous", "n_ec91"), full_ha_gen=cnt("full", "generous", "n_H"),
                  contrast_gen=cnt("full", "generous", "n_contrast"))
    finished = min(rows[("full", lv)]["finished"] for lv in cfg["levels"])
    out = decide(counts, n=n, finished=finished)
    out.update(counts=counts, n=n, finished=finished, thr=math.ceil(0.8 * n - 1e-9))
    for lv in cfg["levels"]:
        f = rows[("full", lv)]["finished"]
        out[lv] = dict(finished=f, n=n, complete=f >= n)
    if "literature" in cfg["levels"]:  # power only, no verdict
        out["literature"]["power"] = dict(oracle=cnt("oracle", "literature", "n_ec91"),
                                          full_ha=cnt("full", "literature", "n_H"),
                                          contrast=cnt("full", "literature", "n_contrast"))
    return out, rows, units


_ARM_NAMES = d0._ARM_NAMES


def _markdown(js):
    d, rows, thr, n = js["decision"], js["rows"], js["decision"]["thr"], js["decision"]["n"]
    na = lambda v, f=lambda x: str(x): "n/a" if v is None else f(v)  # noqa: E731
    L = ["# PoC E0e: favorable-scenario kill test with a label-informative acoustic signal (synthetic)", "",
         "**Pre-registered synthetic check; no MODMA or E-DAIC file is read. A decision is read only when every data "
         "set has finished.**" + (" **SMOKE rehearsal, not a result.**" if js["smoke"] else ""), "",
         "Data sets finished: " + ", ".join(f"{lv} {d[lv]['finished']}/{n}" for lv in js["levels"]) + ".", "",
         READINGS, "", "## Arms by level", "",
         "| Arm and level (E0e) | Data sets meeting Ec. 91 | Data sets meeting H-A or H-B under Holm | "
         "Data sets meeting H5 on two or more target nodes | Median permutation p | "
         "Median within-group r, target nodes | Median lower bound, target nodes | Median marker share | "
         "Paired contrast met (arm - mk) | Median AUROC difference | Median q05 |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for lv in ("generous", "literature"):
        for name in ("oracle", "full", "mk", "perm"):
            r = rows.get((name, lv))
            if r is None:
                continue
            L.append(f"| {_ARM_NAMES[name]}, {lv} | {na(r['n_ec91'], lambda x: f'{x}/{n}')} | "
                     f"{na(r['n_H'], lambda x: f'{x}/{n}')} | {r['n_h5']}/{n} | {na(r['p'], lambda x: _fmt(x, 3))} | "
                     f"{na(r['r'], lambda x: _fmt(x, 3))} | {na(r['lower'], lambda x: _fmt(x, 3))} | "
                     f"{na(r['share'], lambda x: _fmt(x, 3))} | {na(r['n_contrast'], lambda x: f'{x}/{n}')} | "
                     f"{na(r['contrast_diff'], lambda x: _fmt(x, 3))} | {na(r['contrast_q05'], lambda x: _fmt(x, 3))} |")
    c = d["counts"]
    outcome = lambda ok: "met" if ok else "not met"  # noqa: E731
    ev = lambda ok: outcome(ok) if d["valid"] else "not evaluated (INVALID)"  # noqa: E731
    L += ["", "## Decision", "", "| Decision (E0e) | Count | Threshold | Outcome |", "|---|---|---|---|",
          f"| Validity: oracle at the generous level | {c['oracle_gen']}/{n} | {thr}/{n} | "
          f"{'valid' if d['valid'] else 'INVALID'} |",
          f"| Kill rule: full model H-A at the generous level | {c['full_ha_gen']}/{n} | {thr}/{n} | "
          f"{ev(c['full_ha_gen'] >= thr)} |",
          f"| Kill rule: paired contrast full - mk at the generous level | {c['contrast_gen']}/{n} | {thr}/{n} | "
          f"{ev(c['contrast_gen'] >= thr)} |"]
    if "power" in d.get("literature", {}):
        p = d["literature"]["power"]
        L.append(f"| Literature level (power only, no verdict) | oracle {p['oracle']}, full H-A {p['full_ha']}, "
                 f"contrast {p['contrast']} | n/a | n/a |")
    L += ["", f"**Verdict at the generous level: {d['kill']}**"
          + ("" if d["complete"] else f" (INCOMPLETE: {d['finished']} of {n} data sets finished; missing ones count "
                                     "as failures)") + ".", "",
          "## Per data set", "", "| Level | Seed | Arm | AUROC | Lower bound | 95th smallest null | p | Ec. 91 | "
          "H5 nodes met | r (3 target nodes) | eta^m | Contrast vs mk (diff / q05 / met) |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for (lv, s), u in sorted(js["units"].items()):
        for name in ("oracle", "full", "mk", "perm"):
            a, ct = u["arms"][name], u["contrast"].get(f"{name}_mk")
            cell = na(ct, lambda c: " / ".join((_fmt(c["diff"], 3), _fmt(c["q05"], 3), str(c["met"]))))
            L.append(f"| {lv} | {s} | {_ARM_NAMES[name]} | {_fmt(a['auroc'], 3)} | {na(a.get('lower'), lambda x: _fmt(x, 3))} | "
                     f"{na(a.get('q95'), lambda x: _fmt(x, 3))} | {na(a['p'], lambda x: _fmt(x, 3))} | "
                     f"{na(a['ec91'])} | {a['h5']['n_meet']} | {', '.join(_fmt(x['r'], 2) for x in a['h5']['nodes'])} | "
                     f"{na(a.get('eta_m') and d0._med(a['eta_m']), lambda x: _fmt(x, 2))} | "
                     f"{cell} |")
    return "\n".join(L + [""])


def run_e0e(out_dir=OUT, smoke=False, levels=None, seeds=None, workers=None, aggregate_seeds=None):
    """Run the missing (level, seed) units of the selection, then aggregate every unit on disk into poc_e0e.json/.md."""
    cfg = SMOKE_CFG if smoke else FULL_CFG
    out_dir = Path(out_dir)
    tag = "_smoke" if smoke else ""
    runs = out_dir / f"e0e_runs{tag}"
    runs.mkdir(parents=True, exist_ok=True)
    todo = [(lv, s) for lv in (levels or cfg["levels"]) for s in (seeds or cfg["seeds"])
            if not (runs / f"{lv}_{s}.json").exists()]
    if workers and workers > 1 and len(todo) > 1:
        with ProcessPoolExecutor(max_workers=workers, initializer=d0._init_worker) as ex:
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
    (out_dir / f"poc_e0e{tag}.json").write_text(json.dumps(js, indent=1), encoding="utf-8")
    (out_dir / f"poc_e0e{tag}.md").write_text(md, encoding="utf-8")
    from TRAMIL.e1_run import _stamp  # shard.json for the remote smoke verdict; no-op outside the runner
    _stamp(dict(smoke=smoke, decision=js["decision"]))
    return dict(js, decision=decision)


def time_one_unit(level="generous", seed=9301, cfg=None):
    """E0d's one-fold timing with E0e's data set and arms."""
    cfg = FULL_CFG if cfg is None else cfg
    D = make_data(seed, level, cfg["n_subj"], cfg["n_pos"], lam=LEVELS[level]["lam"])
    Y, S = permute_units(D["y"], D["S"], make_perms(len(D["y"]), cfg["R_pi"], seed))
    t0 = time.perf_counter()
    _, sec = _fit_arms(D, Y, S, outer_folds(D["y"], seed)[:1], cfg)
    one = time.perf_counter() - t0
    return dict(level=level, seed=seed, seconds_one_fold=one, seconds_by_arm_one_fold=sec,
                projected_one_unit_seconds=one * d0.OUTER_FOLDS,
                projected_20_units_single_process_seconds=one * d0.OUTER_FOLDS * 20)


def parse_selector(argv=None, env=None):
    env = os.environ if env is None else env
    return d0.parse_selector(argv, {k.replace("E0E", "E0D"): v for k, v in env.items()})


if __name__ == "__main__":
    import sys
    if "--time" in sys.argv:
        print(time_one_unit())
    else:
        print(run_e0e(**parse_selector([a for a in sys.argv[1:] if a != "--time"], os.environ))["decision"])
