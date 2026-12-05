"""PoC E0f: detectability of H-C at the E-DAIC sample size (experiments v15, exp:E0 part E0f; proposal r29).

E0e's generator, arms and per-unit pipeline at 141 subjects with 44 positive, on fresh seeds. The paired contrast is read
at two one-sided levels (2.5% and 5% quantiles of the shared bootstrap resamples); the decision rule is stated on the
oracle - markers-only contrast at 0.025, the smaller local level of H-C under the graph of F1.
Synthetic bags only. Resumable: python -m TRAMIL.poc_e0f --levels generous --seeds 9401,9402
"""
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from TRAMIL import poc_e0d as d0
from TRAMIL import poc_e0e as e
from TRAMIL.poc_e0 import OUT, _clean, _fmt
from TRAMIL.poc_e0c import _plain
from TRAMIL.poc_e0d import auroc

__provenance__ = {
    "revision": "research-concept-residual-semantic-prior-bipartite-mil-r29.md",
    "sections": ["1.1", "1.2"],
    "equations": [85, 91, 120, 123, 124, 126],
    "invariants": [
        "configs_follow_experiments_v15",
        "paired_contrast_reports_both_levels_on_shared_resamples",
        "decision_rule_on_the_oracle_contrast",
        "aggregate_counts_the_oracle_rule_and_missing_units_fail",
    ],
}

LEVELS = e.LEVELS
FULL_CFG = dict(e.FULL_CFG, n_subj=141, n_pos=44, seeds=list(range(9401, 9411)))
SMOKE_CFG = dict(e.SMOKE_CFG, n_subj=141, n_pos=44, seeds=[9401, 9402])

READINGS = """Readings of the pre-registered E0f spec (v15), fixed before any E0f run:
- Generator and arms: E0e's (u^a_b = lam * y_b + xi_b; literature rho 0.45, kappa 0.5, lam 0.5; generous rho 0.75,
  kappa 1.2, lam 1.0; arms full, markers-only, oracle on [h_bj, u^a_b] with the Ec. 124 head, permuted target), at
  141 subjects with 44 positive (the E-DAIC Wizard-of-Oz training subjects with bags). Seeds 9401-9410, paired across
  levels; every other setting equals E0e's FULL_CFG (R_pi 99, B 2000, hyperparameters, mu_a 0, zeta 1). The bag shape
  stays MODMA's (18 fixed questions, three markers), a declared threat.
- Paired contrast per unit, on the SAME B bootstrap resamples used for Ec. 91: diff = AUROC(arm) - AUROC(mk) of the
  observed out-of-fold scores; q025 and q05 = its 2.5% and 5% quantiles; met025 = q025 > 0, met05 = q05 > 0.
- Decision, read once at the generous level after all data sets: validity = the oracle meets Ec. 91 in at least 8 of 10,
  else INVALID; if valid, rule met iff oracle - mk met025 in at least 8 of 10 -> H-C confirmatory in E9, else H-C is an
  estimate and framing branch (i) of r29 is unavailable. A data set that does not finish counts as a failure. Power only,
  no verdict: full - mk at 0.025 and 0.05, H-A and H-B, and every count at the literature level."""


def paired_contrast(score_a, score_b, y, idx):
    """AUROC(a) - AUROC(b) on the shared resamples idx (B, n), read at the one-sided levels 0.025 and 0.05."""
    y = np.asarray(y)
    diff = auroc(np.asarray(score_a)[idx], y[idx]) - auroc(np.asarray(score_b)[idx], y[idx])
    q025, q05 = float(np.quantile(diff, 0.025)), float(np.quantile(diff, 0.05))
    return dict(diff=float(auroc(score_a, y) - auroc(score_b, y)), q025=q025, q05=q05,
                met025=bool(q025 > 0), met05=bool(q05 > 0))


def decide(counts, n=10, thr=None, finished=None):
    """Generous-level rule. counts: oracle_gen (oracle meets Ec. 91), oracle_c025_gen (oracle - mk met025)."""
    thr = math.ceil(0.8 * n - 1e-9) if thr is None else thr
    valid = counts["oracle_gen"] >= thr
    met = valid and counts["oracle_c025_gen"] >= thr
    return dict(valid=bool(valid), rule="INVALID" if not valid else "met" if met else "not met",
                hc="not decided" if not valid else "confirmatory" if met else "estimate",
                complete=finished is None or finished >= n)


def run_unit(level, seed, cfg, folds=None):
    """One (level, data set): E0e's unit with the two-level contrast."""
    return e.run_unit(level, seed, cfg, folds, contrast_fn=paired_contrast)


def aggregate(runs_dir, cfg, seeds=None):
    """Counts and medians over the registered grid; a missing unit counts as a failure in every count."""
    seeds, units = list(cfg["seeds"] if seeds is None else seeds), {}
    for lv in cfg["levels"]:
        for s in seeds:
            p = Path(runs_dir) / f"{lv}_{s}.json"
            if p.exists():
                units[(lv, s)] = json.loads(p.read_text(encoding="utf-8"))
    rows, n = {}, len(seeds)
    for lv in cfg["levels"]:
        us = [units[(lv, s)] for s in seeds if (lv, s) in units]
        for name in ("oracle", "full", "mk", "perm"):
            a = [u["arms"][name] for u in us]
            ct = [u["contrast"][f"{name}_mk"] for u in us] if name in ("full", "oracle") else []
            rows[(name, lv)] = dict(
                finished=len(us), n_ec91=sum(bool(x["ec91"]) for x in a) if name != "perm" else None,
                n_H=sum(bool(x["meets_H"]) for x in a) if name in ("full", "mk") else None,
                auroc=d0._med([x["auroc"] for x in a]),
                n_c025=sum(c["met025"] for c in ct) if ct else None, n_c05=sum(c["met05"] for c in ct) if ct else None,
                diff=d0._med([c["diff"] for c in ct]) if ct else None,
                q025=d0._med([c["q025"] for c in ct]) if ct else None)
    cnt = lambda name, lv, k: rows[(name, lv)][k] if lv in cfg["levels"] else 0  # noqa: E731
    counts = dict(oracle_gen=cnt("oracle", "generous", "n_ec91"), oracle_c025_gen=cnt("oracle", "generous", "n_c025"))
    finished = min(rows[("full", lv)]["finished"] for lv in cfg["levels"])
    out = decide(counts, n=n, finished=finished)
    out.update(counts=counts, n=n, finished=finished, thr=math.ceil(0.8 * n - 1e-9), power={})
    for lv in cfg["levels"]:
        out[lv] = dict(finished=rows[("full", lv)]["finished"], n=n, complete=rows[("full", lv)]["finished"] >= n)
        out["power"][lv] = dict(oracle_ec91=cnt("oracle", lv, "n_ec91"), oracle_c025=cnt("oracle", lv, "n_c025"),
                                full_c025=cnt("full", lv, "n_c025"), full_c05=cnt("full", lv, "n_c05"),
                                full_ha=cnt("full", lv, "n_H"), mk_hb=cnt("mk", lv, "n_H"))
    return out, rows, units


def _markdown(js):
    d, rows, thr, n = js["decision"], js["rows"], js["decision"]["thr"], js["decision"]["n"]
    na = lambda v, f=lambda x: str(x): "n/a" if v is None else f(v)  # noqa: E731
    cnt = lambda v: na(v, lambda x: f"{x}/{n}")  # noqa: E731
    L = ["# PoC E0f: detectability of H-C at the E-DAIC sample size, 141 subjects with 44 positive (synthetic)", "",
         "**Pre-registered synthetic check; no MODMA or E-DAIC file is read. A decision is read only when every data "
         "set has finished.**" + (" **SMOKE rehearsal, not a result.**" if js["smoke"] else ""), "",
         "Data sets finished: " + ", ".join(f"{lv} {d[lv]['finished']}/{n}" for lv in js["levels"]) + ".", "",
         READINGS, "", "## Arms by level", "",
         "| Arm and level (E0f) | Data sets meeting Ec. 91 | Data sets meeting H-A or H-B under Holm | "
         "Contrast to markers-only above zero at 0.025 | Contrast to markers-only above zero at 0.05 | Median AUROC | "
         "Median paired AUROC difference to markers-only | Median 2.5% bound |",
         "|---|---|---|---|---|---|---|---|"]
    for lv in ("generous", "literature"):
        for name in ("oracle", "full", "mk", "perm"):
            r = rows.get((name, lv))
            if r is None:
                continue
            L.append(f"| {d0._ARM_NAMES[name]}, {lv} | {cnt(r['n_ec91'])} | {cnt(r['n_H'])} | {cnt(r['n_c025'])} | "
                     f"{cnt(r['n_c05'])} | {na(r['auroc'], lambda x: _fmt(x, 3))} | {na(r['diff'], lambda x: _fmt(x, 3))} | "
                     f"{na(r['q025'], lambda x: _fmt(x, 3))} |")
    c = d["counts"]
    L += ["", "## Decision", "", "| Decision (E0f) | Count | Threshold | Outcome |", "|---|---|---|---|",
          f"| Validity: oracle Ec. 91 at the generous level | {c['oracle_gen']}/{n} | {thr}/{n} | "
          f"{'valid' if d['valid'] else 'INVALID'} |",
          f"| Decision rule: oracle contrast at 0.025 at the generous level | {c['oracle_c025_gen']}/{n} | {thr}/{n} | "
          f"{d['rule']} |",
          f"| Status of H-C in E9 | n/a | n/a | {d['hc']} |", ""]
    for lv, p in d["power"].items():
        L.append(f"Power ({lv}, no verdict): full - mk at 0.025 {p['full_c025']}/{n}, at 0.05 {p['full_c05']}/{n}; "
                 f"full H-A {p['full_ha']}/{n}; markers-only H-B {p['mk_hb']}/{n}.")
    L += ["", f"**Decision at the generous level: rule {d['rule']}; H-C {d['hc']}**"
          + ("" if d["complete"] else f" (INCOMPLETE: {d['finished']} of {n} data sets finished; missing ones count "
                                     "as failures)") + ".", "",
          "## Per data set", "", "| Level | Seed | Arm | AUROC | Lower bound | 95th smallest null | p | Ec. 91 | "
          "Contrast vs mk (diff / q025 / q05) |", "|---|---|---|---|---|---|---|---|---|"]
    for (lv, s), u in sorted(js["units"].items()):
        for name in ("oracle", "full", "mk", "perm"):
            a, ct = u["arms"][name], u["contrast"].get(f"{name}_mk")
            cell = na(ct, lambda c: " / ".join(_fmt(c[k], 3) for k in ("diff", "q025", "q05")))
            L.append(f"| {lv} | {s} | {d0._ARM_NAMES[name]} | {_fmt(a['auroc'], 3)} | "
                     f"{na(a.get('lower'), lambda x: _fmt(x, 3))} | {na(a.get('q95'), lambda x: _fmt(x, 3))} | "
                     f"{na(a['p'], lambda x: _fmt(x, 3))} | {na(a['ec91'])} | {cell} |")
    return "\n".join(L + [""])


def run_e0f(out_dir=OUT, smoke=False, levels=None, seeds=None, workers=None, aggregate_seeds=None):
    """Run the missing (level, seed) units of the selection, then aggregate every unit on disk into poc_e0f.json/.md."""
    cfg = SMOKE_CFG if smoke else FULL_CFG
    out_dir = Path(out_dir)
    tag = "_smoke" if smoke else ""
    runs = out_dir / f"e0f_runs{tag}"
    runs.mkdir(parents=True, exist_ok=True)
    todo = [(lv, s) for lv in (levels or cfg["levels"]) for s in (seeds or cfg["seeds"])
            if not (runs / f"{lv}_{s}.json").exists()]
    if workers and workers > 1 and len(todo) > 1:
        with ProcessPoolExecutor(max_workers=workers, initializer=d0._init_worker) as ex:
            for fut in [ex.submit(e._run_and_save, lv, s, cfg, runs, run_unit) for lv, s in todo]:
                fut.result()
    else:
        for lv, s in todo:
            e._run_and_save(lv, s, cfg, runs, run_unit)
    decision, rows, units = aggregate(runs, cfg, aggregate_seeds)
    js = _clean(_plain(dict(smoke=smoke, levels=cfg["levels"], readings=READINGS, decision=decision,
                            rows={f"{a}|{lv}": v for (a, lv), v in rows.items()},
                            units={f"{lv}_{s}": u for (lv, s), u in units.items()})))
    md = _markdown(dict(smoke=smoke, levels=cfg["levels"], decision=decision, rows=rows, units=units))
    (out_dir / f"poc_e0f{tag}.json").write_text(json.dumps(js, indent=1), encoding="utf-8")
    (out_dir / f"poc_e0f{tag}.md").write_text(md, encoding="utf-8")
    from TRAMIL.e1_run import _stamp  # shard.json for the remote smoke verdict; no-op outside the runner
    _stamp(dict(smoke=smoke, decision=js["decision"]))
    return dict(js, decision=decision)


def parse_selector(argv=None, env=None):
    env = os.environ if env is None else env
    return d0.parse_selector(argv, {k.replace("E0F", "E0D"): v for k, v in env.items()})


if __name__ == "__main__":
    import sys
    print(run_e0f(**parse_selector(sys.argv[1:], os.environ))["decision"])
