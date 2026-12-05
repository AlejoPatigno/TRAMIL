import json

import numpy as np
import pytest

from TRAMIL import node_stats as ns
from TRAMIL import poc_e0d as d0
from TRAMIL import poc_e0e as e


def test_make_data_lam_zero_is_e0d_and_lam_shifts_ua_by_lam_y():
    a, b = d0.make_data(9301, "generous"), d0.make_data(9301, "generous", lam=0.0)
    for k in ("y", "S", "h", "M", "X", "ua", "G", "v", "gamma"):
        np.testing.assert_array_equal(a[k], b[k])
    c = d0.make_data(9301, "generous", lam=1.0)
    np.testing.assert_allclose(c["ua"], a["ua"] + 1.0 * a["y"], atol=1e-12)
    np.testing.assert_array_equal(c["S"], a["S"])
    np.testing.assert_array_equal(c["M"], a["M"])


def test_configs_follow_experiments_v14():
    c = e.FULL_CFG
    assert c["seeds"] == list(range(9301, 9311)) and e.SMOKE_CFG["seeds"] == [9301, 9302]
    assert e.LEVELS["literature"] == dict(rho=0.45, kappa=0.5, lam=0.5)
    assert e.LEVELS["generous"] == dict(rho=0.75, kappa=1.2, lam=1.0)
    for k, v in d0.FULL_CFG.items():
        if k != "seeds":
            assert c[k] == v, k


def test_oracle_design_carries_ua_beside_h():
    D = d0.make_data(9301, "generous", lam=1.0)
    Z = e._design(D)
    assert Z.shape == (52, 3, 2)
    np.testing.assert_array_equal(Z[:, 1, 0], D["h"][:, 1])
    np.testing.assert_array_equal(Z[:, 1, 1], D["ua"])
    rng = np.random.default_rng(0)
    Sz = (2.0 * D["h"] + 3.0 * D["ua"][:, None])[None] + 0 * rng.standard_normal((1, 52, 3))
    tr, te = np.arange(40), np.arange(40, 52)
    np.testing.assert_allclose(e._ols_multi(Z, Sz, tr, te), Sz[:, te], atol=1e-8)  # exact only with the ua column


def test_paired_contrast_on_shared_resamples():
    y = np.array([0] * 20 + [1] * 20)
    idx = ns.stratified_bootstrap_indices(y, 300, np.random.default_rng(0))
    perfect = np.r_[np.linspace(0, 0.4, 20), np.linspace(0.6, 1, 20)]
    noise = np.random.default_rng(1).random(40)
    c = e.paired_contrast(perfect, noise, y, idx)
    assert c["diff"] > 0.2 and c["q05"] > 0 and c["met"] is True
    same = e.paired_contrast(noise, noise, y, idx)
    assert same["diff"] == 0 and same["q05"] == 0 and same["met"] is False


def test_decision_rule():
    ok = dict(oracle_gen=10, full_ha_gen=8, contrast_gen=8)
    assert e.decide(ok) == dict(valid=True, kill="supported", complete=True)
    assert e.decide(dict(ok, oracle_gen=7)) == dict(valid=False, kill="INVALID", complete=True)
    assert e.decide(dict(ok, contrast_gen=7))["kill"] == "not supported"
    assert e.decide(dict(ok, full_ha_gen=7))["kill"] == "not supported"
    assert e.decide(ok, n=10, finished=9)["complete"] is False


def _arm(ec91=True, met_h=True):
    return dict(auroc=0.7, p=0.01, lower=0.6, q95=0.55, ec91=ec91, meets_H=met_h, meets_valid=ec91,
                h5=dict(meets=True, n_meet=3, median_r=0.3, median_lower=0.1, nodes=[dict(r=0.3)] * 3), eta_m=[0.5] * 3)


def _unit(level, seed, ora=True, ha=True, contrast=True):
    con = lambda m: dict(diff=0.1, q05=0.02 if m else -0.02, met=m)  # noqa: E731
    return dict(level=level, seed=seed, y=[0, 1], true_totals=[], contrast=dict(full_mk=con(contrast), oracle_mk=con(True)),
                arms=dict(oracle=_arm(ora), full=_arm(ha, ha), mk=_arm(False, False), perm=dict(_arm(), p=None, ec91=None)))


def _write(tmp_path, spec, seeds):
    for (lv, s), kw in spec.items():
        (tmp_path / f"{lv}_{s}.json").write_text(json.dumps(_unit(lv, s, **kw)))
    return dict(levels=["generous", "literature"], seeds=seeds)


def test_aggregate_applies_the_rule_counts_missing_as_failure_and_gives_literature_no_verdict(tmp_path):
    seeds = list(range(9301, 9311))
    spec = {("generous", s): dict(contrast=s < 9308) for s in seeds}  # contrast met in 7 of 10
    spec.update({("literature", s): {} for s in seeds})
    cfg = _write(tmp_path, spec, seeds)
    dec, rows, _ = e.aggregate(tmp_path, cfg)
    assert dec["counts"] == dict(oracle_gen=10, full_ha_gen=10, contrast_gen=7) and dec["kill"] == "not supported"
    assert "kill" not in dec["literature"] and dec["literature"]["power"]["full_ha"] == 10
    (tmp_path / "generous_9301.json").unlink()
    (tmp_path / "generous_9302.json").unlink()
    dec, _, _ = e.aggregate(tmp_path, cfg)  # 2 missing: counted as failures
    assert dec["counts"]["full_ha_gen"] == 8 and dec["counts"]["contrast_gen"] == 5 and dec["complete"] is False


def test_smoke_end_to_end_writes_outputs_and_the_shard_stamp(tmp_path, monkeypatch):
    monkeypatch.setenv("FORGE_RUN_MODE", "smoke")
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "out"
    js = e.run_e0e(out, smoke=True, seeds=[9301], levels=["generous"], aggregate_seeds=[9301])
    runs = out / "e0e_runs_smoke"
    assert (runs / "generous_9301.json").exists()
    unit = json.loads((runs / "generous_9301.json").read_text())
    assert set(unit["contrast"]) == {"full_mk", "oracle_mk"} and set(unit["contrast"]["full_mk"]) == {"diff", "q05", "met"}
    assert unit["settings"]["lam"] == 1.0
    md = (out / "poc_e0e_smoke.md").read_text()
    assert "E0e" in md and "u^a_b = lam" in md and "| Decision (E0e) |" in md
    assert json.loads((out / "poc_e0e_smoke.json").read_text())["decision"]["generous"]["finished"] == 1
    stamp = json.loads((tmp_path / "shard.json").read_text(encoding="utf-8"))
    assert stamp["runs"]["smoke"] is True and "decision" in stamp["runs"]
    assert js["decision"]["counts"]["oracle_gen"] in (0, 1)
