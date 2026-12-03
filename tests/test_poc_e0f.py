import json

import numpy as np

from TRAMIL import node_stats as ns
from TRAMIL import poc_e0e as e
from TRAMIL import poc_e0f as f


def test_configs_follow_experiments_v15():
    c = f.FULL_CFG
    assert c["n_subj"] == 141 and c["n_pos"] == 44
    assert c["seeds"] == list(range(9401, 9411)) and f.SMOKE_CFG["seeds"] == [9401, 9402]
    assert f.SMOKE_CFG["n_subj"] == 141 and f.SMOKE_CFG["n_pos"] == 44 and f.SMOKE_CFG["smoke"] is True
    for k, v in e.FULL_CFG.items():
        if k not in ("seeds", "n_subj", "n_pos"):
            assert c[k] == v, k
    assert f.LEVELS == e.LEVELS


def test_paired_contrast_reports_both_levels_on_shared_resamples():
    y = np.array([0] * 20 + [1] * 20)
    idx = ns.stratified_bootstrap_indices(y, 400, np.random.default_rng(0))
    perfect = np.r_[np.linspace(0, 0.4, 20), np.linspace(0.6, 1, 20)]
    noise = np.random.default_rng(1).random(40)
    c = f.paired_contrast(perfect, noise, y, idx)
    assert set(c) == {"diff", "q025", "q05", "met025", "met05"}
    assert c["q025"] <= c["q05"] and c["met025"] is True and c["met05"] is True
    old = e.paired_contrast(perfect, noise, y, idx)
    assert c["diff"] == old["diff"] and c["q05"] == old["q05"]
    same = f.paired_contrast(noise, noise, y, idx)
    assert same["met025"] is False and same["met05"] is False


def test_decision_rule_on_the_oracle_contrast():
    ok = dict(oracle_gen=10, oracle_c025_gen=8)
    assert f.decide(ok) == dict(valid=True, rule="met", hc="confirmatory", complete=True)
    assert f.decide(dict(ok, oracle_c025_gen=7)) == dict(valid=True, rule="not met", hc="estimate", complete=True)
    assert f.decide(dict(ok, oracle_gen=7)) == dict(valid=False, rule="INVALID", hc="not decided", complete=True)
    assert f.decide(ok, n=10, finished=9)["complete"] is False


def _arm(ec91=True, met_h=True):
    return dict(auroc=0.7, p=0.01, lower=0.6, q95=0.55, ec91=ec91, meets_H=met_h, meets_valid=ec91,
                h5=dict(meets=True, n_meet=3, median_r=0.3, median_lower=0.1, nodes=[dict(r=0.3)] * 3), eta_m=[0.5] * 3)


def _con(m025, m05=True):
    return dict(diff=0.05, q025=0.01 if m025 else -0.01, q05=0.02 if m05 else -0.02, met025=m025, met05=m05)


def _unit(level, seed, ora=True, oc=True, fc=False):
    return dict(level=level, seed=seed, y=[0, 1], true_totals=[], contrast=dict(full_mk=_con(fc, fc), oracle_mk=_con(oc)),
                arms=dict(oracle=_arm(ora), full=_arm(), mk=_arm(), perm=dict(_arm(), p=None, ec91=None)))


def test_aggregate_counts_the_oracle_rule_and_missing_units_fail(tmp_path):
    seeds = list(range(9401, 9411))
    for s in seeds:
        (tmp_path / f"generous_{s}.json").write_text(json.dumps(_unit("generous", s, oc=s < 9409)))  # 8 of 10
        (tmp_path / f"literature_{s}.json").write_text(json.dumps(_unit("literature", s, oc=False)))
    cfg = dict(levels=["generous", "literature"], seeds=seeds)
    dec, rows, _ = f.aggregate(tmp_path, cfg)
    assert dec["counts"]["oracle_gen"] == 10 and dec["counts"]["oracle_c025_gen"] == 8
    assert dec["rule"] == "met" and dec["hc"] == "confirmatory"
    assert dec["power"]["generous"]["full_c025"] == 0 and dec["power"]["literature"]["oracle_c025"] == 0
    assert rows[("oracle", "generous")]["n_c025"] == 8 and rows[("oracle", "generous")]["n_c05"] == 10
    (tmp_path / "generous_9401.json").unlink()
    dec, _, _ = f.aggregate(tmp_path, cfg)
    assert dec["counts"]["oracle_c025_gen"] == 7 and dec["rule"] == "not met" and dec["complete"] is False


def test_smoke_end_to_end_writes_outputs_and_the_shard_stamp(tmp_path, monkeypatch):
    monkeypatch.setenv("FORGE_RUN_MODE", "smoke")
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "out"
    js = f.run_e0f(out, smoke=True, seeds=[9401], levels=["generous"], aggregate_seeds=[9401])
    unit = json.loads((out / "e0f_runs_smoke" / "generous_9401.json").read_text())
    assert len(unit["y"]) == 141 and sum(unit["y"]) == 44
    assert set(unit["contrast"]["oracle_mk"]) == {"diff", "q025", "q05", "met025", "met05"}
    md = (out / "poc_e0f_smoke.md").read_text()
    assert "E0f" in md and "| Decision (E0f) |" in md and "141" in md
    assert json.loads((out / "poc_e0f_smoke.json").read_text())["decision"]["generous"]["finished"] == 1
    stamp = json.loads((tmp_path / "shard.json").read_text(encoding="utf-8"))
    assert stamp["runs"]["smoke"] is True and "decision" in stamp["runs"]
    assert js["decision"]["counts"]["oracle_gen"] in (0, 1)
