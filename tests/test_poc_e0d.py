import json

import numpy as np
import pytest

from TRAMIL import node_stats as ns
from TRAMIL import poc_e0d as e


def test_full_config_matches_the_registered_protocol():
    c = e.FULL_CFG
    assert c["seeds"] == list(range(9201, 9211)) and c["R_pi"] == 99 and c["n_subj"] == 52 and c["n_pos"] == 23
    assert c["epochs"] == 400 and c["patience"] == 40 and c["lr"] == 3e-3 and c["mu_a"] == 0.0 and c["zeta"] == 1.0
    assert e.LEVELS["literature"] == dict(rho=0.45, kappa=0.5) and e.LEVELS["generous"] == dict(rho=0.75, kappa=1.2)
    assert (e.D_J, e.C_CORR, e.N_INST, e.K, e.K_T, e.D_M, e.D_X) == (2.0, 0.6, 18, 6, 3, 3, 32)


def test_generator_matches_its_stated_correlations():
    d = e.make_data(9201, "generous", n_subj=20000, n_pos=8800)
    y, h, S = d["y"], d["h"], d["S"]
    r = ns.within_group_corr(h, S, y)  # rows: latent of node j, columns: total of instrument k
    rho, c = e.LEVELS["generous"]["rho"], e.C_CORR
    for j in range(3):
        assert r[j, j] == pytest.approx(rho, abs=0.03)
        for k in range(3):
            if k != j:
                assert r[j, k] == pytest.approx(rho * c, abs=0.03)
        assert np.abs(r[j, 3:]).max() < 0.03  # controls carry no speech signal
    wc = ns.within_group_corr(S[:, :3], S[:, :3], y)
    assert wc[0, 1] == pytest.approx(c, abs=0.03)
    assert np.abs(ns.within_group_corr(S[:, 3:], S[:, :3], y)).max() < 0.03
    assert S[y == 1, :3].mean() - S[y == 0, :3].mean() == pytest.approx(e.D_J, abs=0.08)
    assert S[y == 1, 3:].mean() - S[y == 0, 3:].mean() == pytest.approx(0.5, abs=0.08)
    assert h[y == 1].mean() - h[y == 0].mean() == pytest.approx(e.LEVELS["generous"]["kappa"], abs=0.08)


def test_generator_is_paired_across_levels_and_shaped():
    a, b = e.make_data(9203, "literature"), e.make_data(9203, "generous")
    assert a["X"].shape == (52, 18, 32) and a["M"].shape == (52, 18, 3) and a["S"].shape == (52, 6)
    assert a["y"].sum() == 23 and len(a["y"]) == 52
    np.testing.assert_array_equal(a["y"], b["y"])
    np.testing.assert_array_equal(a["S"], b["S"])  # same underlying normals, only rho and kappa change
    assert not np.allclose(a["M"], b["M"])
    assert not np.allclose(a["M"], e.make_data(9204, "literature")["M"])


def test_markers_follow_the_fixed_routing_and_acoustics_carry_no_node_signal():
    d = e.make_data(9201, "generous", n_subj=4000, n_pos=1800)
    M, h, y = d["M"], d["h"], d["y"]
    for q in (0, 7, 17):  # question q probes target node q // 6
        proj = M[:, q] @ d["gamma"]
        assert np.corrcoef(proj, h[:, q // 6])[0, 1] > 0.6
        other = (q // 6 + 1) % 3
        assert abs(np.corrcoef(proj, h[:, other])[0, 1]) < np.corrcoef(proj, h[:, q // 6])[0, 1]
    acoustic = (d["X"] @ d["v"]).mean(1)
    assert np.corrcoef(acoustic, d["ua"])[0, 1] > 0.9
    assert np.abs(np.corrcoef(acoustic, d["S"][:, :3].T)[0, 1:]).max() < 0.1 and abs(np.corrcoef(acoustic, y)[0, 1]) < 0.1
    resid = d["X"] - d["M"] @ d["G"].T - d["ua"][:, None, None] * d["v"]
    assert resid.std() == pytest.approx(0.5, rel=0.03)


def test_prior_routes_target_nodes_and_leaves_controls_constant():
    R = e.routing_prior()
    assert R.shape == (18, 6)
    np.testing.assert_array_equal(R[:, :3].sum(0), [6, 6, 6])
    assert (R[:, :3].sum(1) == 1).all() and R[0, 0] == 1 and R[17, 2] == 1
    assert (R[:, 3:] == 0.5).all()


def test_the_label_permutation_unit_moves_y_and_the_totals_together():
    d = e.make_data(9201, "generous")
    perms = e.make_perms(52, 9, seed=5)
    np.testing.assert_array_equal(perms[0], np.arange(52))
    assert perms.shape == (10, 52) and all(sorted(p) == list(range(52)) for p in perms)
    assert not np.array_equal(perms[1], perms[2])
    Y, S = e.permute_units(d["y"], d["S"], perms)
    assert Y.shape == (10, 52) and S.shape == (10, 52, 6)
    np.testing.assert_array_equal(Y[0], d["y"])
    np.testing.assert_array_equal(S[0], d["S"])
    for r in range(1, 10):
        for b in range(52):  # the (y, s) pair of the donor, never a mixture
            donor = int(np.flatnonzero((d["S"] == S[r, b]).all(1))[0])
            assert donor == perms[r, b] and Y[r, b] == d["y"][donor]


def _tiny(seed=9201, P=3, **over):
    cfg = dict(e.SMOKE_CFG, **over)
    d = e.make_data(seed, "generous", cfg["n_subj"], cfg["n_pos"])
    perms = e.make_perms(len(d["y"]), P - 1, seed=seed)
    Y, S = e.permute_units(d["y"], d["S"], perms)
    return cfg, d, Y, S, e.outer_folds(d["y"], seed)


@pytest.mark.parametrize("arm", ["full", "mk"])
def test_batched_null_member_zero_equals_the_unbatched_observed_run(arm):
    cfg, d, Y, S, folds = _tiny(patience=99)  # no early stop: member 0 cannot train past its own patience
    R = e.routing_prior() if arm == "full" else None
    batch = e.neural_oof(arm, d, Y, S, folds, cfg, R)
    alone = e.neural_oof(arm, d, Y[:1], S[:1], folds, cfg, R)
    np.testing.assert_allclose(batch["score"][0], alone["score"][0], atol=1e-7)
    np.testing.assert_allclose(batch["pred"], alone["pred"], atol=1e-7)
    assert batch["score"].shape == (3, 16) and not np.allclose(batch["score"][0], batch["score"][1])


def test_oof_totals_come_back_in_original_units_and_parts_add_up():
    cfg, d, Y, S, folds = _tiny(P=2)
    o = e.neural_oof("full", d, Y, S, folds, cfg, e.routing_prior())
    assert o["pred"].shape == (16, 6) and o["Sm"].shape == (16, 6) and o["Sa"].shape == (16, 6)
    assert np.abs(o["Sm"] + o["Sa"]).max() > 0
    assert np.isfinite(o["pred"]).all() and ((o["score"] >= 0) & (o["score"] <= 1)).all()
    mk = e.neural_oof("mk", d, Y, S, folds, cfg)
    assert np.abs(mk["Sa"]).max() == 0.0


def test_single_class_training_set_gets_a_constant_score_and_is_counted():
    S = np.random.default_rng(0).standard_normal((2, 8, 3))
    y_ok, y_bad = np.array([0, 1, 0, 1, 1, 0, 1, 0]), np.zeros(8, int)
    score, n_bad = e.head_scores(np.stack([S[0], S[1]]), np.stack([y_ok, y_bad]), np.stack([S[0], S[1]]), zeta=1.0)
    assert n_bad == 1 and (score[1] == 0.5).all()
    assert not np.allclose(score[0], 0.5) and ((score[0] > 0) & (score[0] < 1)).all()


def test_oracle_beats_chance_on_a_strong_signal_fixture():
    d = e.make_data(9206, "generous")  # a seed whose latents separate the groups strongly (mean-h AUROC 0.94)
    y = d["y"]
    perms = e.make_perms(52, 19, seed=1)
    Y, S = e.permute_units(y, d["S"], perms)
    o = e.oracle_oof(d, Y, S, e.outer_folds(y, 9206), e.SMOKE_CFG)
    a = e.auroc(o["score"], y)
    assert a[0] > 0.85 and a[0] > a[1:].max()
    assert abs(a[1:].mean() - 0.5) < 0.1  # the permuted members sit at chance
    assert o["pred"].shape == (52, 3)
    r = ns.within_group_corr(o["pred"], d["S"][:, :3], y)
    assert np.diag(r).min() > 0.3  # the oracle recovers its own node total within groups


def test_auroc_known_answers_and_bootstrap_shape():
    y = np.array([0, 0, 1, 1])
    assert e.auroc(np.array([0.1, 0.2, 0.8, 0.9]), y) == 1.0
    assert e.auroc(np.array([0.9, 0.8, 0.2, 0.1]), y) == 0.0
    assert e.auroc(np.array([0.5, 0.5, 0.5, 0.5]), y) == 0.5
    np.testing.assert_allclose(e.auroc(np.array([[0.1, 0.2, 0.8, 0.9], [0.4, 0.9, 0.2, 0.8]]), y), [1.0, 0.25])


def test_ec91_rule_uses_the_95th_smallest_null_and_the_bootstrap_lower_bound():
    null = np.linspace(0.30, 0.70, 99)  # 95th smallest is index 94
    y = np.array([0] * 8 + [1] * 8)
    idx = ns.stratified_bootstrap_indices(y, 200, np.random.default_rng(0))
    strong = np.r_[np.linspace(0.0, 0.4, 8), np.linspace(0.6, 1.0, 8)]  # AUROC 1
    noise = np.random.default_rng(1).random((99, 16))
    s = e.summarize_scores(np.vstack([strong, noise]), y, idx, R_pi=99)
    assert s["auroc"] == 1.0 and s["lower"] == 1.0 and s["q95"] < 1.0
    assert s["q95"] == pytest.approx(np.sort(e.auroc(noise, y))[94])
    assert s["ec91"] is True and s["p"] == pytest.approx(0.01)
    assert e.q95_of(null) == pytest.approx(null[94])
    weak = e.summarize_scores(np.tile(noise[0], (100, 1)), y, idx, R_pi=99)
    assert weak["ec91"] is False and weak["p"] == 1.0


def test_each_null_member_is_scored_against_its_own_permuted_labels():
    """Experiments v13, Ojala & Garriga (2010): member r's AUROC uses member r's labels; member 0 stays observed."""
    y = np.array([0] * 8 + [1] * 8)
    Y = e.permute_units(y, np.zeros((16, 1)), e.make_perms(16, 99, 9201))[0]
    idx = ns.stratified_bootstrap_indices(y, 200, np.random.default_rng(0))
    s = e.summarize_scores(Y.astype(float), Y, idx, R_pi=99)  # every member's scores equal its own labels
    assert s["null"] == [1.0] * 99 and s["auroc"] == 1.0 and s["lower"] == 1.0
    assert s["p"] == 1.0 and s["ec91"] is False


def test_run_unit_hands_the_permuted_label_sets_to_the_null(monkeypatch):
    cfg = dict(e.SMOKE_CFG)
    seen = []

    class Stop(Exception):
        pass

    def spy(scores, labels, idx, R_pi=None):
        seen.append(np.asarray(labels))
        raise Stop

    P, M = cfg["R_pi"] + 1, cfg["n_subj"]
    monkeypatch.setattr(e, "_fit_arms", lambda D, Y, S, folds, c: ({k: dict(score=np.zeros((P, M)))
                                                                   for k in ("full", "mk", "oracle", "perm")}, {}))
    monkeypatch.setattr(e, "summarize_scores", spy)
    with pytest.raises(Stop):
        e.run_unit("generous", 9201, cfg)
    y = e.make_data(9201, "generous", M, cfg["n_pos"])["y"]
    assert seen[0].shape == (P, M) and np.array_equal(seen[0][0], y)
    assert np.array_equal(seen[0], e.permute_units(y, np.zeros((M, 1)), e.make_perms(M, cfg["R_pi"], 9201))[0])


def test_holm_over_the_two_arms_needs_the_smaller_p_below_0_025():
    assert e.holm_pair(0.01, 0.04) == (True, True)
    assert e.holm_pair(0.03, 0.04) == (False, False)  # smaller p above 0.025 stops the step-down
    assert e.holm_pair(0.01, 0.06) == (True, False)
    assert e.holm_pair(0.06, 0.01) == (False, True)


def test_decision_rule_on_hand_built_counts():
    ok = dict(oracle_gen=10, full_ha_gen=9, full_h5_gen=8, oracle_lit_h5=9)
    assert e.decide(ok) == dict(valid=True, kill="supported", h5_unattainable=False, complete=True)
    inv = e.decide(dict(ok, oracle_gen=7))
    assert inv["valid"] is False and inv["kill"] == "not evaluated (INVALID)"
    assert e.decide(dict(ok, full_ha_gen=7))["kill"] == "discard"
    assert e.decide(dict(ok, full_h5_gen=7))["kill"] == "discard"
    assert e.decide(dict(ok, oracle_lit_h5=7))["h5_unattainable"] is True
    edge = e.decide(dict(ok, oracle_gen=8, full_ha_gen=8, full_h5_gen=8, oracle_lit_h5=8))
    assert edge["valid"] and edge["kill"] == "supported" and not edge["h5_unattainable"]  # 8 of 10 suffices
    assert e.decide(dict(ok), n=10, finished=9)["complete"] is False
    assert e.decide(dict(oracle_gen=4, full_ha_gen=2, full_h5_gen=2, oracle_lit_h5=2), n=5, thr=4)["valid"] is True


def test_permuted_target_prior_reorders_question_rows_with_one_fixed_permutation():
    R = e.routing_prior()
    Rp, pi = e.permuted_prior(R, seed=2026)
    assert sorted(pi) == list(range(18)) and not np.array_equal(pi, np.arange(18))
    np.testing.assert_array_equal(Rp, R[pi])
    np.testing.assert_array_equal(e.permuted_prior(R, seed=2026)[1], pi)


def test_unit_and_run_resume_skip_finished_units_and_the_report_has_both_tables(tmp_path, monkeypatch):
    calls = []
    real = e.run_unit
    monkeypatch.setattr(e, "run_unit", lambda *a, **k: calls.append(a[:2]) or real(*a, **k))
    js = e.run_e0d(tmp_path, smoke=True, seeds=[9201], levels=["generous", "literature"])
    runs = tmp_path / "e0d_runs_smoke"
    assert sorted(p.name for p in runs.glob("*.json")) == ["generous_9201.json", "literature_9201.json"]
    assert len(list(runs.glob("*.json"))) == 2 and len(calls) == 2
    unit = json.loads((runs / "generous_9201.json").read_text())
    for arm in ("full", "mk", "oracle", "perm"):
        assert arm in unit["arms"]
    f = unit["arms"]["full"]
    assert len(f["null"]) == e.SMOKE_CFG["R_pi"] and f["h5"]["n_meet"] in (0, 1, 2, 3) and "ec91" in f
    assert unit["arms"]["perm"]["p"] is None  # permuted target: descriptive, no null
    mtimes = {p.name: p.stat().st_mtime_ns for p in runs.glob("*.json")}
    e.run_e0d(tmp_path, smoke=True, seeds=[9201], levels=["generous", "literature"])
    assert len(calls) == 2  # the second call ran nothing
    assert {p.name: p.stat().st_mtime_ns for p in runs.glob("*.json")} == mtimes
    md = (tmp_path / "poc_e0d_smoke.md").read_text()
    assert "| Arm and level (E0d) |" in md and "| Decision (E0d) |" in md
    for row in ("Oracle, generous", "Full model, literature", "Markers-only, generous", "Permuted target, literature"):
        assert f"| {row} |" in md
    for row in ("Validity: oracle at the generous level", "Kill rule: full model H-A at the generous level",
                "Kill rule: full model H5 at the generous level", "Attainability of H5 at the literature level"):
        assert f"| {row} |" in md
    assert "SMOKE" in md and js["decision"]["generous"] is not None
    assert (tmp_path / "poc_e0d_smoke.json").exists()


def test_a_missing_data_set_counts_as_a_failure_in_the_aggregate(tmp_path):
    js = e.run_e0d(tmp_path, smoke=True, seeds=[9201], levels=["generous"], aggregate_seeds=[9201, 9202])
    assert js["decision"]["generous"]["finished"] == 1 and js["decision"]["generous"]["n"] == 2
    assert js["decision"]["generous"]["complete"] is False


def test_selector_parser_reads_levels_and_seeds_from_cli_and_env(monkeypatch):
    assert e.parse_selector(["--levels", "generous", "--seeds", "9201,9203"], {}) == dict(
        levels=["generous"], seeds=[9201, 9203], workers=None, smoke=False)
    env = dict(E0D_LEVELS="literature", E0D_SEEDS="9205", E0D_WORKERS="3")
    assert e.parse_selector([], env) == dict(levels=["literature"], seeds=[9205], workers=3, smoke=False)
    assert e.parse_selector(["--smoke"], {})["smoke"] is True


def test_time_one_unit_reports_seconds_and_a_projection(monkeypatch):
    out = e.time_one_unit(cfg=dict(e.SMOKE_CFG), seed=9201)
    assert out["seconds_one_fold"] > 0 and out["torch_threads"] >= 1
    assert out["projected_one_unit_seconds"] == pytest.approx(out["seconds_one_fold"] * 5)
    assert out["projected_20_units_single_process_seconds"] == pytest.approx(out["projected_one_unit_seconds"] * 20)


def test_under_the_runner_run_e0d_writes_the_shard_stamp_the_smoke_verdict_reads(tmp_path, monkeypatch):
    monkeypatch.setenv("FORGE_RUN_MODE", "smoke")
    monkeypatch.chdir(tmp_path)
    e.run_e0d(tmp_path / "out", smoke=True, seeds=[9201], levels=["generous"], aggregate_seeds=[9201])
    stamp = json.loads((tmp_path / "shard.json").read_text(encoding="utf-8"))
    assert stamp["evidence"]["commit"] and stamp["environment"]["device"]["kind"]
    assert stamp["runs"]["smoke"] is True and "decision" in stamp["runs"]
