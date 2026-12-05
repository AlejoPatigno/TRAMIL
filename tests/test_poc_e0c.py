import json

import numpy as np
import pytest

from TRAMIL import poc_e0c as e


def test_full_config_matches_the_registered_protocol():
    c = e.FULL_CFG
    assert c["seeds"] == [9101, 9102, 9103, 9104, 9105]
    assert c["grid"] == [0.0, 0.01, 0.1, 1.0, 10.0]
    assert c["n"] == (52, 52, 200) and e.N_INST == 18 and e.K == 3 and e.D_M == 3 and e.D_X == 32


def test_generator_is_deterministic_per_seed_and_shaped():
    a, b, c = e.make_data(9101, (6, 4, 5)), e.make_data(9101, (6, 4, 5)), e.make_data(9102, (6, 4, 5))
    for split, n in zip(("train", "val", "test"), (6, 4, 5)):
        assert a[split]["X"].shape == (n, 18, 32) and a[split]["M"].shape == (n, 18, 3) and a[split]["S"].shape == (n, 3)
        np.testing.assert_array_equal(a[split]["X"], b[split]["X"])
    assert not np.allclose(a["train"]["X"], c["train"]["X"])


def test_planted_structure_G_unit_columns_v_orthogonal_and_known_shares():
    d = e.make_data(9101, (4, 4, 4))
    G, v = d["G"], d["v"]
    np.testing.assert_allclose(np.linalg.norm(G, axis=0), 1.0, atol=1e-12)
    assert np.linalg.norm(v) == pytest.approx(1.0)
    assert np.abs(G.T @ v).max() < 1e-12
    np.testing.assert_allclose(d["eta_true"], [0.2, 0.5, 0.8], atol=1e-12)
    np.testing.assert_allclose(d["a"] ** 2 / (d["a"] ** 2 + d["c"] ** 2), d["eta_true"], atol=1e-12)


def test_eta_true_is_the_between_subject_variance_share_of_the_noise_free_target():
    d = e.make_data(9101, (20000, 4, 4))["train"]
    clean = d["S"] - d["xi"]
    share = (np.array([np.cov(clean[:, j], d["um"])[0, 1] for j in range(3)]) ** 2) / np.var(clean, axis=0, ddof=1)
    np.testing.assert_allclose(share, [0.2, 0.5, 0.8], atol=0.03)
    assert d["xi"].std() == pytest.approx(e.XI_SD, rel=0.05)


def test_markers_and_acoustics_follow_the_stated_model():
    d = e.make_data(9101, (3000, 4, 4))
    t = d["train"]
    # markers carry u^m along gamma with unit noise; acoustics carry u^a along v (not in col(G)) plus a copy of m
    proj = (t["M"] @ d["gamma"]).mean(1)
    assert np.corrcoef(proj, t["um"])[0, 1] > 0.9
    acoustic = (t["X"] @ d["v"]).mean(1)
    assert np.corrcoef(acoustic, t["ua"])[0, 1] > 0.9
    resid = t["X"] - t["M"] @ d["G"].T - t["ua"][:, None, None] * d["v"]
    assert resid.std() == pytest.approx(0.5, rel=0.03)


def test_routing_prior_sends_six_questions_to_each_node():
    R = e.routing_prior()
    assert R.shape == (18, 3) and (R.sum(0) == 6).all() and (R.sum(1) == 1).all()


def test_selection_rule_takes_the_smallest_value_meeting_both_conditions():
    grid = [0.0, 0.01, 0.1, 1.0, 10.0]
    err = np.array([[0.30, 0.20, 0.09, 0.05, 0.04]] * 5)
    first = np.array([[1.00, 1.01, 1.03, 1.04, 1.30]] * 5)
    out = e.select_mu_a(grid, err, first)
    assert out["mu_a"] == 0.1 and out["interpretable"]
    first_bad = first.copy()
    first_bad[:, 2:] = [1.2, 1.3, 1.4]  # recovers the shares only by degrading the fit
    out = e.select_mu_a(grid, err, first_bad)
    assert out["mu_a"] == 0.0 and not out["interpretable"]


def test_selection_rule_needs_four_of_five_seeds_and_a_five_percent_budget():
    grid = [0.0, 1.0]
    first = np.array([[1.0, 1.05]] * 5)  # exactly +5% is allowed
    ok = np.array([[0.3, 0.10]] * 4 + [[0.3, 0.50]])  # 4 of 5 seeds at the tolerance (inclusive)
    assert e.select_mu_a(grid, ok, first)["mu_a"] == 1.0
    three = np.array([[0.3, 0.10]] * 3 + [[0.3, 0.50]] * 2)
    assert e.select_mu_a(grid, three, first)["mu_a"] == 0.0
    over = np.array([[1.0, 1.0501]] * 5)
    assert e.select_mu_a(grid, ok, over)["mu_a"] == 0.0


def test_selection_rule_mu_zero_can_win_and_is_interpretable():
    out = e.select_mu_a([0.0, 1.0], np.array([[0.05, 0.05]] * 5), np.array([[1.0, 1.0]] * 5))
    assert out["mu_a"] == 0.0 and out["interpretable"]


def test_grid_batch_member_equals_training_that_value_alone():
    cfg = e.SMOKE_CFG
    d = e.make_data(9101, cfg["n"])
    batched = e.fit_seed(d, cfg, grid=[0.0, 10.0])
    alone = e.fit_seed(d, cfg, grid=[10.0])
    np.testing.assert_allclose(batched["eta_m"][1], alone["eta_m"][0], atol=1e-8)
    assert batched["first_term"][1] == pytest.approx(alone["first_term"][0], abs=1e-10)
    assert not np.allclose(batched["eta_m"][0], batched["eta_m"][1])


def test_smoke_run_writes_json_and_markdown(tmp_path):
    js = e.run_e0c(tmp_path, smoke=True)
    data = json.loads((tmp_path / "poc_e0c.json").read_text(encoding="utf-8"))
    assert (tmp_path / "poc_e0c.md").read_text(encoding="utf-8").startswith("# PoC E0c")
    cfg = e.SMOKE_CFG
    assert data["smoke"] is True and data["settings"]["seeds"] == cfg["seeds"]
    assert len(data["per_seed"]) == len(cfg["seeds"])
    ps = data["per_seed"][str(cfg["seeds"][0])]
    assert np.shape(ps["eta_m"]) == (len(cfg["grid"]), 3) and len(ps["share_error"]) == len(cfg["grid"])
    assert data["selection"]["mu_a"] in cfg["grid"] and js["selection"]["mu_a"] == data["selection"]["mu_a"]
    assert set(data["selection"]) >= {"mu_a", "interpretable", "verdict", "mean", "range"}
    assert all(np.isfinite(ps["first_term"]))


def test_time_one_fit_reports_seconds_and_a_projection():
    t = e.time_one_fit(cfg=e.SMOKE_CFG)
    assert t["seconds_single"] > 0 and t["seconds_batched_grid"] > 0 and t["epochs_single"] >= 1
    assert t["projected_full_seconds"] > 0 and t["epochs_batched_grid"] >= 1
