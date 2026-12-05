import numpy as np
import pytest

from TRAMIL import node_stats as ns


def test_permutation_p_counts_ties_and_adds_one():
    assert ns.permutation_p(0.8, [0.9, 0.1, 0.8, 0.5]) == pytest.approx(3 / 5)  # 0.9 and the tie 0.8
    assert ns.permutation_p(0.99, np.linspace(0, 0.9, 99)) == pytest.approx(0.01)  # smallest attainable at R=99
    assert ns.permutation_p(0.0, np.ones(99)) == pytest.approx(1.0)


def test_pooled_within_group_corr_known_answer():
    y = np.array([0, 0, 1, 1])
    s_hat = np.array([[1.0], [3.0], [2.0], [6.0]]) + 100.0 * y[:, None]  # group offsets must not matter
    s = np.array([[0.0], [1.0], [5.0], [3.0]])
    # centered: hat (-1, 1, -2, 2), s (-.5, .5, 1, -1) -> num = -3, den = sqrt(10 * 2.5) = 5
    assert ns.within_group_corr(s_hat, s, y)[0, 0] == pytest.approx(-0.6)


def test_corr_matrix_rows_are_predicted_and_columns_true():
    g = np.random.default_rng(0)
    y = np.repeat([0, 1], 20)
    s = g.standard_normal((40, 3))
    s_hat = np.c_[s[:, 1], s[:, 0], g.standard_normal(40)]  # predicted 0 copies true 1, predicted 1 copies true 0
    r = ns.within_group_corr(s_hat, s, y)
    assert r.shape == (3, 3)
    assert r[0, 1] > 0.99 and r[1, 0] > 0.99 and abs(r[0, 0]) < 0.9


@pytest.mark.parametrize("r,alpha", [(0.55, 0.05 / 3), (0.53, 0.05 / 2), (0.50, 0.05)])
def test_stated_m52_thresholds_bring_the_bound_to_0_3(r, alpha):
    assert ns.fisher_lower(r, 52, alpha) == pytest.approx(0.3, abs=0.01)


def test_fisher_lower_uses_m_minus_4_and_shrinks_with_alpha():
    assert ns.fisher_lower(0.6, 52, 0.05) == pytest.approx(
        np.tanh(np.arctanh(0.6) - 1.6448536269514722 / np.sqrt(48)))
    assert ns.fisher_lower(0.6, 52, 0.05 / 3) < ns.fisher_lower(0.6, 52, 0.05) < 0.6
    assert ns.fisher_lower(0.6, 200, 0.05) > ns.fisher_lower(0.6, 52, 0.05)


def test_one_sided_p_is_half_at_the_null_and_agrees_with_the_bound():
    assert ns.fisher_p_greater(0.3, 52) == pytest.approx(0.5)
    for r in (0.35, 0.45, 0.55, 0.7):
        for a in (0.05 / 3, 0.025, 0.05):
            assert (ns.fisher_p_greater(r, 52) < a) == (ns.fisher_lower(r, 52, a) > 0.3)


def test_holm_levels_follow_the_order_of_the_one_sided_p_values():
    lv = ns.holm_levels([0.04, 0.001, 0.2], 0.05)
    np.testing.assert_allclose(lv, [0.05 / 2, 0.05 / 3, 0.05])


def test_stratified_bootstrap_preserves_group_sizes():
    y = np.r_[np.zeros(29), np.ones(23)].astype(int)
    idx = ns.stratified_bootstrap_indices(y, 50, np.random.default_rng(1))
    assert idx.shape == (50, 52)
    assert (y[idx].sum(1) == 23).all()
    assert len(np.unique(idx[0])) < 52  # resampling with replacement


def _planted(M, noise, seed=0):
    g = np.random.default_rng(seed)
    y = np.r_[np.zeros(M // 2), np.ones(M - M // 2)].astype(int)
    s = g.standard_normal((M, 3)) + 2.0 * y[:, None]
    s_hat = s + noise * g.standard_normal((M, 3))
    return s_hat, s, y


def test_node_criterion_met_when_predictions_track_their_own_instrument():
    s_hat, s, y = _planted(200, 0.5)
    out = ns.node_criterion(s_hat, s, y, nodes=[0, 1, 2], B=499, rng=np.random.default_rng(0))
    assert all(o["meets"] for o in out)
    assert all(o["r"] >= 0.5 and o["lower"] >= 0.3 and o["gap_q"] > 0 for o in out)
    assert sorted(o["level"] for o in out) == pytest.approx([0.05 / 3, 0.05 / 2, 0.05])


def test_node_criterion_fails_on_noise_and_on_a_shared_signal():
    g = np.random.default_rng(3)
    s_hat, s, y = _planted(52, 0.0)
    noise = ns.node_criterion(g.standard_normal((52, 3)), s, y, nodes=[0, 1, 2], B=299, rng=g)
    assert not any(o["meets"] for o in noise)
    # every predicted node is the same mixture of the three true totals: r_jj is high but not above r_jk
    # (large M so that sampling differences between the three correlations vanish)
    _, s, y = _planted(3000, 0.0)
    shared = np.repeat(s.mean(1, keepdims=True), 3, axis=1)
    out = ns.node_criterion(shared, s, y, nodes=[0, 1, 2], B=199, rng=g)
    assert all(o["r"] > 0.5 for o in out) and not any(o["meets"] for o in out)
    assert all(o["gap_q"] < 0.1 for o in out)


def test_descriptive_tier_has_positive_bound_without_meeting_the_criterion():
    s_hat, s, y = _planted(52, 1.6, seed=5)
    out = ns.node_criterion(s_hat, s, y, nodes=[0, 1, 2], B=299, rng=np.random.default_rng(0))
    assert any(o["lower"] > 0 and not o["meets"] for o in out)
    assert all(o["descriptive"] == (o["lower"] > 0 and not o["meets"]) for o in out)


def test_shared_bootstrap_indices_make_the_criterion_reproducible():
    s_hat, s, y = _planted(52, 0.7)
    idx = ns.stratified_bootstrap_indices(y, 199, np.random.default_rng(9))
    a = ns.node_criterion(s_hat, s, y, nodes=[0, 1, 2], idx=idx)
    b = ns.node_criterion(s_hat, s, y, nodes=[0, 1, 2], idx=idx)
    assert [o["gap_q"] for o in a] == [o["gap_q"] for o in b]


def test_within_group_skill_score_known_answers():
    y_tr = np.array([0, 0, 1, 1])
    s_tr = np.array([[0.0, 1.0], [2.0, 3.0], [10.0, 20.0], [12.0, 22.0]])
    y_te = np.array([0, 1, 1])
    ref = ns.group_reference(s_tr, y_tr, y_te)
    np.testing.assert_allclose(ref, [[1.0, 2.0], [11.0, 21.0], [11.0, 21.0]])
    s = np.array([[0.0, 2.0], [12.0, 20.0], [11.0, 23.0]])
    assert ns.skill_score_within_group(ref, s, ref) == pytest.approx(0.0)
    assert ns.skill_score_within_group(s, s, ref) == pytest.approx(1.0)
    half = s + 0.5 * (ref - s)
    assert ns.skill_score_within_group(half, s, ref) == pytest.approx(0.75)  # 1 - 0.25
    w = np.array([1.0, 1.0, 4.0])  # class weights enter numerator and denominator
    sse = lambda a: float((w[:, None] * (a - s) ** 2).sum())  # noqa: E731
    assert ns.skill_score_within_group(half, s, ref, omega=w) == pytest.approx(1 - sse(half) / sse(ref))
