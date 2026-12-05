import numpy as np
import pytest
import torch

from TRAMIL import marker_residual as mr

K, DM, DIN, N = 3, 3, 8, 6


def _data(B=12, seed=0, k=K):
    g = np.random.default_rng(seed)
    um, ua = g.standard_normal(B), g.standard_normal(B)
    gam = np.array([1.0, 0.5, -0.5])
    M = um[:, None, None] * gam + g.standard_normal((B, N, DM))
    X = np.concatenate([M @ g.standard_normal((DM, 4)) * 0.5 + 0.3 * g.standard_normal((B, N, 4)),
                        ua[:, None, None] + 0.3 * g.standard_normal((B, N, DIN - 4))], axis=2)
    S = np.stack([0.7 * um + 0.7 * ua + 0.3 * g.standard_normal(B) for _ in range(k)], axis=1)
    R = np.zeros((N, k))
    R[np.arange(N), np.arange(N) % k] = 1.0
    t = lambda a: torch.as_tensor(a, dtype=torch.float64)  # noqa: E731
    return t(X), t(M), t(R), t(S)


def _numpy_reference(model, X, M, R):
    """Ec. 120 with the Ec. 20 attention, recomputed from the raw parameters member by member."""
    p = {k: v.detach().numpy() for k, v in model.named_parameters()}
    out = []
    for m in range(p["c"].shape[0]):
        H = np.maximum(X.numpy() @ p["Wx"][m] + p["bx"][m], 0.0)
        D = np.tanh(H @ p["Wv"][m] + p["bv"][m]) @ p["Wo"][m]
        lam = np.log1p(np.exp(p["rho"][m]))
        L = D + lam / 0.10 * R.numpy()
        A = np.exp(L - L.max(1, keepdims=True))
        A /= A.sum(1, keepdims=True)
        Sm = np.einsum("bnk,bnd,kd->bk", A, M.numpy(), p["chi"][m])
        Sa = np.einsum("bnk,bnh,kh->bk", A, H, p["w"][m])
        out.append((p["c"][m] + Sm + Sa, Sm, Sa))
    return out


def test_decomposition_is_exact():
    X, M, R, S = _data()
    model = mr.MarkerResidual(K, DM, DIN, P=2, seed=3)
    mr.fit(model, X, M, R, S, mu_a=0.0, epochs=5, lr=1e-2)  # move off the zero-correction init
    with torch.no_grad():
        parts = model.parts(X, M, R)
    ref = _numpy_reference(model, X, M, R)
    for m in range(2):
        s_ref, sm_ref, sa_ref = ref[m]
        np.testing.assert_allclose(parts["s"][m].numpy(), s_ref, atol=1e-9)
        np.testing.assert_allclose(parts["Sm"][m].numpy(), sm_ref, atol=1e-9)
        np.testing.assert_allclose(parts["Sa"][m].numpy(), sa_ref, atol=1e-9)
    contrib = model.marker_contributions(X, M, R)  # (P, B, N, K, d_m)
    np.testing.assert_allclose(contrib.sum(dim=(2, 4)).detach().numpy(), parts["Sm"].numpy(), atol=1e-9)
    np.testing.assert_allclose(parts["s"].numpy(),
                               (model.c[:, None, :] + parts["Sm"] + parts["Sa"]).detach().numpy(), atol=1e-12)


def test_shares_sum_to_one():
    g = np.random.default_rng(1)
    Sm, Sa = g.standard_normal((4, 30, K)), 0.5 * g.standard_normal((4, 30, K))
    em, ea = mr.explained_shares(Sm, Sa)
    np.testing.assert_allclose((em + ea).numpy(), np.ones((4, K)), atol=1e-12)
    em0, ea0 = mr.explained_shares(Sm, np.zeros_like(Sa))
    np.testing.assert_allclose(em0.numpy(), np.ones((4, K)), atol=1e-12)
    # perfectly anti-correlated parts push a share outside [0, 1], reported as computed
    em1, _ = mr.explained_shares(Sm[:1], -0.5 * Sm[:1])
    assert float(em1.min()) == pytest.approx(2.0)


@pytest.mark.parametrize("k,dm", [(3, 3), (6, 3), (2, 4)])
def test_markers_only_parameter_count_is_K_2dm_plus_1(k, dm):
    model = mr.MarkersOnly(k, dm, P=3)
    assert sum(p.numel() for p in model.parameters()) == 3 * k * (2 * dm + 1)
    assert mr.n_params(model) == k * (2 * dm + 1)


def test_batched_label_sets_are_independent():
    X, M, R, S = _data(B=16)
    Xv, Mv, _, Sv = _data(B=10, seed=5)
    g = np.random.default_rng(2)
    others = [torch.as_tensor(g.standard_normal(S.shape)) for _ in range(2)]
    others_v = [torch.as_tensor(g.standard_normal(Sv.shape)) for _ in range(2)]
    kw = dict(mu_a=0.1, epochs=12, patience=4, lr=1e-2, seed=7)

    def run(targets, vtargets):
        model = mr.MarkerResidual(K, DM, DIN, P=len(targets), seed=7)
        mr.fit(model, X, M, R, torch.stack(targets), val=dict(X=Xv, M=Mv, S=torch.stack(vtargets)), **kw)
        return model

    a = run([others[0], S, others[1]], [others_v[0], Sv, others_v[1]])
    b = run([others[1], S, others[0]], [others_v[1], Sv, others_v[0]])  # other members' targets changed
    alone = run([S], [Sv])
    with torch.no_grad():
        pa, pb, p1 = (m.parts(Xv, Mv, R)["s"] for m in (a, b, alone))
    np.testing.assert_allclose(pa[1].numpy(), pb[1].numpy(), atol=1e-9)
    np.testing.assert_allclose(pa[1].numpy(), p1[0].numpy(), atol=1e-9)
    assert a.history["best_epoch"][1] == alone.history["best_epoch"][0]
    assert not np.allclose(pa[0].numpy(), pa[2].numpy())  # the members really differ


def test_early_stopping_restores_each_members_own_best_epoch():
    X, M, R, S = _data(B=16)
    Xv, Mv, _, Sv = _data(B=10, seed=5)
    g = np.random.default_rng(4)
    St = torch.stack([S, torch.as_tensor(g.standard_normal(S.shape))])
    Svt = torch.stack([Sv, torch.as_tensor(g.standard_normal(Sv.shape))])
    model = mr.MarkerResidual(K, DM, DIN, P=2, seed=1)
    mr.fit(model, X, M, R, St, val=dict(X=Xv, M=Mv, S=Svt), epochs=30, patience=3, lr=3e-2)
    h = model.history
    restored = mr.first_term(model, Xv, Mv, R, Svt).detach().numpy()
    np.testing.assert_allclose(restored, h["val"].min(axis=0), atol=1e-9)
    assert (h["best_epoch"] == h["val"].argmin(axis=0) + 1).all()
    assert h["best_epoch"][0] != h["best_epoch"][1] or h["val"].shape[0] < 30


def test_residual_penalty_shrinks_acoustic_part():
    X, M, R, S = _data(B=24)
    var_sa = {}
    for mu in (0.0, 100.0):
        model = mr.MarkerResidual(K, DM, DIN, P=1, seed=2)
        mr.fit(model, X, M, R, S, mu_a=mu, epochs=60, lr=1e-2)
        with torch.no_grad():
            var_sa[mu] = float(model.parts(X, M, R)["Sa"].var(dim=1).mean())
    assert var_sa[0.0] > 1e-3  # the acoustic part is actually used without the penalty
    assert var_sa[100.0] < 0.05 * var_sa[0.0]


@pytest.mark.parametrize("kind", ["full", "markers"])
def test_permutation_invariance_of_instances(kind):
    X, M, R, _ = _data(B=5)
    model = mr.MarkerResidual(K, DM, DIN, P=2, seed=4) if kind == "full" else mr.MarkersOnly(K, DM, P=2, seed=4)
    with torch.no_grad():  # random non-trivial parameters, then compare a joint permutation of X, M and R
        for p in model.parameters():
            p.add_(0.3 * torch.randn_like(p))
        perm = torch.randperm(N)
        a = model.parts(X, M, R)["s"]
        b = model.parts(X[:, perm], M[:, perm], R[perm])["s"]
    assert not torch.allclose(a, torch.zeros_like(a))
    np.testing.assert_allclose(a.numpy(), b.numpy(), atol=1e-10)


def test_marker_scaler_uses_training_instances_and_keeps_constants():
    g = np.random.default_rng(0)
    tr = [g.normal(5.0, 2.0, (N, DM)) for _ in range(20)]
    for b in tr:
        b[:, 2] = 7.0  # constant component
    mu, s = mr.fit_scaler(tr)
    z = np.concatenate([mr.apply_scaler(b, mu, s) for b in tr])
    np.testing.assert_allclose(z[:, :2].mean(0), 0.0, atol=1e-6)
    np.testing.assert_allclose(z[:, :2].std(0), 1.0, atol=1e-6)
    assert s[2] == 1.0 and np.allclose(z[:, 2], 0.0)
    te = g.normal(50.0, 2.0, (N, DM))  # a test bag is shifted with the training statistics, not its own
    assert mr.apply_scaler(te, mu, s)[:, 0].mean() > 10


def test_logistic_head_penalizes_theta_but_not_the_intercept():
    g = np.random.default_rng(0)
    y = (g.random(60) < 0.25).astype(float)
    S = g.standard_normal((60, 3)) + y[:, None]
    t0, th = mr.fit_logistic_head(S, y, zeta=1e8)
    assert np.abs(th).max() < 1e-6
    assert t0 == pytest.approx(np.log(y.mean() / (1 - y.mean())), abs=1e-4)
    t0b, thb = mr.fit_logistic_head(S, y, zeta=1.0)
    assert (thb > 0).all()
    p = mr.head_proba(S, t0b, thb)
    assert p[y == 1].mean() > p[y == 0].mean()
    grad = lambda t0, th: np.r_[np.sum(mr.head_proba(S, t0, th) - y),  # noqa: E731
                                S.T @ (mr.head_proba(S, t0, th) - y) + 1.0 * th]
    np.testing.assert_allclose(grad(t0b, thb), 0.0, atol=1e-3)  # stationary point of Ec. 124


def test_stop_at_restores_each_member_at_its_own_fixed_epoch():
    X, M, R, S = _data(B=16)
    g = np.random.default_rng(3)
    St = torch.stack([S, torch.as_tensor(g.standard_normal(S.shape))])
    kw = dict(lr=1e-2, seed=5)
    both = mr.MarkerResidual(K, DM, DIN, P=2, seed=5)
    mr.fit(both, X, M, R, St, stop_at=[3, 6], epochs=99, **kw)
    for p, e in ((0, 3), (1, 6)):
        alone = mr.MarkerResidual(K, DM, DIN, P=1, seed=5)
        mr.fit(alone, X, M, R, St[p:p + 1], epochs=e, **kw)
        with torch.no_grad():
            a, b = both.parts(X, M, R)["s"][p], alone.parts(X, M, R)["s"][0]
        np.testing.assert_allclose(a.numpy(), b.numpy(), atol=1e-9)
