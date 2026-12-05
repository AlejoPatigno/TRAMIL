"""Marker path plus penalized acoustic residual (Ec. 119-124), K instrument nodes, batched over P label sets.

Ec. 120:  s_hat_bj = c_j + S^m_bj + S^a_bj, both parts read with the Ec. 20 attention computed from the acoustic path
          and the prior R (Ec. 15-18 wiring: H = ReLU(X Wx + bx), D = tanh(H Wv + bv) Wo, L = D + lambda/tau R).
Ec. 121:  first term (class-weighted MSE) + mu_a * weighted mean of (S^a)^2. The mu_R surrogate term is OMITTED here
          (no surrogate in E0c/E0d, i.e. mu_R = 0); the weight decay of AdamW is the shared decay of Section 12.
Ec. 122:  explained_shares. Ec. 123: MarkersOnly. Ec. 124: fit_logistic_head (L2 on theta only, never the intercept).

Batched design: every parameter has a leading dimension P. The P members share the bags, the initialisation (one draw
replicated) and the shuffling order; only the targets (and optionally mu_a and the class weights) differ. The loss is
the sum of the members' losses and AdamW is elementwise, so member p never sees another member's gradient: training
member p in a P-batch equals training it alone. Early stopping and best-epoch restore are tracked per member.
"""
import math

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit
from torch import nn

from TRAMIL import standardize
from TRAMIL.corrector import TAU, fuse

__provenance__ = {
    "revision": "research-concept-residual-semantic-prior-bipartite-mil-r27.md",
    "sections": ["1.2"],
    "equations": [119, 120, 121, 122, 123, 124],
    "invariants": [
        "decomposition_is_exact",
        "shares_sum_to_one",
        "markers_only_parameter_count_is_K_2dm_plus_1",
        "batched_label_sets_are_independent",
        "residual_penalty_shrinks_acoustic_part",
        "permutation_invariance_of_instances",
    ],
}

DTYPE = torch.float64


def _uniform(gen, *shape, fan_in):
    b = 1.0 / math.sqrt(fan_in)
    return (torch.rand(*shape, generator=gen, dtype=DTYPE) * 2 - 1) * b


def _rep(t, P):
    return nn.Parameter(t.expand(P, *t.shape[1:]).clone())


class MarkerResidual(nn.Module):
    """Ec. 120. parts(X (B,N,d_in), M (B,N,d_m), R (N,K) or (B,N,K)) -> dict(s, Sm, Sa, A) with a leading P."""

    def __init__(self, K, d_m, d_in, P=1, seed=0, h=32):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.P, self.K, self.d_m = P, K, d_m
        self.Wx, self.bx = _rep(_uniform(g, 1, d_in, h, fan_in=d_in), P), _rep(_uniform(g, 1, h, fan_in=d_in), P)
        self.Wv, self.bv = _rep(_uniform(g, 1, h, h, fan_in=h), P), _rep(_uniform(g, 1, h, fan_in=h), P)
        self.Wo = _rep(torch.zeros(1, h, K, dtype=DTYPE), P)  # W_o = 0: the attention starts at the prior
        self.rho = _rep(torch.full((1,), math.log(math.e - 1.0), dtype=DTYPE), P)  # lambda_0 = 1
        self.w, self.chi = _rep(_uniform(g, 1, K, h, fan_in=h), P), _rep(_uniform(g, 1, K, d_m, fan_in=d_m), P)
        self.c = _rep(torch.zeros(1, K, dtype=DTYPE), P)

    def _attend(self, X, R):
        H = torch.relu(torch.einsum("bnd,pdh->pbnh", X, self.Wx) + self.bx[:, None, None, :])
        D = torch.einsum("pbnh,phk->pbnk", torch.tanh(torch.einsum("pbnh,phg->pbng", H, self.Wv)
                                                      + self.bv[:, None, None, :]), self.Wo)
        lam = nn.functional.softplus(self.rho)[:, None, None, None]
        return torch.softmax(fuse(D, R, lam), dim=2), H  # Ec. 20: softmax over the instances of each node

    def parts(self, X, M, R):
        A, H = self._attend(X, R)
        Sm = torch.einsum("pbnk,bnd,pkd->pbk", A, M, self.chi)
        Sa = torch.einsum("pbnk,pbnh,pkh->pbk", A, H, self.w)
        return dict(s=self.c[:, None, :] + Sm + Sa, Sm=Sm, Sa=Sa, A=A)

    def marker_contributions(self, X, M, R):
        """A_bij chi_jd m_bid, shape (P, B, N, K, d_m); sums over (i, d) to S^m_bj."""
        A, _ = self._attend(X, R)
        return torch.einsum("pbnk,bnd,pkd->pbnkd", A, M, self.chi)


class MarkersOnly(nn.Module):
    """Ec. 123: its own attention per node from the markers alone, no acoustic input, no prior. K(2 d_m + 1) parameters."""

    def __init__(self, K, d_m, P=1, seed=0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.P, self.K, self.d_m = P, K, d_m
        self.ww, self.chi = _rep(_uniform(g, 1, K, d_m, fan_in=d_m), P), _rep(_uniform(g, 1, K, d_m, fan_in=d_m), P)
        self.c = _rep(torch.zeros(1, K, dtype=DTYPE), P)

    def _attend(self, M):
        return torch.softmax(torch.einsum("bnd,pkd->pbnk", M, self.ww), dim=2)

    def parts(self, X, M, R=None):
        A = self._attend(M)
        Sm = torch.einsum("pbnk,bnd,pkd->pbk", A, M, self.chi)
        return dict(s=self.c[:, None, :] + Sm, Sm=Sm, Sa=torch.zeros_like(Sm), A=A)

    def marker_contributions(self, X, M, R=None):
        return torch.einsum("pbnk,bnd,pkd->pbnkd", self._attend(M), M, self.chi)


def n_params(model):
    """Trainable parameters of ONE member."""
    return sum(p.numel() for p in model.parameters()) // model.P


def fit_scaler(bags):
    """Ec. 119 / Ec. 11: pooled mean and sd over the TRAINING instances; constant components keep scale 1."""
    mu, s = standardize.fit([np.asarray(b) for b in bags])
    return mu.astype(np.float64), s.astype(np.float64)


def apply_scaler(x, mu, s):
    return (np.asarray(x, dtype=np.float64) - mu) / s


def _expand(t, P, nd):
    """Broadcast a (B, ...) tensor to (P, B, ...) when it has no member dimension (nd = rank with it)."""
    t = torch.as_tensor(t, dtype=DTYPE)
    return t.expand(P, *t.shape) if t.dim() == nd - 1 else t


def _first(s_hat, S, omega):
    """First term of Ec. 121 per member: mean_b omega_b mean_j (s_hat - s)^2."""
    return (omega * (s_hat - S).pow(2).mean(-1)).mean(-1)


def first_term(model, X, M, R, S, omega=None):
    P = model.P
    S = _expand(S, P, 3)
    omega = torch.ones(P, S.shape[1], dtype=DTYPE) if omega is None else _expand(omega, P, 2)
    with torch.no_grad():
        return _first(model.parts(X, M, R)["s"], S, omega)


def fit(model, X, M, R, S, *, omega=None, val=None, mu_a=0.0, epochs=80, patience=None, lr=1e-3, wd=1e-4, batch=8,
        seed=0, stop_at=None):
    """Train every member of `model` with Ec. 121 (mu_R = 0). S: (B, K) shared or (P, B, K); omega: (B,) or (P, B);
    mu_a: float or (P,); val: dict(X, M, S[, omega]) selects, per member, the epoch of the lowest validation first
    term (ties to the earliest) and restores it. Sets model.history = dict(val (E, P), best_epoch (P,)) when val is given.
    stop_at: (P,) epochs; without val, member p is restored to its parameters at the end of epoch stop_at[p] (training
    runs to the largest one), which equals training it alone for that many epochs.
    """
    P, B = model.P, M.shape[0]
    stop = None if stop_at is None else torch.as_tensor(stop_at, dtype=torch.long).expand(P)
    if stop is not None:
        epochs = min(epochs, int(stop.max()))
    S = _expand(S, P, 3)
    omega = torch.ones(P, B, dtype=DTYPE) if omega is None else _expand(omega, P, 2)
    mu = torch.as_tensor(mu_a, dtype=DTYPE).expand(P)
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    hist, best_v = [], torch.full((P,), math.inf, dtype=DTYPE)
    best_e = torch.zeros(P, dtype=torch.long)
    best = {k: v.detach().clone() for k, v in model.named_parameters()}
    for ep in range(1, epochs + 1):
        order = torch.randperm(B, generator=gen)
        for st in range(0, B, batch):
            i = order[st:st + batch]
            out = model.parts(None if X is None else X[i], M[i], R)
            loss = _first(out["s"], S[:, i], omega[:, i]) + mu * (omega[:, i] * out["Sa"].pow(2).mean(-1)).mean(-1)
            opt.zero_grad()
            loss.sum().backward()
            opt.step()
        if val is not None:
            v = first_term(model, val["X"], val["M"], R, val["S"], val.get("omega"))
            hist.append(v.numpy().copy())
            up = v < best_v
            best_v = torch.where(up, v, best_v)
            best_e = torch.where(up, torch.full_like(best_e, ep), best_e)
            with torch.no_grad():
                for k, p in model.named_parameters():
                    best[k][up] = p[up]
            if patience is not None and bool((ep - best_e >= patience).all()):
                break
        if stop is not None:
            hit = stop == ep
            with torch.no_grad():
                for k, p in model.named_parameters():
                    best[k][hit] = p[hit]
    if val is not None or stop is not None:
        with torch.no_grad():
            for k, p in model.named_parameters():
                p.copy_(best[k])
    if val is not None:
        model.history = dict(val=np.array(hist), best_epoch=best_e.numpy().copy())
    return model


def explained_shares(Sm, Sa):
    """Ec. 122 over the subject axis of (..., B, K) arrays: (eta_m, eta_a) of shape (..., K); eta_m + eta_a = 1."""
    Sm, Sa = torch.as_tensor(Sm, dtype=DTYPE), torch.as_tensor(Sa, dtype=DTYPE)
    S = Sm + Sa
    cov = lambda a, b: ((a - a.mean(-2, keepdim=True)) * (b - b.mean(-2, keepdim=True))).mean(-2)  # noqa: E731
    var = cov(S, S)
    return cov(Sm, S) / var, cov(Sa, S) / var


def fit_logistic_head(S, y, zeta=1.0):
    """Ec. 124: argmin sum_b NLL + zeta/2 ||theta||^2 over (theta_0, theta); the intercept is not penalized."""
    S, y = np.asarray(S, float), np.asarray(y, float)

    def obj(v):
        z = v[0] + S @ v[1:]
        p = expit(z)
        nll = np.sum(np.logaddexp(0.0, z) - y * z)
        return nll + 0.5 * zeta * v[1:] @ v[1:], np.r_[np.sum(p - y), S.T @ (p - y) + zeta * v[1:]]

    r = minimize(obj, np.zeros(S.shape[1] + 1), jac=True, method="L-BFGS-B", options=dict(maxiter=500, gtol=1e-10))
    return float(r.x[0]), r.x[1:]


def head_proba(S, theta0, theta):
    return expit(theta0 + np.asarray(S, float) @ theta)
