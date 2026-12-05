# PoC E0c: marker-residual penalty mu_a on synthetic bags

**Pre-registered synthetic check; no MODMA or E-DAIC file is read.**

Readings of the pre-registered E0c spec (v12), fixed before any E0c run:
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
  reported as not interpretable.

## Per seed (held-out bags)

| Seed | mu_a | eta^m (3 nodes) | eta^a | Share error | Held-out first term | Best epoch |
|---|---|---|---|---|---|---|
| 9101 | 0 | 0.133, 0.179, 0.510 | 0.867, 0.821, 0.490 | 0.226 | 0.4046 | 6 |
| 9101 | 0.01 | 0.135, 0.181, 0.513 | 0.865, 0.819, 0.487 | 0.224 | 0.4047 | 6 |
| 9101 | 0.1 | 0.152, 0.200, 0.538 | 0.848, 0.800, 0.462 | 0.204 | 0.4080 | 6 |
| 9101 | 1 | 0.348, 0.354, 0.705 | 0.652, 0.646, 0.295 | 0.129 | 0.5195 | 5 |
| 9101 | 10 | 0.939, 0.918, 0.976 | 0.061, 0.082, 0.024 | 0.444 | 0.7502 | 15 |
| 9102 | 0 | 0.278, -0.256, 0.779 | 0.722, 1.256, 0.221 | 0.285 | 0.5245 | 8 |
| 9102 | 0.01 | 0.283, -0.258, 0.782 | 0.717, 1.258, 0.218 | 0.286 | 0.5262 | 8 |
| 9102 | 0.1 | 0.332, -0.265, 0.803 | 0.668, 1.265, 0.197 | 0.300 | 0.5447 | 8 |
| 9102 | 1 | 0.699, -0.182, 0.910 | 0.301, 1.182, 0.090 | 0.430 | 0.7509 | 8 |
| 9102 | 10 | 0.987, 0.960, 0.991 | 0.013, 0.040, 0.009 | 0.479 | 1.0124 | 28 |
| 9103 | 0 | 0.152, 0.080, 0.703 | 0.848, 0.920, 0.297 | 0.188 | 0.3141 | 11 |
| 9103 | 0.01 | 0.157, 0.084, 0.707 | 0.843, 0.916, 0.293 | 0.184 | 0.3144 | 11 |
| 9103 | 0.1 | 0.181, 0.116, 0.698 | 0.819, 0.884, 0.302 | 0.169 | 0.3150 | 8 |
| 9103 | 1 | 0.392, 0.260, 0.837 | 0.608, 0.740, 0.163 | 0.156 | 0.3968 | 6 |
| 9103 | 10 | 0.931, 0.967, 0.979 | 0.069, 0.033, 0.021 | 0.459 | 0.5380 | 19 |
| 9104 | 0 | -0.164, 0.461, -0.376 | 1.164, 0.539, 1.376 | 0.526 | 0.3510 | 11 |
| 9104 | 0.01 | -0.158, 0.465, -0.372 | 1.158, 0.535, 1.372 | 0.522 | 0.3523 | 11 |
| 9104 | 0.1 | -0.099, 0.514, -0.328 | 1.099, 0.486, 1.328 | 0.480 | 0.3677 | 11 |
| 9104 | 1 | 0.209, 0.692, 0.252 | 0.791, 0.308, 0.748 | 0.250 | 0.5301 | 6 |
| 9104 | 10 | 0.963, 1.002, 1.007 | 0.037, -0.002, -0.007 | 0.491 | 0.7667 | 17 |
| 9105 | 0 | -0.280, 0.457, -0.727 | 1.280, 0.543, 1.727 | 0.683 | 0.5218 | 9 |
| 9105 | 0.01 | -0.278, 0.460, -0.731 | 1.278, 0.540, 1.731 | 0.683 | 0.5238 | 9 |
| 9105 | 0.1 | -0.224, 0.470, -0.681 | 1.224, 0.530, 1.681 | 0.645 | 0.5195 | 11 |
| 9105 | 1 | 0.123, 0.716, -0.109 | 0.877, 0.284, 1.109 | 0.401 | 0.8884 | 15 |
| 9105 | 10 | 0.977, 0.971, 1.016 | 0.023, 0.029, -0.016 | 0.488 | 1.3708 | 34 |

## Grid summary (mean and range over seeds)

| mu_a | Share error mean | Share error range | Seeds within 0.10 | Held-out first term mean | Ratio to mu_a = 0 | Meets both |
|---|---|---|---|---|---|---|
| 0 | 0.382 | [0.188, 0.683] | 0/5 | 0.4232 | 1.000 | no |
| 0.01 | 0.380 | [0.184, 0.683] | 0/5 | 0.4243 | 1.003 | no |
| 0.1 | 0.360 | [0.169, 0.645] | 0/5 | 0.4310 | 1.018 | no |
| 1 | 0.273 | [0.129, 0.430] | 0/5 | 0.6171 | 1.458 | no |
| 10 | 0.472 | [0.444, 0.491] | 0/5 | 0.8876 | 2.097 | no |

**Selected mu_a = 0**; interpretable shares: False; verdict: not supported (mu_a = 0, shares of E2 not interpretable).
