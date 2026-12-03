# PoC E0d: favorable-scenario kill test on synthetic MODMA-shaped bags

**Pre-registered synthetic check; no MODMA or E-DAIC file is read. A decision is read only when every data set has finished.**

Data sets finished: generous 10/10, literature 10/10.

Readings of the pre-registered E0d spec (v12), fixed before any E0d run:
- Generator (per seed and level, paired across levels: the same seed draws the same normals and only rho, kappa change):
  52 subjects (23 with y = 1, order shuffled), 18 questions, K = 6 (nodes 0-2 target, 3-5 negative control). Target totals
  s_bj = 2.0 y + w_bj with w equicorrelated normal (c = 0.6); control totals s_bj = 0.5 y + e_bj, e independent. Speech
  latent h_bj = rho w_bj + kappa y_b + sqrt(1 - rho^2) eps_bj. Question q probes target node q // 6; markers
  m_bq = gamma h_{b, q // 6} + eps (gamma one fixed unit 3-vector, unit noise). Acoustic x_bq = G m_bq + v u^a_b + nu
  with G (32x3, unit columns), v (unit, orthogonal to col(G)), nu ~ N(0, 0.5^2 I) as in E0c and u^a_b ~ N(0, 1) a
  per-subject acoustic signal independent of every node. Seeds 9201-9210; levels: literature (rho 0.45, kappa 0.5),
  generous (rho 0.75, kappa 1.2).
- Prior R of the model: routed target column value 1 else 0 (question q to node q // 6); the three control columns are
  constant 0.5 (operator-approved reading: no routing for the controls).
- Outer split: one 5-fold stratified split on the observed y, seeded by the data-set seed. Inside each outer training
  set, 3 stratified inner folds (seed 7301 + outer fold) serve (i) the per-member epoch selection with the first term of
  Ec. 121 on the inner held-out fold and (ii) the inner out-of-fold totals of the Ec. 124 head (zeta = 1, target nodes
  only, L2 on theta only). The outer model trains on the whole outer training set.
- CHOSEN epoch rule: the outer model of member p trains for the median of that member's 3 inner best epochs (per-member
  stop, marker_residual.fit stop_at). The inner fits stop early with patience 40 (max 400) and restore the best epoch;
  a batched member may keep training past its own patience while another member has not stalled, and its best epoch is
  still restored, which can only find a slightly better epoch than the unbatched run (identical when no early stop).
- Standardization (Ec. 119): targets on the OUTER training subjects (per member, so a permuted member standardizes its
  permuted targets); markers and acoustic inputs on the OUTER training instances. The inner folds reuse these outer-train
  statistics (nothing from the outer test fold enters). Predicted totals are mapped back to original units for H5 and
  the skill score. Class weights omega: balanced from the outer training labels of each member (n / (2 n_class)), 1 for
  every subject when a training set holds one class.
- Optimizer: AdamW lr 3e-3, weight decay 1e-4, batch 8, max 400 epochs, patience 40 (the E0c settings); mu_a = 0 (E0c
  selected mu_a = 0, frozen). Hidden width 32, k_pool is not used (the prior is the fixed routing).
- DECLARED favorable deviation: the E1 inner hyperparameter search is replaced by fixed values. The E1 knobs that do not
  exist in this synthetic model: the PCA dimension k and the marker dropout p_m (there is no PCA stage and no dropout);
  lr, weight decay and mu_a are fixed.
- Permutation null (Ec. 126, R_pi = 99): each permutation reassigns the (y_b, s_b) pair of a donor subject as one unit
  (member 0 is the observed label set). The folds are stratified on the OBSERVED y and are the same for every member;
  member r trains on the donor labels and totals of its training subjects and its pooled out-of-fold AUROC is computed
  against the observed labels of the held-out subjects (the training labels permuted, as v12 states). A permuted member
  whose outer training set holds a single class cannot fit the head: constant score 0.5, counted in guard_single_class
  (it cannot occur at M = 52 because the training set holds 41 of 52 subjects with 23 / 29 per class).
- Ec. 91 per arm: pass iff the one-sided 5% quantile of the pooled out-of-fold AUROC over B = 2000 label-stratified
  subject-bootstrap resamples (the same resamples for every arm and for H5, Ec. 85) exceeds the 95th smallest of the
  99 null AUROCs. p = (1 + #{null >= observed}) / 100 (Ec. 126). H-A and H-B: Holm over {p_full, p_mk} at 0.05 (the
  smaller p against 0.025, the larger against 0.05 only if the smaller passes), each arm also passing Ec. 91.
- Arms: (a) full model, (b) markers-only (Ec. 123), (c) oracle: per target node a closed-form simple linear regression
  of the standardized true total on the planted latent h_bj, fitted on the training subjects, then the Ec. 124 head with
  the same inner / outer construction and its own 99-member null, (d) permuted target (Ec. 125): the full model with the
  rows of R permuted by one fixed-seed pi (seed 2026), observed labels only, descriptive, no null.
- H5 per arm on the out-of-fold predicted totals (M = 52): node_criterion over the 3 target nodes (Ec. 127-128, Holm
  over the 3 nodes, B = 2000 shared resamples); the arm meets H5 when at least 2 of 3 target nodes meet Ec. 128.
  Also reported: the same quantities for the control nodes (model arms), eta^m of Ec. 122 on the pooled out-of-fold
  subjects, the Ec. 129 skill score (balanced class weights of the observed labels), the median within-group r and the
  median Fisher lower bound over the target nodes.
- Decision rule, read once per level after all data sets: validity at the generous level (oracle meets Ec. 91 and H5 in
  at least 8 of 10 data sets, else INVALID); kill rule (full model H-A and H5 in at least 8 of 10, else the r27 idea is
  discarded); literature level: power only, and H5 is flagged unattainable at published effect sizes when the oracle
  meets H5 in fewer than 8 of 10. A data set that does not finish counts as a failure.

## Arms by level

| Arm and level (E0d) | Data sets meeting Ec. 91 | Data sets meeting H-A or H-B under Holm | Data sets meeting H5 on two or more target nodes | Median permutation p | Median within-group r, target nodes | Median lower bound, target nodes | Median marker share |
|---|---|---|---|---|---|---|---|
| Oracle, generous | 7/10 | n/a | 9/10 | 0.010 | 0.733 | 0.585 | n/a |
| Full model, generous | 8/10 | 8/10 | 7/10 | 0.010 | 0.624 | 0.423 | 0.195 |
| Markers-only, generous | 3/10 | 3/10 | 0/10 | 0.015 | 0.668 | 0.495 | 1.000 |
| Permuted target, generous | n/a | n/a | 0/10 | n/a | 0.569 | 0.349 | 0.239 |
| Oracle, literature | 1/10 | n/a | 0/10 | 0.025 | 0.390 | 0.128 | n/a |
| Full model, literature | 2/10 | 2/10 | 0/10 | 0.035 | 0.331 | 0.061 | 0.326 |
| Markers-only, literature | 0/10 | 0/10 | 0/10 | 0.045 | 0.369 | 0.105 | 1.000 |
| Permuted target, literature | n/a | n/a | 0/10 | n/a | 0.292 | 0.027 | 0.331 |

## Decision

| Decision (E0d) | Count | Threshold | Outcome |
|---|---|---|---|
| Validity: oracle at the generous level | 6/10 | 8/10 | INVALID |
| Kill rule: full model H-A at the generous level | 8/10 | 8/10 | not evaluated (INVALID) |
| Kill rule: full model H5 at the generous level | 7/10 | 8/10 | not evaluated (INVALID) |
| Attainability of H5 at the literature level | 0/10 | 8/10 | H5 unattainable at published effect sizes |

**Verdict at the generous level: INVALID**.

## Per data set

| Level | Seed | Arm | AUROC | Lower bound | 95th smallest null | p | Ec. 91 | H5 nodes met | r (3 target nodes) | eta^m |
|---|---|---|---|---|---|---|---|---|---|---|
| generous | 9201 | Oracle | 0.714 | 0.586 | 0.679 | 0.020 | False | 3 | 0.85, 0.68, 0.79 | n/a |
| generous | 9201 | Full model | 0.682 | 0.550 | 0.631 | 0.020 | False | 1 | 0.74, 0.54, 0.68 | -0.10 |
| generous | 9201 | Markers-only | 0.708 | 0.582 | 0.694 | 0.050 | False | 0 | 0.74, 0.72, 0.75 | 1.00 |
| generous | 9201 | Permuted target | 0.724 | n/a | n/a | n/a | n/a | 0 | 0.58, 0.37, 0.58 | -0.03 |
| generous | 9202 | Oracle | 0.817 | 0.709 | 0.709 | 0.010 | False | 3 | 0.65, 0.75, 0.83 | n/a |
| generous | 9202 | Full model | 0.829 | 0.724 | 0.628 | 0.010 | True | 2 | 0.45, 0.62, 0.71 | 0.16 |
| generous | 9202 | Markers-only | 0.771 | 0.652 | 0.726 | 0.020 | False | 0 | 0.54, 0.59, 0.65 | 1.00 |
| generous | 9202 | Permuted target | 0.856 | n/a | n/a | n/a | n/a | 0 | 0.52, 0.47, 0.61 | 0.18 |
| generous | 9203 | Oracle | 0.834 | 0.718 | 0.714 | 0.010 | True | 1 | 0.64, 0.77, 0.68 | n/a |
| generous | 9203 | Full model | 0.897 | 0.814 | 0.721 | 0.010 | True | 2 | 0.59, 0.59, 0.59 | 0.22 |
| generous | 9203 | Markers-only | 0.871 | 0.778 | 0.841 | 0.020 | False | 0 | 0.68, 0.67, 0.71 | 1.00 |
| generous | 9203 | Permuted target | 0.892 | n/a | n/a | n/a | n/a | 0 | 0.57, 0.65, 0.54 | 0.26 |
| generous | 9204 | Oracle | 0.837 | 0.742 | 0.703 | 0.010 | True | 3 | 0.67, 0.84, 0.76 | n/a |
| generous | 9204 | Full model | 0.795 | 0.691 | 0.756 | 0.040 | False | 3 | 0.54, 0.75, 0.66 | 0.60 |
| generous | 9204 | Markers-only | 0.804 | 0.696 | 0.801 | 0.050 | False | 0 | 0.65, 0.56, 0.63 | 1.00 |
| generous | 9204 | Permuted target | 0.747 | n/a | n/a | n/a | n/a | 0 | 0.57, 0.56, 0.60 | 0.54 |
| generous | 9205 | Oracle | 0.850 | 0.756 | 0.699 | 0.010 | True | 2 | 0.64, 0.65, 0.62 | n/a |
| generous | 9205 | Full model | 0.825 | 0.724 | 0.685 | 0.010 | True | 0 | 0.57, 0.47, 0.59 | 0.43 |
| generous | 9205 | Markers-only | 0.858 | 0.763 | 0.756 | 0.010 | True | 0 | 0.53, 0.60, 0.45 | 1.00 |
| generous | 9205 | Permuted target | 0.894 | n/a | n/a | n/a | n/a | 0 | 0.49, 0.55, 0.31 | 0.45 |
| generous | 9206 | Oracle | 0.922 | 0.864 | 0.811 | 0.010 | True | 3 | 0.67, 0.78, 0.75 | n/a |
| generous | 9206 | Full model | 0.873 | 0.784 | 0.703 | 0.010 | True | 3 | 0.59, 0.74, 0.61 | -0.05 |
| generous | 9206 | Markers-only | 0.913 | 0.846 | 0.814 | 0.010 | True | 0 | 0.59, 0.58, 0.52 | 1.00 |
| generous | 9206 | Permuted target | 0.882 | n/a | n/a | n/a | n/a | 0 | 0.46, 0.52, 0.31 | -0.07 |
| generous | 9207 | Oracle | 0.897 | 0.813 | 0.700 | 0.010 | True | 3 | 0.80, 0.61, 0.81 | n/a |
| generous | 9207 | Full model | 0.825 | 0.725 | 0.645 | 0.010 | True | 1 | 0.64, 0.53, 0.72 | 0.14 |
| generous | 9207 | Markers-only | 0.840 | 0.738 | 0.798 | 0.020 | False | 0 | 0.72, 0.66, 0.65 | 1.00 |
| generous | 9207 | Permuted target | 0.832 | n/a | n/a | n/a | n/a | 0 | 0.59, 0.62, 0.58 | 0.12 |
| generous | 9208 | Oracle | 0.883 | 0.795 | 0.726 | 0.010 | True | 2 | 0.70, 0.81, 0.69 | n/a |
| generous | 9208 | Full model | 0.831 | 0.724 | 0.718 | 0.010 | True | 2 | 0.63, 0.75, 0.59 | 0.50 |
| generous | 9208 | Markers-only | 0.847 | 0.754 | 0.774 | 0.010 | False | 0 | 0.71, 0.74, 0.69 | 1.00 |
| generous | 9208 | Permuted target | 0.838 | n/a | n/a | n/a | n/a | 0 | 0.58, 0.70, 0.62 | 0.41 |
| generous | 9209 | Oracle | 0.853 | 0.765 | 0.697 | 0.010 | True | 3 | 0.72, 0.71, 0.82 | n/a |
| generous | 9209 | Full model | 0.810 | 0.708 | 0.675 | 0.010 | True | 2 | 0.73, 0.47, 0.69 | 0.57 |
| generous | 9209 | Markers-only | 0.843 | 0.754 | 0.730 | 0.010 | True | 0 | 0.70, 0.50, 0.68 | 1.00 |
| generous | 9209 | Permuted target | 0.822 | n/a | n/a | n/a | n/a | 0 | 0.62, 0.51, 0.55 | 0.52 |
| generous | 9210 | Oracle | 0.798 | 0.676 | 0.711 | 0.010 | False | 2 | 0.73, 0.70, 0.71 | n/a |
| generous | 9210 | Full model | 0.840 | 0.733 | 0.694 | 0.010 | True | 2 | 0.58, 0.63, 0.54 | 0.17 |
| generous | 9210 | Markers-only | 0.837 | 0.723 | 0.730 | 0.010 | False | 0 | 0.57, 0.72, 0.72 | 1.00 |
| generous | 9210 | Permuted target | 0.825 | n/a | n/a | n/a | n/a | 0 | 0.57, 0.68, 0.60 | 0.22 |
| literature | 9201 | Oracle | 0.519 | 0.378 | 0.625 | 0.410 | False | 0 | 0.62, 0.18, 0.54 | n/a |
| literature | 9201 | Full model | 0.430 | 0.300 | 0.619 | 0.830 | False | 0 | 0.55, 0.09, 0.38 | -0.08 |
| literature | 9201 | Markers-only | 0.538 | 0.403 | 0.631 | 0.270 | False | 0 | 0.53, 0.50, 0.58 | 1.00 |
| literature | 9201 | Permuted target | 0.505 | n/a | n/a | n/a | n/a | 0 | 0.40, 0.11, 0.36 | 0.01 |
| literature | 9202 | Oracle | 0.702 | 0.574 | 0.676 | 0.030 | False | 1 | 0.28, 0.37, 0.61 | n/a |
| literature | 9202 | Full model | 0.768 | 0.657 | 0.612 | 0.010 | True | 0 | -0.05, 0.13, 0.45 | 0.18 |
| literature | 9202 | Markers-only | 0.546 | 0.409 | 0.609 | 0.270 | False | 0 | 0.19, 0.22, 0.24 | 1.00 |
| literature | 9202 | Permuted target | 0.745 | n/a | n/a | n/a | n/a | 0 | 0.25, 0.17, 0.32 | 0.29 |
| literature | 9203 | Oracle | 0.649 | 0.510 | 0.673 | 0.100 | False | 0 | 0.27, 0.44, 0.35 | n/a |
| literature | 9203 | Full model | 0.780 | 0.660 | 0.649 | 0.010 | True | 0 | 0.26, 0.23, 0.18 | 0.42 |
| literature | 9203 | Markers-only | 0.744 | 0.618 | 0.732 | 0.050 | False | 0 | 0.39, 0.28, 0.47 | 1.00 |
| literature | 9203 | Permuted target | 0.769 | n/a | n/a | n/a | n/a | 0 | 0.21, 0.43, 0.22 | 0.37 |
| literature | 9204 | Oracle | 0.661 | 0.537 | 0.625 | 0.020 | False | 1 | 0.37, 0.59, 0.49 | n/a |
| literature | 9204 | Full model | 0.574 | 0.447 | 0.684 | 0.330 | False | 0 | 0.18, 0.47, 0.36 | 0.83 |
| literature | 9204 | Markers-only | 0.612 | 0.481 | 0.655 | 0.160 | False | 0 | 0.49, 0.28, 0.36 | 1.00 |
| literature | 9204 | Permuted target | 0.606 | n/a | n/a | n/a | n/a | 0 | 0.24, 0.34, 0.37 | 0.76 |
| literature | 9205 | Oracle | 0.592 | 0.454 | 0.622 | 0.120 | False | 0 | 0.32, 0.32, 0.23 | n/a |
| literature | 9205 | Full model | 0.531 | 0.394 | 0.604 | 0.290 | False | 0 | 0.03, 0.04, 0.16 | 0.55 |
| literature | 9205 | Markers-only | 0.681 | 0.555 | 0.660 | 0.020 | False | 0 | 0.24, 0.19, 0.14 | 1.00 |
| literature | 9205 | Permuted target | 0.714 | n/a | n/a | n/a | n/a | 0 | 0.14, 0.15, -0.08 | 0.58 |
| literature | 9206 | Oracle | 0.807 | 0.702 | 0.682 | 0.010 | True | 0 | 0.21, 0.51, 0.42 | n/a |
| literature | 9206 | Full model | 0.708 | 0.579 | 0.651 | 0.010 | False | 0 | 0.19, 0.45, 0.33 | -0.00 |
| literature | 9206 | Markers-only | 0.789 | 0.675 | 0.754 | 0.030 | False | 0 | 0.26, 0.24, 0.23 | 1.00 |
| literature | 9206 | Permuted target | 0.675 | n/a | n/a | n/a | n/a | 0 | -0.03, 0.25, 0.11 | -0.05 |
| literature | 9207 | Oracle | 0.666 | 0.535 | 0.613 | 0.030 | False | 0 | 0.50, 0.17, 0.54 | n/a |
| literature | 9207 | Full model | 0.598 | 0.460 | 0.600 | 0.060 | False | 0 | 0.35, 0.16, 0.46 | 0.18 |
| literature | 9207 | Markers-only | 0.663 | 0.529 | 0.645 | 0.010 | False | 0 | 0.53, 0.34, 0.29 | 1.00 |
| literature | 9207 | Permuted target | 0.649 | n/a | n/a | n/a | n/a | 0 | 0.38, 0.37, 0.34 | 0.15 |
| literature | 9208 | Oracle | 0.681 | 0.555 | 0.619 | 0.020 | False | 0 | 0.35, 0.53, 0.30 | n/a |
| literature | 9208 | Full model | 0.588 | 0.448 | 0.604 | 0.120 | False | 0 | 0.26, 0.49, 0.28 | 0.75 |
| literature | 9208 | Markers-only | 0.645 | 0.514 | 0.639 | 0.040 | False | 0 | 0.36, 0.52, 0.44 | 1.00 |
| literature | 9208 | Permuted target | 0.718 | n/a | n/a | n/a | n/a | 0 | 0.26, 0.47, 0.42 | 0.65 |
| literature | 9209 | Oracle | 0.676 | 0.555 | 0.666 | 0.020 | False | 1 | 0.34, 0.28, 0.59 | n/a |
| literature | 9209 | Full model | 0.727 | 0.609 | 0.619 | 0.010 | False | 0 | 0.40, -0.36, 0.49 | 0.80 |
| literature | 9209 | Markers-only | 0.663 | 0.532 | 0.703 | 0.100 | False | 0 | 0.38, 0.22, 0.47 | 1.00 |
| literature | 9209 | Permuted target | 0.669 | n/a | n/a | n/a | n/a | 0 | 0.29, -0.01, 0.22 | 0.67 |
| literature | 9210 | Oracle | 0.652 | 0.516 | 0.619 | 0.020 | False | 0 | 0.46, 0.41, 0.34 | n/a |
| literature | 9210 | Full model | 0.711 | 0.583 | 0.631 | 0.010 | False | 0 | 0.34, 0.37, 0.11 | 0.23 |
| literature | 9210 | Markers-only | 0.720 | 0.589 | 0.642 | 0.020 | False | 0 | 0.38, 0.56, 0.53 | 1.00 |
| literature | 9210 | Permuted target | 0.709 | n/a | n/a | n/a | n/a | 0 | 0.34, 0.56, 0.33 | 0.29 |
