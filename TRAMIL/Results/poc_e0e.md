# PoC E0e: favorable-scenario kill test with a label-informative acoustic signal (synthetic)

**Pre-registered synthetic check; no MODMA or E-DAIC file is read. A decision is read only when every data set has finished.**

Data sets finished: generous 10/10, literature 10/10.

Readings of the pre-registered E0e spec (v14), fixed before any E0e run:
- Generator: E0d's, with ONE change: the per-subject acoustic signal is u^a_b = lam * y_b + xi_b, xi_b ~ N(0, 1)
  independent of everything else (lam = 0 reproduces E0d byte-identically; the RNG draw order is unchanged). ASSUMPTION:
  xi_b is E0d's own standard normal draw for u^a_b, so the paired seeds share every other array. Levels: literature
  (rho 0.45, kappa 0.5, lam 0.5), generous (rho 0.75, kappa 1.2, lam 1.0). Seeds 9301-9310, paired across levels; every
  other setting equals E0d's FULL_CFG (52 subjects, 23 positives, R_pi 99, B 2000, 400 epochs, patience 40, lr 3e-3,
  wd 1e-4, batch 8, mu_a 0, zeta 1). Prior, folds, nulls, standardization and the Ec. 124 head are E0d's.
- Arms: (a) full, (b) markers-only, (c) oracle: per target node an OLS regression of the standardized true total on the
  planted latents [h_bj, u^a_b] (the oracle reads u^a_b as well as h), fitted on the training subjects of each fold,
  then the Ec. 124 head with its own 99-member null, (d) permuted target (descriptive).
- Paired contrast: on the SAME B bootstrap resamples used for Ec. 91, diff = AUROC(full) - AUROC(mk) of the observed
  (member 0) out-of-fold scores against the observed labels; reported: the pooled difference, its 5% quantile q05
  (one-sided lower bound) and contrast_met = q05 > 0. The same for oracle - mk (descriptive ceiling).
- Decision, read once per level after all data sets. Generous: validity = the oracle meets Ec. 91 in at least 8 of 10
  data sets, else INVALID and no model criterion is read; if valid, "supported" iff the full model meets H-A under Holm
  (with Ec. 91) in at least 8 of 10 AND contrast_met (full - mk) in at least 8 of 10, else "not supported" (r28 returns
  to proposal deliberation). A data set that does not finish counts as a failure for both counts. Literature: the
  counts are reported as power, no verdict. H-B, H5 tiers, eta^m and oracle - mk are descriptive at both levels.

## Arms by level

| Arm and level (E0e) | Data sets meeting Ec. 91 | Data sets meeting H-A or H-B under Holm | Data sets meeting H5 on two or more target nodes | Median permutation p | Median within-group r, target nodes | Median lower bound, target nodes | Median marker share | Paired contrast met (arm - mk) | Median AUROC difference | Median q05 |
|---|---|---|---|---|---|---|---|---|---|---|
| Oracle, generous | 10/10 | n/a | 9/10 | 0.010 | 0.690 | 0.525 | n/a | 3/10 | 0.027 | -0.019 |
| Full model, generous | 9/10 | 9/10 | 3/10 | 0.010 | 0.542 | 0.313 | 0.169 | 3/10 | 0.036 | -0.016 |
| Markers-only, generous | 9/10 | 9/10 | 0/10 | 0.010 | 0.625 | 0.438 | 1.000 | n/a | n/a | n/a |
| Permuted target, generous | n/a | n/a | 0/10 | n/a | 0.517 | 0.301 | 0.182 | n/a | n/a | n/a |
| Oracle, literature | 5/10 | n/a | 0/10 | 0.015 | 0.345 | 0.077 | n/a | 0/10 | -0.014 | -0.123 |
| Full model, literature | 4/10 | 4/10 | 0/10 | 0.015 | 0.232 | -0.047 | 0.269 | 0/10 | -0.016 | -0.129 |
| Markers-only, literature | 4/10 | 4/10 | 0/10 | 0.010 | 0.354 | 0.087 | 1.000 | n/a | n/a | n/a |
| Permuted target, literature | n/a | n/a | 0/10 | n/a | 0.271 | -0.013 | 0.207 | n/a | n/a | n/a |

## Decision

| Decision (E0e) | Count | Threshold | Outcome |
|---|---|---|---|
| Validity: oracle at the generous level | 10/10 | 8/10 | valid |
| Kill rule: full model H-A at the generous level | 9/10 | 8/10 | met |
| Kill rule: paired contrast full - mk at the generous level | 3/10 | 8/10 | not met |
| Literature level (power only, no verdict) | oracle 5, full H-A 4, contrast 0 | n/a | n/a |

**Verdict at the generous level: not supported**.

## Per data set

| Level | Seed | Arm | AUROC | Lower bound | 95th smallest null | p | Ec. 91 | H5 nodes met | r (3 target nodes) | eta^m | Contrast vs mk (diff / q05 / met) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| generous | 9301 | Oracle | 0.910 | 0.838 | 0.543 | 0.010 | True | 0 | 0.69, 0.66, 0.74 | n/a | 0.052 / -0.006 / False |
| generous | 9301 | Full model | 0.891 | 0.811 | 0.564 | 0.010 | True | 0 | 0.53, 0.46, 0.50 | 0.14 | 0.033 / -0.022 / False |
| generous | 9301 | Markers-only | 0.858 | 0.763 | 0.606 | 0.010 | True | 0 | 0.64, 0.58, 0.70 | 1.00 | n/a |
| generous | 9301 | Permuted target | 0.862 | n/a | n/a | n/a | n/a | 0 | 0.53, 0.51, 0.49 | 0.19 | n/a |
| generous | 9302 | Oracle | 0.925 | 0.859 | 0.570 | 0.010 | True | 3 | 0.69, 0.80, 0.69 | n/a | 0.025 / -0.018 / False |
| generous | 9302 | Full model | 0.939 | 0.880 | 0.609 | 0.010 | True | 1 | 0.57, 0.63, 0.48 | 0.34 | 0.039 / -0.001 / False |
| generous | 9302 | Markers-only | 0.900 | 0.817 | 0.532 | 0.010 | True | 0 | 0.55, 0.65, 0.66 | 1.00 | n/a |
| generous | 9302 | Permuted target | 0.957 | n/a | n/a | n/a | n/a | 0 | 0.57, 0.23, 0.58 | 0.38 | n/a |
| generous | 9303 | Oracle | 0.916 | 0.846 | 0.607 | 0.010 | True | 3 | 0.69, 0.71, 0.72 | n/a | 0.076 / 0.028 / True |
| generous | 9303 | Full model | 0.925 | 0.861 | 0.613 | 0.010 | True | 1 | 0.51, 0.58, 0.51 | 0.32 | 0.085 / 0.033 / True |
| generous | 9303 | Markers-only | 0.840 | 0.742 | 0.588 | 0.010 | True | 0 | 0.63, 0.71, 0.57 | 1.00 | n/a |
| generous | 9303 | Permuted target | 0.930 | n/a | n/a | n/a | n/a | 0 | 0.51, 0.54, 0.42 | 0.30 | n/a |
| generous | 9304 | Oracle | 0.696 | 0.568 | 0.558 | 0.010 | True | 2 | 0.75, 0.77, 0.79 | n/a | -0.006 / -0.081 / False |
| generous | 9304 | Full model | 0.721 | 0.597 | 0.598 | 0.010 | False | 2 | 0.62, 0.55, 0.64 | -0.34 | 0.019 / -0.060 / False |
| generous | 9304 | Markers-only | 0.702 | 0.577 | 0.579 | 0.010 | False | 0 | 0.72, 0.71, 0.71 | 1.00 | n/a |
| generous | 9304 | Permuted target | 0.744 | n/a | n/a | n/a | n/a | 1 | 0.52, 0.52, 0.65 | -0.26 | n/a |
| generous | 9305 | Oracle | 0.877 | 0.793 | 0.555 | 0.010 | True | 3 | 0.77, 0.63, 0.62 | n/a | 0.124 / 0.066 / True |
| generous | 9305 | Full model | 0.810 | 0.705 | 0.598 | 0.010 | True | 0 | 0.63, 0.49, 0.55 | 0.54 | 0.057 / -0.009 / False |
| generous | 9305 | Markers-only | 0.753 | 0.634 | 0.556 | 0.010 | True | 0 | 0.62, 0.72, 0.62 | 1.00 | n/a |
| generous | 9305 | Permuted target | 0.804 | n/a | n/a | n/a | n/a | 0 | 0.64, 0.47, 0.55 | 0.54 | n/a |
| generous | 9306 | Oracle | 0.861 | 0.769 | 0.543 | 0.010 | True | 3 | 0.74, 0.62, 0.74 | n/a | 0.073 / 0.031 / True |
| generous | 9306 | Full model | 0.853 | 0.756 | 0.589 | 0.010 | True | 3 | 0.68, 0.55, 0.66 | 0.20 | 0.066 / 0.015 / True |
| generous | 9306 | Markers-only | 0.787 | 0.676 | 0.538 | 0.010 | True | 0 | 0.59, 0.64, 0.61 | 1.00 | n/a |
| generous | 9306 | Permuted target | 0.840 | n/a | n/a | n/a | n/a | 0 | 0.68, 0.37, 0.49 | 0.22 | n/a |
| generous | 9307 | Oracle | 0.912 | 0.838 | 0.562 | 0.010 | True | 3 | 0.61, 0.72, 0.68 | n/a | 0.028 / -0.022 / False |
| generous | 9307 | Full model | 0.942 | 0.891 | 0.612 | 0.010 | True | 2 | 0.47, 0.54, 0.55 | -0.30 | 0.058 / 0.003 / True |
| generous | 9307 | Markers-only | 0.883 | 0.798 | 0.555 | 0.010 | True | 0 | 0.52, 0.61, 0.59 | 1.00 | n/a |
| generous | 9307 | Permuted target | 0.855 | n/a | n/a | n/a | n/a | 0 | 0.51, 0.35, 0.41 | -0.20 | n/a |
| generous | 9308 | Oracle | 0.922 | 0.855 | 0.556 | 0.010 | True | 2 | 0.72, 0.58, 0.66 | n/a | 0.015 / -0.019 / False |
| generous | 9308 | Full model | 0.906 | 0.832 | 0.592 | 0.010 | True | 1 | 0.56, 0.48, 0.54 | 0.26 | -0.001 / -0.045 / False |
| generous | 9308 | Markers-only | 0.907 | 0.829 | 0.549 | 0.010 | True | 0 | 0.60, 0.58, 0.65 | 1.00 | n/a |
| generous | 9308 | Permuted target | 0.883 | n/a | n/a | n/a | n/a | 0 | 0.57, 0.43, 0.69 | 0.18 | n/a |
| generous | 9309 | Oracle | 0.858 | 0.756 | 0.528 | 0.010 | True | 2 | 0.60, 0.78, 0.79 | n/a | -0.019 / -0.064 / False |
| generous | 9309 | Full model | 0.862 | 0.759 | 0.540 | 0.010 | True | 1 | 0.58, 0.65, 0.68 | -0.26 | -0.015 / -0.078 / False |
| generous | 9309 | Markers-only | 0.877 | 0.786 | 0.570 | 0.010 | True | 0 | 0.69, 0.69, 0.68 | 1.00 | n/a |
| generous | 9309 | Permuted target | 0.846 | n/a | n/a | n/a | n/a | 0 | 0.56, 0.58, 0.46 | -0.25 | n/a |
| generous | 9310 | Oracle | 0.873 | 0.783 | 0.571 | 0.010 | True | 3 | 0.79, 0.69, 0.67 | n/a | 0.018 / -0.042 / False |
| generous | 9310 | Full model | 0.853 | 0.756 | 0.595 | 0.010 | True | 1 | 0.68, 0.26, 0.45 | -0.10 | -0.001 / -0.064 / False |
| generous | 9310 | Markers-only | 0.855 | 0.765 | 0.577 | 0.010 | True | 0 | 0.62, 0.50, 0.58 | 1.00 | n/a |
| generous | 9310 | Permuted target | 0.826 | n/a | n/a | n/a | n/a | 1 | 0.68, 0.29, 0.36 | -0.15 | n/a |
| literature | 9301 | Oracle | 0.709 | 0.582 | 0.558 | 0.010 | True | 0 | 0.35, 0.24, 0.42 | n/a | -0.015 / -0.142 / False |
| literature | 9301 | Full model | 0.627 | 0.496 | 0.579 | 0.020 | False | 0 | 0.17, 0.11, 0.16 | 0.21 | -0.097 / -0.222 / False |
| literature | 9301 | Markers-only | 0.724 | 0.606 | 0.574 | 0.010 | True | 0 | 0.48, 0.32, 0.44 | 1.00 | n/a |
| literature | 9301 | Permuted target | 0.682 | n/a | n/a | n/a | n/a | 0 | 0.22, 0.30, 0.30 | 0.23 | n/a |
| literature | 9302 | Oracle | 0.763 | 0.642 | 0.585 | 0.010 | True | 1 | 0.28, 0.56, 0.35 | n/a | 0.111 / -0.002 / False |
| literature | 9302 | Full model | 0.742 | 0.622 | 0.603 | 0.010 | True | 0 | 0.23, 0.30, -0.04 | 0.48 | 0.090 / -0.040 / False |
| literature | 9302 | Markers-only | 0.652 | 0.519 | 0.586 | 0.010 | False | 0 | 0.25, 0.34, 0.37 | 1.00 | n/a |
| literature | 9302 | Permuted target | 0.750 | n/a | n/a | n/a | n/a | 0 | 0.23, -0.11, 0.22 | 0.35 | n/a |
| literature | 9303 | Oracle | 0.717 | 0.600 | 0.618 | 0.020 | False | 0 | 0.24, 0.24, 0.33 | n/a | 0.034 / -0.074 / False |
| literature | 9303 | Full model | 0.670 | 0.544 | 0.600 | 0.010 | False | 0 | 0.01, 0.08, 0.17 | 0.79 | -0.012 / -0.129 / False |
| literature | 9303 | Markers-only | 0.682 | 0.552 | 0.577 | 0.010 | False | 0 | 0.30, 0.33, 0.27 | 1.00 | n/a |
| literature | 9303 | Permuted target | 0.705 | n/a | n/a | n/a | n/a | 0 | 0.02, 0.18, 0.17 | 0.44 | n/a |
| literature | 9304 | Oracle | 0.424 | 0.297 | 0.583 | 0.330 | False | 0 | 0.46, 0.44, 0.53 | n/a | -0.052 / -0.177 / False |
| literature | 9304 | Full model | 0.574 | 0.436 | 0.600 | 0.090 | False | 0 | 0.44, 0.16, 0.23 | -0.23 | 0.097 / -0.037 / False |
| literature | 9304 | Markers-only | 0.477 | 0.340 | 0.541 | 0.190 | False | 0 | 0.58, 0.54, 0.55 | 1.00 | n/a |
| literature | 9304 | Permuted target | 0.499 | n/a | n/a | n/a | n/a | 0 | 0.16, 0.37, 0.38 | -0.18 | n/a |
| literature | 9305 | Oracle | 0.640 | 0.510 | 0.619 | 0.040 | False | 0 | 0.50, 0.28, 0.30 | n/a | 0.078 / -0.061 / False |
| literature | 9305 | Full model | 0.643 | 0.516 | 0.592 | 0.040 | False | 0 | 0.35, 0.08, 0.31 | 0.67 | 0.081 / -0.061 / False |
| literature | 9305 | Markers-only | 0.562 | 0.423 | 0.550 | 0.050 | False | 0 | 0.30, 0.52, 0.26 | 1.00 | n/a |
| literature | 9305 | Permuted target | 0.457 | n/a | n/a | n/a | n/a | 0 | 0.26, -0.18, 0.27 | 0.74 | n/a |
| literature | 9306 | Oracle | 0.583 | 0.453 | 0.541 | 0.030 | False | 0 | 0.45, 0.29, 0.40 | n/a | -0.033 / -0.135 / False |
| literature | 9306 | Full model | 0.583 | 0.450 | 0.600 | 0.090 | False | 0 | 0.34, 0.24, 0.34 | 0.34 | -0.033 / -0.159 / False |
| literature | 9306 | Markers-only | 0.616 | 0.481 | 0.562 | 0.010 | False | 0 | 0.38, 0.46, 0.36 | 1.00 | n/a |
| literature | 9306 | Permuted target | 0.604 | n/a | n/a | n/a | n/a | 0 | 0.44, 0.02, 0.30 | 0.42 | n/a |
| literature | 9307 | Oracle | 0.730 | 0.604 | 0.568 | 0.010 | True | 0 | 0.14, 0.34, 0.29 | n/a | -0.013 / -0.111 / False |
| literature | 9307 | Full model | 0.736 | 0.619 | 0.615 | 0.010 | True | 0 | -0.01, 0.07, 0.20 | -0.29 | -0.007 / -0.160 / False |
| literature | 9307 | Markers-only | 0.744 | 0.621 | 0.528 | 0.010 | True | 0 | 0.11, 0.26, 0.23 | 1.00 | n/a |
| literature | 9307 | Permuted target | 0.637 | n/a | n/a | n/a | n/a | 0 | -0.06, 0.02, 0.05 | -0.16 | n/a |
| literature | 9308 | Oracle | 0.762 | 0.646 | 0.544 | 0.010 | True | 0 | 0.46, 0.22, 0.34 | n/a | 0.031 / -0.057 / False |
| literature | 9308 | Full model | 0.700 | 0.567 | 0.562 | 0.010 | True | 0 | 0.33, 0.25, 0.33 | 0.33 | -0.030 / -0.129 / False |
| literature | 9308 | Markers-only | 0.730 | 0.609 | 0.565 | 0.020 | True | 0 | 0.37, 0.27, 0.46 | 1.00 | n/a |
| literature | 9308 | Permuted target | 0.727 | n/a | n/a | n/a | n/a | 0 | 0.35, 0.20, 0.53 | 0.18 | n/a |
| literature | 9309 | Oracle | 0.726 | 0.601 | 0.549 | 0.010 | True | 0 | 0.07, 0.46, 0.54 | n/a | -0.064 / -0.156 / False |
| literature | 9309 | Full model | 0.769 | 0.648 | 0.552 | 0.010 | True | 0 | 0.07, 0.40, 0.43 | -0.33 | -0.021 / -0.114 / False |
| literature | 9309 | Markers-only | 0.790 | 0.678 | 0.649 | 0.010 | True | 0 | 0.49, 0.43, 0.47 | 1.00 | n/a |
| literature | 9309 | Permuted target | 0.732 | n/a | n/a | n/a | n/a | 0 | 0.29, 0.33, 0.25 | -0.23 | n/a |
| literature | 9310 | Oracle | 0.552 | 0.418 | 0.577 | 0.090 | False | 0 | 0.49, 0.28, 0.25 | n/a | -0.078 / -0.223 / False |
| literature | 9310 | Full model | 0.475 | 0.348 | 0.592 | 0.220 | False | 0 | 0.34, -0.21, 0.05 | 0.04 | -0.154 / -0.324 / False |
| literature | 9310 | Markers-only | 0.630 | 0.493 | 0.574 | 0.030 | False | 0 | -0.20, 0.06, 0.07 | 1.00 | n/a |
| literature | 9310 | Permuted target | 0.517 | n/a | n/a | n/a | n/a | 0 | 0.31, -0.04, 0.03 | -0.06 | n/a |
