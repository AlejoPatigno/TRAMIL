# PoC E0f: detectability of H-C at the E-DAIC sample size, 141 subjects with 44 positive (synthetic)

**Pre-registered synthetic check; no MODMA or E-DAIC file is read. A decision is read only when every data set has finished.**

Data sets finished: generous 10/10, literature 10/10.

Readings of the pre-registered E0f spec (v15), fixed before any E0f run:
- Generator and arms: E0e's (u^a_b = lam * y_b + xi_b; literature rho 0.45, kappa 0.5, lam 0.5; generous rho 0.75,
  kappa 1.2, lam 1.0; arms full, markers-only, oracle on [h_bj, u^a_b] with the Ec. 124 head, permuted target), at
  141 subjects with 44 positive (the E-DAIC Wizard-of-Oz training subjects with bags). Seeds 9401-9410, paired across
  levels; every other setting equals E0e's FULL_CFG (R_pi 99, B 2000, hyperparameters, mu_a 0, zeta 1). The bag shape
  stays MODMA's (18 fixed questions, three markers), a declared threat.
- Paired contrast per unit, on the SAME B bootstrap resamples used for Ec. 91: diff = AUROC(arm) - AUROC(mk) of the
  observed out-of-fold scores; q025 and q05 = its 2.5% and 5% quantiles; met025 = q025 > 0, met05 = q05 > 0.
- Decision, read once at the generous level after all data sets: validity = the oracle meets Ec. 91 in at least 8 of 10,
  else INVALID; if valid, rule met iff oracle - mk met025 in at least 8 of 10 -> H-C confirmatory in E9, else H-C is an
  estimate and framing branch (i) of r29 is unavailable. A data set that does not finish counts as a failure. Power only,
  no verdict: full - mk at 0.025 and 0.05, H-A and H-B, and every count at the literature level.

## Arms by level

| Arm and level (E0f) | Data sets meeting Ec. 91 | Data sets meeting H-A or H-B under Holm | Contrast to markers-only above zero at 0.025 | Contrast to markers-only above zero at 0.05 | Median AUROC | Median paired AUROC difference to markers-only | Median 2.5% bound |
|---|---|---|---|---|---|---|---|
| Oracle, generous | 10/10 | n/a | 6/10 | 8/10 | 0.891 | 0.034 | 0.004 |
| Full model, generous | 10/10 | 10/10 | 0/10 | 1/10 | 0.871 | 0.020 | -0.012 |
| Markers-only, generous | 10/10 | 10/10 | n/a | n/a | 0.848 | n/a | n/a |
| Permuted target, generous | n/a | n/a | n/a | n/a | 0.875 | n/a | n/a |
| Oracle, literature | 10/10 | n/a | 3/10 | 3/10 | 0.723 | 0.028 | -0.032 |
| Full model, literature | 9/10 | 9/10 | 0/10 | 1/10 | 0.694 | 0.004 | -0.062 |
| Markers-only, literature | 8/10 | 8/10 | n/a | n/a | 0.675 | n/a | n/a |
| Permuted target, literature | n/a | n/a | n/a | n/a | 0.707 | n/a | n/a |

## Decision

| Decision (E0f) | Count | Threshold | Outcome |
|---|---|---|---|
| Validity: oracle Ec. 91 at the generous level | 10/10 | 8/10 | valid |
| Decision rule: oracle contrast at 0.025 at the generous level | 6/10 | 8/10 | not met |
| Status of H-C in E9 | n/a | n/a | estimate |

Power (generous, no verdict): full - mk at 0.025 0/10, at 0.05 1/10; full H-A 10/10; markers-only H-B 10/10.
Power (literature, no verdict): full - mk at 0.025 0/10, at 0.05 1/10; full H-A 9/10; markers-only H-B 8/10.

**Decision at the generous level: rule not met; H-C estimate**.

## Per data set

| Level | Seed | Arm | AUROC | Lower bound | 95th smallest null | p | Ec. 91 | Contrast vs mk (diff / q025 / q05) |
|---|---|---|---|---|---|---|---|---|
| generous | 9401 | Oracle | 0.923 | 0.881 | 0.550 | 0.010 | True | 0.028 / 0.004 / 0.007 |
| generous | 9401 | Full model | 0.913 | 0.871 | 0.553 | 0.010 | True | 0.017 / -0.003 / 0.001 |
| generous | 9401 | Markers-only | 0.895 | 0.848 | 0.548 | 0.010 | True | n/a |
| generous | 9401 | Permuted target | 0.896 | n/a | n/a | n/a | n/a | n/a |
| generous | 9402 | Oracle | 0.930 | 0.889 | 0.554 | 0.010 | True | 0.050 / 0.017 / 0.022 |
| generous | 9402 | Full model | 0.910 | 0.866 | 0.563 | 0.010 | True | 0.030 / -0.010 / -0.003 |
| generous | 9402 | Markers-only | 0.880 | 0.824 | 0.558 | 0.010 | True | n/a |
| generous | 9402 | Permuted target | 0.896 | n/a | n/a | n/a | n/a | n/a |
| generous | 9403 | Oracle | 0.817 | 0.756 | 0.535 | 0.010 | True | 0.006 / -0.026 / -0.021 |
| generous | 9403 | Full model | 0.832 | 0.773 | 0.573 | 0.010 | True | 0.021 / -0.013 / -0.006 |
| generous | 9403 | Markers-only | 0.811 | 0.750 | 0.552 | 0.010 | True | n/a |
| generous | 9403 | Permuted target | 0.819 | n/a | n/a | n/a | n/a | n/a |
| generous | 9404 | Oracle | 0.896 | 0.852 | 0.526 | 0.010 | True | 0.039 / 0.007 / 0.013 |
| generous | 9404 | Full model | 0.873 | 0.823 | 0.556 | 0.010 | True | 0.017 / -0.014 / -0.009 |
| generous | 9404 | Markers-only | 0.856 | 0.803 | 0.545 | 0.010 | True | n/a |
| generous | 9404 | Permuted target | 0.879 | n/a | n/a | n/a | n/a | n/a |
| generous | 9405 | Oracle | 0.905 | 0.861 | 0.561 | 0.010 | True | 0.028 / -0.006 / 0.000 |
| generous | 9405 | Full model | 0.903 | 0.863 | 0.591 | 0.010 | True | 0.026 / -0.007 / -0.002 |
| generous | 9405 | Markers-only | 0.877 | 0.828 | 0.574 | 0.010 | True | n/a |
| generous | 9405 | Permuted target | 0.904 | n/a | n/a | n/a | n/a | n/a |
| generous | 9406 | Oracle | 0.849 | 0.789 | 0.583 | 0.010 | True | 0.035 / -0.000 / 0.006 |
| generous | 9406 | Full model | 0.832 | 0.766 | 0.584 | 0.010 | True | 0.017 / -0.013 / -0.008 |
| generous | 9406 | Markers-only | 0.814 | 0.746 | 0.522 | 0.010 | True | n/a |
| generous | 9406 | Permuted target | 0.845 | n/a | n/a | n/a | n/a | n/a |
| generous | 9407 | Oracle | 0.871 | 0.818 | 0.529 | 0.010 | True | 0.033 / 0.005 / 0.010 |
| generous | 9407 | Full model | 0.867 | 0.815 | 0.578 | 0.010 | True | 0.030 / -0.011 / -0.004 |
| generous | 9407 | Markers-only | 0.838 | 0.780 | 0.576 | 0.010 | True | n/a |
| generous | 9407 | Permuted target | 0.875 | n/a | n/a | n/a | n/a | n/a |
| generous | 9408 | Oracle | 0.877 | 0.823 | 0.540 | 0.010 | True | 0.013 / -0.022 / -0.016 |
| generous | 9408 | Full model | 0.883 | 0.832 | 0.547 | 0.010 | True | 0.019 / -0.020 / -0.014 |
| generous | 9408 | Markers-only | 0.864 | 0.809 | 0.562 | 0.010 | True | n/a |
| generous | 9408 | Permuted target | 0.876 | n/a | n/a | n/a | n/a | n/a |
| generous | 9409 | Oracle | 0.886 | 0.839 | 0.545 | 0.010 | True | 0.047 / 0.011 / 0.017 |
| generous | 9409 | Full model | 0.858 | 0.804 | 0.562 | 0.010 | True | 0.018 / -0.017 / -0.012 |
| generous | 9409 | Markers-only | 0.840 | 0.784 | 0.534 | 0.010 | True | n/a |
| generous | 9409 | Permuted target | 0.859 | n/a | n/a | n/a | n/a | n/a |
| generous | 9410 | Oracle | 0.906 | 0.861 | 0.525 | 0.010 | True | 0.073 / 0.031 / 0.037 |
| generous | 9410 | Full model | 0.869 | 0.813 | 0.575 | 0.010 | True | 0.036 / -0.011 / -0.003 |
| generous | 9410 | Markers-only | 0.833 | 0.767 | 0.557 | 0.010 | True | n/a |
| generous | 9410 | Permuted target | 0.848 | n/a | n/a | n/a | n/a | n/a |
| literature | 9401 | Oracle | 0.802 | 0.737 | 0.525 | 0.010 | True | 0.033 / -0.014 / -0.007 |
| literature | 9401 | Full model | 0.780 | 0.710 | 0.544 | 0.010 | True | 0.010 / -0.029 / -0.022 |
| literature | 9401 | Markers-only | 0.770 | 0.699 | 0.545 | 0.010 | True | n/a |
| literature | 9401 | Permuted target | 0.753 | n/a | n/a | n/a | n/a | n/a |
| literature | 9402 | Oracle | 0.757 | 0.684 | 0.593 | 0.010 | True | 0.084 / 0.014 / 0.025 |
| literature | 9402 | Full model | 0.733 | 0.658 | 0.552 | 0.010 | True | 0.059 / -0.010 / 0.001 |
| literature | 9402 | Markers-only | 0.674 | 0.585 | 0.592 | 0.010 | False | n/a |
| literature | 9402 | Permuted target | 0.718 | n/a | n/a | n/a | n/a | n/a |
| literature | 9403 | Oracle | 0.626 | 0.548 | 0.527 | 0.010 | True | -0.030 / -0.086 / -0.076 |
| literature | 9403 | Full model | 0.653 | 0.574 | 0.548 | 0.010 | True | -0.003 / -0.060 / -0.053 |
| literature | 9403 | Markers-only | 0.655 | 0.578 | 0.549 | 0.010 | True | n/a |
| literature | 9403 | Permuted target | 0.612 | n/a | n/a | n/a | n/a | n/a |
| literature | 9404 | Oracle | 0.738 | 0.663 | 0.548 | 0.010 | True | 0.023 / -0.043 / -0.033 |
| literature | 9404 | Full model | 0.690 | 0.612 | 0.574 | 0.010 | True | -0.024 / -0.096 / -0.086 |
| literature | 9404 | Markers-only | 0.714 | 0.643 | 0.551 | 0.010 | True | n/a |
| literature | 9404 | Permuted target | 0.723 | n/a | n/a | n/a | n/a | n/a |
| literature | 9405 | Oracle | 0.719 | 0.642 | 0.548 | 0.010 | True | 0.043 / -0.023 / -0.013 |
| literature | 9405 | Full model | 0.740 | 0.665 | 0.573 | 0.010 | True | 0.063 / -0.023 / -0.004 |
| literature | 9405 | Markers-only | 0.676 | 0.597 | 0.572 | 0.010 | True | n/a |
| literature | 9405 | Permuted target | 0.732 | n/a | n/a | n/a | n/a | n/a |
| literature | 9406 | Oracle | 0.656 | 0.571 | 0.552 | 0.010 | True | 0.024 / -0.040 / -0.030 |
| literature | 9406 | Full model | 0.626 | 0.538 | 0.568 | 0.020 | False | -0.005 / -0.069 / -0.061 |
| literature | 9406 | Markers-only | 0.632 | 0.543 | 0.511 | 0.010 | True | n/a |
| literature | 9406 | Permuted target | 0.675 | n/a | n/a | n/a | n/a | n/a |
| literature | 9407 | Oracle | 0.701 | 0.623 | 0.556 | 0.010 | True | 0.013 / -0.051 / -0.041 |
| literature | 9407 | Full model | 0.698 | 0.622 | 0.561 | 0.010 | True | 0.010 / -0.063 / -0.052 |
| literature | 9407 | Markers-only | 0.688 | 0.609 | 0.533 | 0.010 | True | n/a |
| literature | 9407 | Permuted target | 0.718 | n/a | n/a | n/a | n/a | n/a |
| literature | 9408 | Oracle | 0.698 | 0.623 | 0.531 | 0.010 | True | -0.009 / -0.074 / -0.064 |
| literature | 9408 | Full model | 0.697 | 0.619 | 0.582 | 0.010 | True | -0.010 / -0.096 / -0.080 |
| literature | 9408 | Markers-only | 0.707 | 0.628 | 0.581 | 0.010 | True | n/a |
| literature | 9408 | Permuted target | 0.689 | n/a | n/a | n/a | n/a | n/a |
| literature | 9409 | Oracle | 0.726 | 0.650 | 0.552 | 0.010 | True | 0.084 / 0.022 / 0.032 |
| literature | 9409 | Full model | 0.682 | 0.598 | 0.555 | 0.010 | True | 0.040 / -0.041 / -0.028 |
| literature | 9409 | Markers-only | 0.642 | 0.558 | 0.549 | 0.010 | True | n/a |
| literature | 9409 | Permuted target | 0.697 | n/a | n/a | n/a | n/a | n/a |
| literature | 9410 | Oracle | 0.750 | 0.678 | 0.565 | 0.010 | True | 0.087 / 0.011 / 0.024 |
| literature | 9410 | Full model | 0.662 | 0.577 | 0.575 | 0.010 | True | -0.001 / -0.086 / -0.072 |
| literature | 9410 | Markers-only | 0.663 | 0.574 | 0.580 | 0.010 | False | n/a |
| literature | 9410 | Permuted target | 0.666 | n/a | n/a | n/a | n/a | n/a |
