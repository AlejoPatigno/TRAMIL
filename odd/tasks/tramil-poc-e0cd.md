# Feature: tramil-poc-e0cd — E0c (fix mu_a) and E0d (favorable-scenario kill test), proposal r27, experiments v12

## Objective
Implement and run parts E0c and E0d of exp:E0 in experiments v12 against proposal r27, on synthetic bags only.
- E0c fixes the residual penalty mu_a of Ec. 121 by a pre-registered rule.
- E0d asks whether the r27 pipeline can meet H-A, H-B and H5 when the claimed effects are planted. Failure at the generous level discards the r27 idea before any MODMA file is opened.

## Problem and why
None of the r25+ mathematics (Ec. 117-129) is implemented. E1-E9 are gated on E0c (mu_a) and E0d (kill rule).

## Authorized scope
- Approved by the operator on 2026-12-02 ("Sí, implementá"). The approved map:
  - src/TRAMIL/marker_residual.py: Ec. 120-124.
  - src/TRAMIL/node_stats.py: Ec. 126-129.
  - src/TRAMIL/poc_e0c.py and src/TRAMIL/poc_e0d.py: generators, arms, rules.
  - Matching tests under tests/.
- Out of scope: remote launches. Any remote run needs explicit operator authorization of destination, operation and account.

## Readings fixed before any run (from the approved plan)
- E0d prior: target-node columns route each question to its node (fixed routing, 6 questions per target node). Negative-control columns are constant 0.5, i.e. no routing.
- E0c prior: the same fixed routing as E0d over its three nodes (6 questions per node). v12 leaves R unspecified for E0c, and with mu_R = 0 it only feeds the attention of Ec. 20.
- E0d hyperparameters: fixed at the centre of the E1 grid (a declared favorable deviation in v12).
- Ec. 124 head: zeta = 1, fitted on the inner out-of-fold totals (3 inner folds, as in E1). The inner folds also select the epoch with the first term of Ec. 121.
- Permutation null (Ec. 126): R_pi = 99 label permutations, where y_b and the K totals move as one unit.
  - All 100 label sets (observed plus 99) are trained together as one batched model with a leading dimension. The bags are identical across label sets; only the targets differ.
  - This deviates from v12's cost text: that text counted ~20k fits and omitted the inner folds, which bring the real count to ~80k.

## TDD
- Mode: strict, on (source: user CLAUDE.md "Strict TDD Mode: enabled").
- Runner: `.venv/Scripts/python.exe -m pytest`.
- RED before GREEN on every task.

## Delivery
- Strategy: ask-on-risk.
- Branch: feat/poc-e0cd, cut from ebf6647. Unrelated uncommitted e1v07 files are left untouched and never staged.
- Forecast: ~900 authored lines.

## Tasks
- [x] T1 src/TRAMIL/marker_residual.py + tests (Ec. 120-124; invariants: the decomposition is exact, the eta shares sum to 1, the markers-only parameter count is K(2 d_m + 1), the batched label sets are independent). Route: delegated writer (2+ non-trivial files).
  - Evidence: RED `ERROR tests/test_marker_residual.py ... ImportError: cannot import name 'marker_residual'` (1 error); GREEN 12 passed in 13.6 s; commit see git log (feat(poc): add marker-residual model).
- [x] T2 src/TRAMIL/node_stats.py + tests (Ec. 126-129: the permutation p, the pooled within-group r with its Fisher bound and Holm level, the bootstrap diagonal condition, SS^{w}). Route: delegated writer.
  - Evidence: RED `ERROR tests/test_node_stats.py ... 1 error in 0.28s` (module absent); GREEN 15 passed in 1.3 s (one fixture fixed: the shared-signal case needs large M); commit feat(poc): add node statistics.
- [x] T3 src/TRAMIL/poc_e0c.py + tests: generator (seeds 9101-9105), grid mu_a in {0, 0.01, 0.1, 1, 10}, the selection rule. Route: delegated writer.
  - Evidence: RED `ERROR tests/test_poc_e0c.py ... 1 error in 2.44s` (module absent); GREEN 12 passed in 14.9 s (new suite of T1-T3: 39 passed in 23.9 s; regression test_poc_e0b + test_model_parts 22 passed). Timing probe (full cfg, one seed): single fit 11.6 s (46 epochs), grid-batched P=5 10.2 s (55 epochs), projected full E0c <= 372 s upper bound (no early stop). Commit feat(poc): add E0c.
- [x] T4 Run E0c locally, after a timing probe; record mu_a in Results/poc_e0c.json.
  - Evidence: run 2026-12-02 locally (< 6 min, under the 372 s ceiling). Rule NOT met at any grid value (0/5 seeds within 0.10 everywhere; best mean share error 0.273 at mu_a = 1, but its held-out first term is 1.458 x the mu_a = 0 value). Selected mu_a = 0; E2 shares reported as not interpretable. Frozen; not tuned afterwards.
  - Observation for the operator (not acted on): at mu_a = 0 the split is unidentified (negative shares on seeds 9102, 9104, 9105), as E0c predicted. The penalty on S^a also removes the acoustic-only signal u^a, so recovering eta^m and keeping the fit pull in opposite directions in this generator. Changing the rule or the generator is a deliberation matter.
- [x] T5 src/TRAMIL/poc_e0d.py + tests: generator (seeds 9201-9210; literature and generous levels), the arms (full, markers-only, oracle, permuted target), the kill rule. Route: delegated writer.
  - Evidence: RED `ERROR tests/test_marker_residual.py::test_stop_at_restores_each_member_at_its_own_fixed_epoch TypeError` (fit had no stop_at) then 13 passed, commit a79a558 (per-member fixed-epoch restore, additive, no defect found in T1/T2); RED `ERROR tests/test_poc_e0d.py ... 1 error in 1.66s` (module absent); GREEN 20 passed in 41 s for test_poc_e0d, commit 2d63049 (feat(poc): add E0d favorable-scenario kill test). Route: delegated writer.
  - Readings fixed in poc_e0d.READINGS (generator, prior, epoch rule = median of the 3 inner best epochs per member, standardization on outer-train, permuted members scored against observed held-out labels, balanced class weights, declared favorable deviation, E1 knobs absent: PCA k and dropout).
  - Observation (not acted on): the generous-level oracle AUROC is 0.71-0.92 over the 10 seeds (about the AUROC of the mean latent), so the validity gate depends on H5 of the oracle (r >= 0.5, bound >= 0.3 at M = 52).
- [x] T6 Timing probe for E0d. Run locally only if under 20 min; otherwise stop for the operator's authorization.
  - Timing: 135 s per outer fold, about 674 s per unit with 1 thread, about 3.7 h for 20 units in one process. That is over 20 min, so the run goes remote.
  - Authorized 2026-12-02 by the operator: remote CPU ("en remoto, puedes usar CPU"), Kaggle account alejopatio, push of feat/poc-e0cd ("Sí, alejopatio").
  - Job folder tools/kaggle/poc-e0d, pinned to b127da9:
    - Run: TRAMIL.poc_e0d.run_e0d(workers=4). Smoke: smoke=True, workers=2.
    - Carry path: Results/e0d_runs.
    - The run-produced per-unit reads were accepted with --accept-unresolved-reads.
  - Smoke submitted as alejopatio/papersmith-poc-e0d.
  - First smoke (pin b127da9): Kaggle reported COMPLETE, but there was no verdict.
    - Cause: run_e0d never wrote shard.json.
    - Fix: f39a16d, which calls e1_run._stamp as poc_e0b does.
    - RED: test_under_the_runner_..._shard_stamp failed with FileNotFoundError.
    - GREEN: the suite passed, 61 tests.
  - Job regenerated at f39a16d.
    - Smoke: pass. Readiness: true.
    - Launch steps: propose, then rung 14 `@rehearsal poc-e0d` added to TRAMIL/AGREED.md, then position (r27), then offer, then gate (recorded).
  - Full run submitted 2026-12-03 as alejopatio/papersmith-poc-e0d.
    - It was sent without --unit, so no carry continuation exists if the session is cut.
    - Accepted: the expected 1.5-3 h is well under the 12 h CPU limit.
  - Finished: Kaggle reported COMPLETE after about 52 min (log 3098 s), and all 20 units were fetched.
- [x] T7 Report E0d; G-EXP-POC stays the operator's decision.
  - Evidence: TRAMIL/Results/poc_e0d.json and .md, plus e0d_runs/ (20 units), commit 08f76ce.
  - Verdict: INVALID. The oracle met Ec. 91 and H5 together in 6/10 generous data sets against a threshold of 8, so no kill-rule criterion is read.
  - Literature level: oracle H5 in 0/10, so H5 is flagged unattainable at published effect sizes.
  - Generous-level counts:

    | Arm | Ec. 91 | H5 (2+ target nodes) |
    |---|---|---|
    | Oracle | 7/10 | 9/10 |
    | Full model | 8/10 (also H-A 8/10) | 7/10 |
    | Markers-only | 3/10 | 0/10 |

  - Where the gate fails: on Ec. 91, not on H5.
    - The 95th smallest null AUROC is 0.68-0.81, so the 5% bootstrap bound must clear it.
    - Seed 9202 failed on a tie (0.709 = 0.709).
  - Pre-registered consequence: repair before any decision. The repair, and the H5 threshold, belong to the deliberation. G-EXP-POC is the operator's.

- [x] T8 Repair the permutation null per experiments v13, then run the single declared E0d re-run.
  - Accepted by the operator: "Sí, acepto esa reparación". v13 published. Implementation and relaunch authorized: "Sí, implementá y relanzá" (Kaggle CPU, alejopatio).
  - Change: each null member's AUROC is scored against its own permuted labels (Ojala & Garriga 2010). Member 0 stays observed for the AUROC and the bootstrap bound. READINGS updated.
  - Unchanged: thresholds, B = 2000, R_pi = 99, seeds 9201-9210, hyperparameters.
  - Evidence: RED 2 failed (`test_each_null_member_is_scored_against_its_own_permuted_labels`, `test_run_unit_hands_the_permuted_label_sets_to_the_null`), then GREEN 63 passed. Commit 5883924. Job regenerated at 5883924.
  - If the re-run is INVALID, or the kill rule fails, the idea returns to deliberation. There is no second repair.
  - Smoke pass at 5883924 (shard commit verified). Gate recorded. Full run submitted 2026-12-03 and completed after about 48 min. All 20 units were fetched, and the clone HEAD was 5883924.
  - Re-run verdict: **discard at the generous level.**
    - Validity: oracle Ec. 91 + H5 in 9/10 against 8/10 (valid; oracle Ec. 91 10/10).
    - Kill rule, H-A: full model 9/10, met.
    - Kill rule, H5: full model 7/10 against 8/10, NOT met.
    - Literature level: oracle H5 0/10, so H5 is unattainable at published effect sizes.
    - Markers-only arm: Ec. 91 10/10, H5 0/10.
  - Evidence: TRAMIL/Results/poc_e0d.json and .md, plus e0d_runs/ (20 units).
  - Next: per v13 the idea returns to deliberation. G-EXP-POC is the operator's.
  - Outcome of that deliberation: proposal r28 (H5 descriptive), experiments v14 (new Part E0e).

- [x] T9 Implement E0e (experiments v14 Part E0e, proposal r28) and run it once on Kaggle CPU.
  - Authorized 2026-12-03: "Sí, implementá E0e" (implement with TDD; run on Kaggle CPU, account alejopatio).
  - Scope: src/TRAMIL/poc_e0e.py + tests/test_poc_e0e.py; one additive keyword `lam=0.0` in poc_e0d.make_data so E0d stays byte-identical.
  - Spec: generator of E0d with u^a_b = lam*y_b + xi_b (lam 0.5 literature, 1.0 generous); seeds 9301-9310; R_pi 99, B 2000, hyperparameters, mu_a 0 unchanged; arms full, mk, oracle on [h_bj, u^a_b] + Ec. 124 head, perm (descriptive).
  - Decision (generous): validity = oracle Ec. 91 >= 8/10; kill rule = full H-A (Holm with Ec. 91) >= 8/10 AND q05 of bootstrap AUROC(full) - AUROC(mk) on the shared idx > 0 in >= 8/10. Literature: power only. Descriptive: H-B, H5 tiers, eta^m, oracle - mk ceiling. Unfinished data set counts as failure.
  - Run once; if INVALID, one repair and one re-run, no criterion change.
  - Route: delegated writer (2 non-trivial files).
  - Evidence: RED `ImportError: cannot import name 'poc_e0e' from 'TRAMIL'` (1 error); GREEN 70 passed in 78.8 s (63 + 7 new); poc_e0d.py diff 7 lines (lam kwarg, RNG order unchanged, lam=0 identical, tested).
  - Remote: job tools/kaggle/poc-e0e pinned to 6a501d0 (commit e9269c2). Smoke pass (shard commit 6a501d0, CPU), readiness true. Launch steps: rung 15 `@rehearsal poc-e0e`, position (r28), propose, offer, gate (recorded). Full run submitted 2026-12-03 as alejopatio/papersmith-poc-e0e (no --unit, as E0d: ~50 min expected, far under the 12 h limit).
  - Finished: Kaggle COMPLETE after about 47 min; all 20 units fetched; bootstrap commit 6a501d0.
  - Verdict: **not supported at the generous level.**
    - Validity: oracle Ec. 91 10/10 (valid).
    - Kill rule, H-A: full model 9/10, met.
    - Kill rule, paired contrast full - mk q05 > 0: 3/10 against 8/10, NOT met (median diff 0.036, median q05 -0.016).
    - Ceiling: the oracle, which reads u^a directly, beats mk in only 3/10 (median diff 0.027, q05 -0.019).
    - Literature level (power): oracle Ec. 91 5/10, full H-A 4/10, contrast 0/10.
    - Descriptive: full H5 (2+ nodes) 3/10, mk 0/10; full marker share median 0.17.
  - Evidence: TRAMIL/Results/poc_e0e.json and .md, plus e0e_runs/ (20 units).
  - Observation for the operator (not acted on): at 52 subjects the contrast is near undetectable even for the oracle, so the criterion bounds the sample size rather than the model. Per v14, r28 returns to the proposal deliberation. G-EXP-POC is the operator's.
  - Readings: xi_b is E0d's own ua draw; validity is oracle Ec. 91 only (v14); smoke writes e0e_runs_smoke/ and poc_e0e_smoke.*, the full run writes e0e_runs/ and poc_e0e.*.
- [x] T10 Implement E0f (experiments v15 Part E0f, proposal r29) and run it once on Kaggle CPU.
  - Authorized 2026-12-03: "si, implementa E0f y lanzalo en kaggle CPU" (answering "¿Implemento E0f con TDD y la lanzo en Kaggle CPU con alejopatio?").
  - Scope: new src/TRAMIL/poc_e0f.py + tests/test_poc_e0f.py; one additive keyword `contrast_fn` in poc_e0e.run_unit (default poc_e0e.paired_contrast, so E0e is unchanged); job tools/kaggle/poc-e0f.
  - Spec: E0e generator and arms at n_subj 141, n_pos 44; seeds 9401-9410; every other setting of E0e's FULL_CFG. Contrast per unit on the shared bootstrap resamples: diff, q025, q05, met025 (q025 > 0), met05.
  - Decision (generous): validity = oracle Ec. 91 >= 8/10, else INVALID; rule = oracle - mk met025 in >= 8/10 -> H-C confirmatory in E9, else H-C an estimate and branch (i) unavailable. Power only: full - mk at 0.025 and 0.05, H-A/H-B, the literature level. Unfinished data set counts as failure.
  - Run once; if INVALID, one repair and one re-run, no criterion change.
  - Route: inline (one new module reusing poc_e0e, one test file; the poc_e0e change is a one-keyword mechanical edit).
  - Evidence: RED = collection error (no module TRAMIL.poc_e0f); GREEN = full suite 75 passed in 160 s. Commits 74456b1 (code) and f99d038 (job folder pinned to 74456b1).
  - Remote: smoke passed on Kaggle CPU (alejopatio); gate recorded against r29; full run complete 2026-12-03 22:15 (about 5.5 h with 4 workers, above the 2-3 h estimate); fetched verdict current, bootstrap and run-config commit 74456b1; 20 units in Results/e0f_runs.
  - Outcome: valid (oracle Ec. 91 10/10 generous). Rule not met: oracle - mk 2.5% bound above zero in 6/10 (at 0.05: 8/10; median diff 0.034, median bound 0.004). H-C is an estimate in E9; framing branch (i) of r29 unavailable. Power: full - mk 0/10 at 0.025, 1/10 at 0.05 (median diff 0.020); full H-A 10/10 generous, 9/10 literature; markers-only H-B 10/10 and 8/10. Literature oracle contrast 3/10.

## Checks
.venv/Scripts/python.exe -m pytest tests/test_marker_residual.py tests/test_node_stats.py tests/test_poc_e0c.py tests/test_poc_e0d.py --basetemp=.pytest_tmp_e0cd

## Progress
- 2026-12-02: document created; no source written yet.
- 2026-12-02: T5 done (poc_e0d.py, resumable per (level, data set), CLI selector); full E0d not run (T6 timing decides).
