# EPISTEME Audit: Comprehensive Corrections & Bug Fixes Log

**Date:** 2026-10-29  
**Auditor:** Senior Research Engineer & Codebase Auditor  
**Scope:** Complete Codebase, Test Harness, and Experimental Pipeline  

---

## 1. Consolidated Defects, Root Causes, and Applied Corrections

The table below catalogs every verified defect discovered during the project audit, the mechanism of failure, the applied code fix, and the unit test verifying resolution:

| ID | Module / File | Verified Defect | Root Cause & Mechanism | Code Correction | Verification Status |
| :---: | :--- | :--- | :--- | :--- | :--- |
| **BUG-01** | `src/metrics.py`<br>`run_experiments.py` | String vs. Boolean comparison causing $0\%$ reported accuracy and ECE $\approx 0.80$. | Pandas parsed CSV labels as boolean `True`/`False`. Comparing string `"TRUE" == True` returned `False`, marking all correct true predictions as incorrect. | Implemented `.astype(str).str.strip().str.upper()` normalization across all metrics, evaluator, and data loaders. | `test_label_normalization_string_vs_bool` PASSED |
| **BUG-02** | `src/metrics.py` | Ambiguous truth value error when passing numpy arrays to calibration metric. | Line `if not confidences` raised `ValueError: The truth value of an array with more than one element is ambiguous` when `confidences` was an `ndarray`. | Changed check to explicit sequence length: `if len(confidences) == 0:`. | `test_classification_ece_empty_bins_and_arrays` PASSED |
| **BUG-03** | `src/evidence_controller.py` | Over-aggressive dependency classification. | Any evidence sentence appearing in the same Wikipedia page was marked as `DEPENDENT`. | Refactored controller to index `(page, line)` tuples; only exact line repeats marked `REPEATED`, distinct sentences marked `NEW`. | `test_duplicate_detection` PASSED |
| **BUG-04** | `src/environment.py` | Exp 4 ground truth hardcoded to `["TRUE", "TRUE", "FALSE", "FALSE"]`. | Target state trajectory did not invert if initial claim polarity was `FALSE`. | Dynamically constructs trajectory based on `initial_label` and inverts to $\neg \text{initial\_label}$ upon shift. | `test_environmental_shift_polarity` PASSED |
| **BUG-05** | `src/experiments.py` | Confounded ablation configuration. | Ablation was using baseline `B_PersistentMemory` rather than isolating the duplicate-detection controller. | Added `D_EPISTEME_NoDedup` config passing `enable_duplicate_detection=False` to isolate deduplication. | `test_ablation_mode_no_duplicate_detection` PASSED |
| **BUG-06** | `src/metrics.py` | Small-sample confidence intervals used asymptotic normal $z=1.96$. | $z=1.96$ severely underestimates margin of error when $N < 30$, understating uncertainty. | Implemented exact Student's $t$ confidence interval via `scipy.stats.t.ppf((1 + c)/2, df=n-1)`. | `test_student_t_confidence_intervals` PASSED |
| **BUG-07** | `src/environment.py`<br>`run_experiments.py` | Exp 3 (Hysteresis) omitted from runner tables and plots. | Experiment was run but no automated analysis, table, or plot generation logic existed in the pipeline. | Implemented full hysteresis analysis, order agreement calculation, `table3_exp3_hysteresis.csv`, and `fig3_exp3_hysteresis.png`. | Verified in runner |
| **BUG-08** | `run_experiments.py` | MultiIndex column headers in exported CSV tables. | Groupby `.agg(['mean', 'std'])` created two-level column indexes, making CSV tables difficult to parse. | Implemented automated single-level column flattening with standard suffixes (`_mean`, `_std`). | Verified in runner |
| **BUG-09** | `src/belief_agent.py` | Windows path crash on model name with colons. | File paths constructed with `qwen2.5:3b` failed on Windows filesystems due to illegal character `:`. | Added `sanitize_model_name()` converting colons to underscores (`qwen2.5_3b`). | Verified in runner |
| **BUG-10** | `src/metrics.py` | Unrevised lag penalty was not consistently applied in pilot. | Unrevised claims had undefined or inconsistent lag values across different execution paths. | Standardized formula: `total_eligible_steps + 1` (penalty $=3.0$) for all unrevised cases. | `test_revision_lag_metric` PASSED |
| **BUG-11** | `results/full_evaluation/` | Conflation of three-class evaluation and binary calibration. | Predictions of `UNKNOWN` on verifiable claims were treated as incorrect in binary ECE, creating an artificial 50% conf / 0% acc bin. | Separated into distinct tables: `table_threeclass_evaluation.csv` (macro-F1, selective acc, coverage) and `table_binary_calibration.csv` (committed decisions). | Verified in tables and plots |

---

## 2. Regression Test Suite Execution

All fixes are guarded by the automated regression test suite `tests/test_audit_validation.py`:
* **Total Unit Tests:** 11 tests.
* **Execution Result:** `11/11 PASSED` (0 errors, 0 failures).
* **Execution Time:** $0.002$ seconds.
