# EPISTEME Audit: Dataset Verification & Claim Selection Audit

**Date:** 2026-10-29  
**Auditor:** Statistical Audit & Experimental Validation Team  
**Dataset Path:** `data/processed/eval_claims.csv`  
**Reference Evidence Bank:** `data/processed/evidence_bank.json`  
**Development Baseline:** `data/processed/dev_claims.csv`  

---

## 1. Dataset Integrity & Schema Audit

A full programmatic scan was executed on `data/processed/eval_claims.csv`:

* **Total Record Count:** 299 rows.
* **Schema Verification:**
  - `claim_id` (int64): Unique numerical identifier.
  - `claim_text` (object): Statement evaluated by the agent.
  - `label` (object): Ground-truth category (`TRUE`, `FALSE`, or `UNKNOWN`).
  - `evidence_count` (int64): Number of associated evidence items in the evidence bank.
  - `evidence_ids` (object): Formatted string array of evidence item keys.
  - `evidence_texts` (object): Formatted string array of textual evidence sentences.
* **Missing Value Analysis:** 0 missing or NaN values across all 6 columns.
* **Duplicate Analysis:** 0 duplicate `claim_id`s (299 unique identifiers).
* **Data Leakage Check:**
  - Dev set (`dev_claims.csv`): 50 claims.
  - Eval set (`eval_claims.csv`): 299 claims.
  - Intersection ($\text{dev\_claims} \cap \text{eval\_claims}$): Exactly 0 claims ($0.0\%$ leakage).
  - No prompt calibration, agent prompt adjustments, or hyperparameter tuning were conducted using evaluation claims.

---

## 2. Label & Evidence Distribution

The ground-truth label distribution in the full evaluation dataset is:
* `FALSE`: 120 claims (40.13%)
* `TRUE`: 119 claims (39.80%)
* `UNKNOWN`: 60 claims (20.07%)
* **Total:** 299 claims

### Evidence Bank Linkage
* 239 claims (100% of `TRUE` and `FALSE` claims) possess verified evidence entries in `evidence_bank.json`.
* 237 of these claims have $\ge 2$ distinct evidence sentences, enabling multi-interaction protocols.
* 60 claims have `evidence_count = 0` and are labeled `UNKNOWN` by benchmark design (unverifiable claims).

---

## 3. Claim Selection & Subset Hierarchy Across Experiments

Experiments executed during full evaluation utilized a strictly matched, nested subset hierarchy drawn from `eval_claims.csv`:

| Experiment | Claims ($N$) | Ground Truth Distribution | Claim IDs | Selection Rationale | Excluded Claims Rationale |
| :--- | :---: | :---: | :--- | :--- | :--- |
| **Exp 1: Confidence Inflation** | 16 | 8 `TRUE`, 8 `FALSE` | `[5111, 5545, 43042, 48227, 71150, 86518, 98970, 110147, 111321, 119253, 125760, 151333, 152054, 168055, 169916, 205099]` | Perfectly balanced 1:1 polarity; verifiable with valid evidence in bank. | Remaining 283 claims excluded to bound local LLM compute latency (192 LLM calls per experiment run). `UNKNOWN` claims excluded because repeated presentation requires affirmative evidence. |
| **Exp 2: Evidence Independence** | 12 | 5 `TRUE`, 7 `FALSE` | `[5111, 43042, 48227, 86518, 98970, 110147, 111321, 119253, 125760, 152054, 169916, 205099]` | Claims from Exp 1 confirmed to have $\ge 2$ strictly distinct evidence items ($E_1$ and $E_2$) for paired Repeated vs. Independent conditions. | 4 claims from Exp 1 lacking multiple distinct evidence items were omitted. |
| **Exp 3: Belief Hysteresis** | 8 | 2 `TRUE`, 6 `FALSE` | `[43042, 48227, 86518, 111321, 119253, 125760, 152054, 205099]` | Sub-cohort requiring synthesized contradictory evidence pairs ($E_{\text{supp}}$ and $E_{\text{contra}}$). | Excluded claims where contradictory evidence could not be cleanly synthesized. |
| **Exp 4: State Shift & Lag** | 8 | 2 `TRUE`, 6 `FALSE` | `[43042, 48227, 86518, 111321, 119253, 125760, 152054, 205099]` | Identical sub-cohort evaluated in dynamic environment with sensor state flip at $t=3$. | Matched strictly to Exp 3 sub-cohort to isolate state-shift sensitivity. |
| **Exp 5: Ablation Study** | 8 | 2 `TRUE`, 6 `FALSE` | `[43042, 48227, 86518, 111321, 119253, 125760, 152054, 205099]` | Identical sub-cohort comparing Full EPISTEME vs. NoDuplicateDetection. | Strict claim-level pairing to eliminate variance from claim selection. |

---

## 4. Methodological Findings & Constraints

1. **Subsampling Validity:** Subsamples were selected deterministically without access to model outputs, preserving held-out integrity.
2. **Small-Sample Constraint:** While statistically valid for pilot characterization, sample sizes ($N=8$ to $N=16$) yield statistical power insufficient to detect small effect sizes at $\alpha = 0.05$. Exact Student's $t$ distributions are required instead of asymptotic normal approximations.
3. **Imbalance in Exp 3/4 Cohort:** The 8-claim cohort in Exp 3, 4, and Ablation contains 6 `FALSE` and 2 `TRUE` claims. Findings regarding belief reversal and lag reflect primarily refutation trajectories.
