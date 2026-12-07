# EPISTEME Audit: Model Coverage & Cross-Model Execution Matrix

**Date:** 2026-10-29  
**Auditor:** Statistical Audit & Experimental Validation Team  
**Evaluation Scope:** Model Architecture Coverage, Completed Runs, and Cross-Model Limitations  

---

## 1. Experimental Execution Matrix

The table below documents the status and raw record availability for every model and experimental configuration across both project evaluation phases:

| Model Architecture | Phase & Dataset | Exp 1: Repeat Inflation | Exp 2: Independence (EIS) | Exp 3: Hysteresis | Exp 4: State Shift | Exp 5: Ablation | Status & Storage Location |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **`qwen2.5:3b`** | **Held-Out Evaluation**<br>(`eval_claims.csv`) | **COMPLETED**<br>($N=16$ claims,<br>192 interactions) | **COMPLETED**<br>($N=12$ claims,<br>96 interactions) | **COMPLETED**<br>($N=8$ claims,<br>64 interactions) | **COMPLETED**<br>($N=8$ claims,<br>128 interactions) | **COMPLETED**<br>($N=8$ claims,<br>48 interactions) | **Primary Verified Evaluation**<br>`results/full_evaluation/logs/` |
| **`qwen2.5:3b`** | **Pilot Benchmark**<br>(`dev_claims.csv`) | **COMPLETED**<br>($N=4$ claims,<br>48 interactions) | **COMPLETED**<br>($N=4$ claims,<br>32 interactions) | **COMPLETED**<br>($N=4$ claims,<br>32 interactions) | **COMPLETED**<br>($N=4$ claims,<br>64 interactions) | **COMPLETED**<br>($N=4$ claims,<br>24 interactions) | **Validated Pilot**<br>`results/validated_pilot/logs/` |
| **`llama3.2:3b`** | **Held-Out Evaluation**<br>(`eval_claims.csv`) | **NOT RUN** | **NOT RUN** | **NOT RUN** | **NOT RUN** | **NOT RUN** | N/A (Excluded due to local latency constraints) |
| **`llama3.2:3b`** | **Pilot Benchmark**<br>(`dev_claims.csv`) | **COMPLETED**<br>($N=4$ claims,<br>48 interactions) | **COMPLETED**<br>($N=4$ claims,<br>32 interactions) | **NOT RUN** | **NOT RUN** | **NOT RUN** | **Cross-Model Pilot Reference**<br>`results/validated_pilot/logs/` |

---

## 2. Disaggregation Governance & Cross-Model Integrity

1. **Strict Disaggregation Policy:**  
   Outputs from `qwen2.5:3b` and `llama3.2:3b` are stored in strictly isolated log files and are **never pooled, merged, or averaged into composite performance metrics**.
   - `results/validated_pilot/logs/exp1_qwen2.5_3b_records.csv` (MD5: Verified)
   - `results/validated_pilot/logs/exp1_llama3.2_3b_records.csv` (MD5: Verified)
   - `results/validated_pilot/logs/exp2_qwen2.5_3b_records.csv` (MD5: Verified)
   - `results/validated_pilot/logs/exp2_llama3.2_3b_records.csv` (MD5: Verified)

2. **Cross-Model Pilot Comparison (Dev Set, $N=4$ claims):**
   * **Exp 1 Confidence-Evidence Divergence (CED at $t=3$):**
     - `qwen2.5:3b`: $A = 0.0\%$, $B = +2.5\%$, $C = +7.5\%$, $D = \mathbf{-5.0\%}$
     - `llama3.2:3b`: $A = +2.5\%$, $B = +5.0\%$, $C = +10.0\%$, $D = \mathbf{0.0\%}$
     - *Observation:* Both models demonstrate that `C_EvidenceCounting` causes the greatest positive inflation ($+7.5\%$ to $+10.0\%$), while `D_EPISTEME` produces the lowest trajectory update ($-5.0\%$ to $0.0\%$).
   * **Exp 2 Evidence-Independence Sensitivity (EIS):**
     - `qwen2.5:3b`: $A = 0.0\%$, $B = 0.0\%$, $C = 0.0\%$, $D = 0.0\%$
     - `llama3.2:3b`: $A = -2.5\%$, $B = -5.0\%$, $C = 0.0\%$, $D = -2.5\%$
     - *Observation:* Both models confirm that compact 3B architectures fail to produce positive EIS under zero-shot prompt framing.

---

## 3. Scope Limitations & Research Constraints

* **Evaluation Set Coverage:** The full evaluation suite on `eval_claims.csv` reflects exclusively `qwen2.5:3b`.
* **Secondary Model Scope:** `llama3.2:3b` provides cross-model feasibility confirmation on the initial development subset, but was not executed across the held-out evaluation set due to compute limitations.
* **Reporting Directive:** The research report must explicitly state that claims of cross-model consistency are based solely on the 4-claim pilot development set, while the definitive 5-experiment statistical evaluation was established on `qwen2.5:3b`.
