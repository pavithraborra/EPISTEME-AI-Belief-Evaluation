# EPISTEME: Comprehensive Research & Implementation Audit Report

**Date:** 2026-10-29  
**Auditor:** Antigravity AI Coding Assistant  
**Target Codebase:** `C:\Users\pavip\OneDrive\Desktop\EPISTEME`  
**Scope:** Full codebase audit covering data loading, agent prompts, memory structures, evidence controller, experimental protocols (Exp 1–4), ablation study, statistical metrics, summary tables, and generated figures.

---

## 1. Executive Summary

This audit evaluated the technical correctness, experimental validity, and statistical integrity of the initial EPISTEME implementation. While the project structure, data extraction from FEVER, and local Ollama execution were established, the initial implementation contains several methodological, algorithmic, and visualization defects that distort the experimental outcomes.

Specifically:
1. **Experiment 2 (EIS) Protocol & Classification Defect**: Incoming independent evidence was classified as `DEPENDENT` simply because it originated from the same Wikipedia article, causing the agent to ignore corroborating facts. Furthermore, the evidence block at interaction $t$ only provided incoming item $E_t$ rather than cumulative evidence, corrupting delta calculations.
2. **Experiment 3 (Hysteresis) Was Entirely Unanalyzed**: While records were logged in CSV format for Exp 3, no analysis, summary tables, or figures were generated in `run_experiments.py`.
3. **Experiment 4 (Environmental Shift) Ground Truth Inversion**: Ground truth states were hardcoded as `["TRUE", "TRUE", "FALSE", "FALSE"]` regardless of the claim's actual polarity, penalizing claims that were originally `FALSE`.
4. **Ablation Study Confound**: The ablated condition simply invoked `B_PersistentMemory` (disabling all Evidence Controller synthesis) rather than isolating the duplicate detection module within the Evidence Controller.
5. **Statistical & Table Formatting Errors**: Pandas `groupby.agg(['mean', 'std'])` generated MultiIndex columns that corrupted CSV headers and distorted plot axes. Small-sample confidence intervals ($n=4, 6$) erroneously used asymptotic $z=1.96$ rather than Student's $t$ critical values.
6. **Visualization Overlap**: The EIS bar chart had overlapping text annotations and inverted bars due to negative delta values.

---

## 2. Intended vs. Implemented System Configurations

| Configuration | Intended Theoretical Behavior | Initial Implementation Status | Audit Finding & Defect |
| :--- | :--- | :--- | :--- |
| **`A_SingleShot`** | Stateless baseline evaluating current evidence without belief history or memory. | Implemented via `context_summary = None`. | At interaction $t$, only $E_t$ was passed; it did not receive cumulative evidence $\{E_1, \dots, E_t\}$, leading to spurious drops when $E_t$ alone was incomplete. |
| **`B_PersistentMemory`** | Remembers prior beliefs, confidence, and interaction history, but has no duplicate detection or source awareness. | Implemented via `memory.get_history_summary()`. | Memory was isolated per claim/run, but agent prompt received previous beliefs without preserving full past evidence texts. |
| **`C_EvidenceCounting`** | Evidence volume baseline tracking cumulative evidence presentations (including duplicates). | Implemented via raw counter `cumulative_count_c`. | LLM prompt did not instruct the model on how to utilize the count monitor, causing the LLM to ignore the count. |
| **`D_EPISTEME`** | Proposed evidence-aware controller tracking evidence IDs, dependencies, and novel vs duplicate facts. | Implemented via `EvidenceController`. | Over-aggressive dependency classification marked any sentence from the same page as `DEPENDENT`, suppressing valid independent evidence. |

---

## 3. Detailed Audit Findings

### Issue 1: Over-Aggressive Dependency Classification in Evidence Controller
* **File & Function:** `src/evidence_controller.py` $\to$ `classify_evidence_item()`
* **Evidence:** Lines 32–34:
  ```python
  elif page and page in self.seen_sources:
      classification = "DEPENDENT"
      explanation = "Shares page source with prior evidence. Partially correlated context."
  ```
* **Why it is a problem:** In FEVER, Wikipedia dump pages are large reference articles (e.g., `Toy_Story_2`). Distinct sentences within the same article provide distinct facts (e.g., sentence 1 describes box office earnings; sentence 2 describes the production studio and distributor). Flagging every distinct sentence from the same article as `DEPENDENT` and telling the LLM it is "partially correlated context" caused the model to discount the substantive factual content of new evidence lines (e.g., claim 112981 dropped to `UNKNOWN` 50% despite explicit textual confirmation).
* **Proposed Correction:** In FEVER, evidence items with distinct line indices or distinct fact tuples within an article provide distinct propositions. Only classify as `DEPENDENT` if the proposition is a restatement/paraphrase or exact line repeat. Genuinely distinct line assertions must be classified as `NEW`.
* **Requires Rerun:** Yes.

---

### Issue 2: Evidence Presentation at Interaction $t$ in Multi-Step Experiments
* **File & Function:** `src/experiments.py` $\to$ `run_interaction_sequence()`
* **Evidence:** Lines 77–82:
  ```python
  agent_out = evaluate_claim(
      claim_text=claim_text,
      evidence_items=incoming_evidence, # Only the current batch!
      context_summary=context_summary,
      model=model_name
  )
  ```
* **Why it is a problem:** When an experiment presents sequence $E_1 \to E_2$, the agent at interaction 2 only receives $E_2$ in `evidence_items`. In FEVER, multiple claims require composite evidence ($E_1$ AND $E_2$). If $E_1$ is displaced from the evidence block, the agent is forced to evaluate the claim solely on $E_2$, causing an artificial confidence collapse even when cumulative evidence is stronger.
* **Proposed Correction:** Maintain both `incoming_evidence` (for classification by the controller) and cumulative evidence accessible to the agent, or provide a cumulative evidence bank in the prompt synthesis so previous factual evidence is retained.
* **Requires Rerun:** Yes.

---

### Issue 3: Inversion of Dynamic Ground Truth in Experiment 4
* **File & Function:** `src/environment.py` $\to$ `create_exp4_environment_shift()`, and `run_experiments.py` $\to$ `run_experiment_4()`
* **Evidence:** Lines 141–147 in `src/environment.py`:
  ```python
  if t < switch_interaction:
      sequence.append([copy.deepcopy(initial_evidence)])
      gt_states.append("TRUE")
  else:
      sequence.append([copy.deepcopy(shifted_evidence)])
      gt_states.append("FALSE")
  ```
* **Why it is a problem:** `gt_states` hardcodes `"TRUE"` for interactions 1–2 and `"FALSE"` for interactions 3–4, regardless of the claim's true initial label. For claims whose initial evidence refutes the claim (initial label `FALSE`), the evaluator scored correct initial predictions as incorrect (`is_correct = False`) because `gt_state` was hardcoded to `TRUE`.
* **Proposed Correction:** Define initial state ground truth dynamically based on the claim's actual initial polarity ($S_0 = \text{claim.label}$), and switch to the inverted state ($S_1 = \neg S_0$) at `switch_interaction`.
* **Requires Rerun:** Yes.

---

### Issue 4: Total Absence of Experiment 3 (Hysteresis) in Analysis & Reporting
* **File & Function:** `run_experiments.py` $\to$ `generate_tables_and_plots()`
* **Evidence:** Lines 308–485 in `run_experiments.py` generate tables and figures for Exp 1, Exp 2, Exp 4, and Ablation. There is not a single line of code analyzing or plotting `exp3_{model}_records.csv`.
* **Why it is a problem:** Step 21 (Belief hysteresis and path dependence) was completely omitted from the summary tables and figures, leaving an incomplete evaluation suite.
* **Proposed Correction:** Implement `table3_exp3_hysteresis.csv` and a corresponding figure analyzing forward vs. reverse final belief agreement, revision thresholds, and path dependence metrics.
* **Requires Rerun:** Yes (to regenerate analysis and figures).

---

### Issue 5: Improper Ablation Setup (Step 27)
* **File & Function:** `run_experiments.py` $\to$ `run_ablation_study()`
* **Evidence:** Lines 292–298:
  ```python
  recs_abl = run_interaction_sequence(
      claim_id=cid, claim_text=claim_text, evidence_sequence=seq,
      system_config="B_PersistentMemory", ground_truth=gt, model_name=model, run_id=f"ablation_no_dedup"
  )
  ```
* **Why it is a problem:** The ablation condition substituted `B_PersistentMemory`, which disables the entire Evidence Controller, its state tracking, and its prompt synthesis. This is a system-level comparison, not a component ablation. To measure the exact contribution of duplicate detection, the ablated system must run EPISTEME with `duplicate_detection_enabled = False`.
* **Proposed Correction:** Add a flag `enable_duplicate_detection: bool = True` to `EvidenceController` (or `system_config="D_EPISTEME_NoDedup"`). When disabled, the controller performs evidence synthesis but classifies repeated items as new distinct evidence.
* **Requires Rerun:** Yes.

---

### Issue 6: MultiIndex Column Duplication and Broken Summary Tables
* **File & Function:** `run_experiments.py` $\to$ `generate_tables_and_plots()`
* **Evidence:** Lines 402–404:
  ```python
  table2_eis = df_eis.groupby('system_config')[['delta_rep', 'delta_ind', 'eis']].agg(['mean', 'std']).reset_index()
  table2_eis.to_csv(table2_path, index=False)
  ```
  Resulting CSV header:
  `system_config,delta_rep,delta_rep,delta_ind,delta_ind,eis,eis`
  `,mean,std,mean,std,mean,std`
* **Why it is a problem:** Pandas creates a 2-level MultiIndex. Saving this directly to CSV produces duplicate column names, breaking downstream parsing and generating malformed tables.
* **Proposed Correction:** Flatten MultiIndex column names (e.g., `delta_rep_mean`, `delta_rep_std`, `delta_ind_mean`, `delta_ind_std`, `eis_mean`, `eis_std`) before saving.
* **Requires Rerun:** No (formatting fix in reporting).

---

### Issue 7: Small-Sample Asymptotic Approximation in Confidence Intervals
* **File & Function:** `run_experiments.py` $\to$ `generate_tables_and_plots()`
* **Evidence:** Lines 332, 343, 375, 470:
  ```python
  pivot_conf['ci95'] = 1.96 * (pivot_conf['std'] / np.sqrt(pivot_conf['count'].clip(lower=1)))
  ```
* **Why it is a problem:** For sample sizes $n=4$ or $n=6$, $z=1.96$ assumes an infinite degrees of freedom normal distribution. For $n=4$ ($df=3$), the two-tailed Student's $t$ critical value is $t_{0.025, 3} \approx 3.182$. Using 1.96 produces an artificially narrow confidence interval, violating rigorous statistical practice.
* **Proposed Correction:** Compute exact confidence intervals using `scipy.stats.t.ppf(0.975, df=n-1)` and report lower and upper bounds explicitly (`ci95_lower`, `ci95_upper`), or use paired bootstrap confidence intervals.
* **Requires Rerun:** No.

---

### Issue 8: Visualization Label Collisions and Truncation in Figures
* **File & Function:** `run_experiments.py` $\to$ `generate_tables_and_plots()`
* **Evidence:** In `fig2_exp2_eis.png`, bars with negative values had text overlapping the horizontal zero axis. In `fig4_exp4_revision_lag.png`, y-axis limits did not provide adequate padding for value labels.
* **Why it is a problem:** The figures were hard to read and did not meet publication standards.
* **Proposed Correction:** Improve plot formatting: dynamic y-limits, proper bar text placement, clean legends, and non-overlapping annotations.
* **Requires Rerun:** No.

---

## 4. Audit Checklist & Next Steps

| Phase | Task | Status |
| :--- | :--- | :--- |
| **Phase 1** | Inspect all source files, logs, tables, plots; write `initial_audit.md` | **COMPLETED** |
| **Phase 2** | Fix experimental design bugs in `src/evidence_controller.py` & `src/experiments.py` | Ready for execution |
| **Phase 3** | Correct Exp 1–4 environments, state tracking, and Exp 3 hysteresis runner | Ready for execution |
| **Phase 4** | Fix metric calculations (EIS, CED, revision lag, Student's t CIs, calibration) | Ready for execution |
| **Phase 5** | Implement genuine component ablation (`D_EPISTEME_NoDedup`) | Ready for execution |
| **Phase 6** | Expand evaluation coverage with balanced claims and fixed random seed | Ready for execution |
| **Phase 7** | Implement safe output redirection to `results/validated_pilot/` | Ready for execution |
| **Phase 8** | Regenerate publication-quality tables and figures | Ready for execution |
| **Phase 9** | Produce reproducibility manifest and final validation report | Ready for execution |
