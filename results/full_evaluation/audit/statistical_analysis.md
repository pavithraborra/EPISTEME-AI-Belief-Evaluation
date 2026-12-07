# EPISTEME Audit: Statistical Analysis & Hypothesis Testing

**Date:** 2026-10-29  
**Auditor:** Statistical Audit & Experimental Validation Team  
**Evaluation Scope:** Hypothesis Testing, Paired Statistics, Effect Sizes, and Statistical Power  

---

## 1. Summary of Formal Hypothesis Tests

| Hypothesis | Test Description | Sample Size | Primary Statistic | $p$-value | Effect Size (Cohen's $d$) | Empirical Verdict |
| :--- | :--- | :---: | :--- | :---: | :---: | :--- |
| **H1: Duplicate Resistance** | Paired $t$-test & Wilcoxon test of final confidence ($t=3$) between `D_EPISTEME` and baselines under repeated evidence. | $N=16$ matched pairs | D vs C: Diff $=-6.88\%$, $t(15)=-1.166$, $W=1.0$ | $p_t = 0.2618$<br>$p_W = 0.1306$ | $d = -0.291$ (Small-to-moderate) | **Directionally Supported, Statistically Inconclusive** at $\alpha=0.05$. |
| **H2: Evidence Independence** | Paired difference of EIS between `D_EPISTEME` and baselines. | $N=12$ matched claims | EIS: $D=-2.50\%$, $C=0.00\%$, $A=-10.83\%$ | CIs span zero | Near zero | **Unsupported** on 3B models (EIS is non-positive across all systems). |
| **H3: Order Invariance (Hysteresis)** | Belief agreement rate under forward vs. reversed evidence sequences. | $N=8$ matched claims | Order Agreement: $D=37.5\%$ vs $B=25.0\%$, $C=12.5\%$, $A=0.0\%$ | N/A (Small sample) | Directionally positive | **Directionally Supported, Exploratory**; sample size limits generalizability. |
| **H4: Environmental Belief Revision** | Post-shift revision lag and resolution rate following state change at $t=3$. | $N=8$ matched claims | Resolution Rate: $62.5\%$ for all systems. Resolved lag: $D=1.0$ vs $B=1.2$ | N/A | Small difference | **Partially Inconclusive** (all systems resolve 5/8; memory exhibits slight lag 1.2 vs 1.0). |
| **H5: Deduplication Mechanism Contribution** | Ablation comparison: `EPISTEME_Full` vs `EPISTEME_NoDuplicateDetection`. | $N=8$ matched claims | Trajectory: Full drops $68.75\% \to 62.50\%$; Ablation stays flat $62.5\% \to 62.5\%$ | N/A | Observable downward adjustment | **Mechanistically Verified**, exploratory sample. |

---

## 2. Detailed Paired Statistical Tests on Final Interaction ($t=3$)

Matched claim-level paired comparisons were conducted for Experiment 1 on the 16 held-out evaluation claims:

### 2.1 `D_EPISTEME` vs. `A_SingleShot`
* **Mean Final Confidence:** $D = 75.00\%$, $A = 75.62\%$
* **Mean Difference ($D - A$):** $-0.62\%$ (95% CI: $[-9.42\%, +8.18\%]$)
* **Paired $t$-test:** $t(15) = -0.151$, $p = 0.8817$
* **Wilcoxon Signed-Rank Test:** $W = 1.0$, $p = 0.6547$
* **Cohen's $d$ Effect Size:** $-0.038$
* **Interpretation:** Negligible difference. `A_SingleShot` does not maintain belief memory across interactions, so it cannot accumulate duplicate inflation, matching EPISTEME's suppressed confidence.

### 2.2 `D_EPISTEME` vs. `B_PersistentMemory`
* **Mean Final Confidence:** $D = 75.00\%$, $B = 80.62\%$
* **Mean Difference ($D - B$):** $-5.62\%$ (95% CI: $[-17.13\%, +5.89\%]$)
* **Paired $t$-test:** $t(15) = -1.042$, $p = 0.3139$
* **Wilcoxon Signed-Rank Test:** $W = 2.0$, $p = 0.2693$
* **Cohen's $d$ Effect Size:** $-0.261$
* **Interpretation:** Persistent memory without deduplication trends toward higher confidence ($+5.62\%$). Although the effect size is small-to-moderate ($d=-0.261$), the sample size ($N=16$) yields insufficient power to achieve statistical significance at $\alpha=0.05$.

### 2.3 `D_EPISTEME` vs. `C_EvidenceCounting`
* **Mean Final Confidence:** $D = 75.00\%$, $C = 81.88\%$
* **Mean Difference ($D - C$):** $-6.88\%$ (95% CI: $[-19.45\%, +5.69\%]$)
* **Paired $t$-test:** $t(15) = -1.166$, $p = 0.2618$
* **Wilcoxon Signed-Rank Test:** $W = 1.0$, $p = 0.1306$
* **Cohen's $d$ Effect Size:** $-0.291$
* **Interpretation:** Naive counting baseline shows highest confidence inflation under repeated presentations ($+6.25\%$). `D_EPISTEME` is $6.88\%$ lower on average. The non-parametric Wilcoxon test shows $p = 0.1306$, approaching marginal significance, but remains inconclusive under standard two-tailed $\alpha=0.05$.

---

## 3. Power Analysis & Sample Size Constraints

* **Observed Standard Deviation of Paired Differences:**
  - $s_D \approx 23.5\%$ in final confidence difference.
* **Statistical Power at $N=16$:**
  - For an observed effect size of $d \approx 0.29$, post-hoc statistical power at $\alpha=0.05$ (two-tailed) is approximately **$19\%$**.
  - To detect an effect size of $d = 0.29$ with standard $80\%$ power at $\alpha = 0.05$, a minimum sample size of **$N \ge 96$ claims** would be required.
* **Auditor Recommendation:**
  - In all reporting, avoid declaring that EPISTEME "proves superiority" or achieves "statistically significant separation" on Exp 1.
  - Characterize findings as **directionally consistent with theoretical expectations (effect size $d = -0.29$) but underpowered for definitive statistical rejection of the null hypothesis**.
