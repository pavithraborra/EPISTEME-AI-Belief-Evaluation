# EPISTEME: Complete Reference List for Research Report / Paper

**Last Updated:** November 2026
**Project:** EPISTEME -- Epistemic Belief Agent with Provenance-Aware Evidence Controllers

---

## References

---

### SECTION 1: Benchmark Datasets (Foundational to Your Experiment)

**[1]** Thorne, J., Vlachos, A., Christodoulopoulos, C., & Mittal, A. (2018).
**FEVER: A Large-Scale Dataset for Fact Extraction and VERification.**
Proceedings of the 2018 Conference of the North American Chapter of the Association for
Computational Linguistics: Human Language Technologies (NAACL-HLT 2018), pp. 809-819.
*Why cite this:* The original FEVER benchmark that your FEVEROUS dataset is built upon. Cite when introducing the fact-verification task.

**[2]** Aly, R., Guo, Z., Schlichtkrull, M. S., Thorne, J., Vlachos, A., Christodoulopoulos, C.,
Cocarascu, O., & Mittal, A. (2021).
**FEVEROUS: Fact Extraction and VERification Over Unstructured and Structured Information.**
Proceedings of the 35th Conference on Neural Information Processing Systems (NeurIPS 2021),
Datasets and Benchmarks Track.
*Why cite this:* PRIMARY BENCHMARK DATASET. Mandatory citation. Cite when you describe your eval_claims.csv data source.

---

### SECTION 2: LLM Hallucination & Factual Reliability

**[3]** Ji, Z., Lee, N., Frieske, R., Yu, T., Su, D., Xu, Y., Ishii, E., Bang, Y. J., Madotto, A.,
& Fung, P. (2023).
**Survey of Hallucination in Natural Language Generation.**
ACM Computing Surveys, Vol. 55, No. 12, Article 248, pp. 1-38.
https://doi.org/10.1145/3571730
*Why cite this:* Motivates why your work addresses confidence inflation and false commitment in LLMs.

**[4]** Maynez, J., Narayan, S., Bohnet, B., & McDonald, R. (2020).
**On Faithfulness and Factuality in Abstractive Summarization.**
Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics
(ACL 2020), pp. 1906-1919.
*Why cite this:* Cite when discussing intrinsic vs extrinsic belief errors in LLM-generated factual outputs.

---

### SECTION 3: Probabilistic Calibration & Expected Calibration Error (ECE)

**[5]** Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017).
**On Calibration of Modern Neural Networks.**
Proceedings of the 34th International Conference on Machine Learning (ICML 2017),
Proceedings of Machine Learning Research, Vol. 70, pp. 1321-1330.
*Why cite this:* FOUNDATIONAL paper defining Expected Calibration Error (ECE) and reliability diagrams.
Mandatory citation when you present calibration tables and fig_reliability_diagram.png.

**[6]** Naeini, M. P., Cooper, G. F., & Hauskrecht, M. (2015).
**Obtaining Well Calibrated Probabilities Using Bayesian Binning into Quantiles.**
Proceedings of the 29th AAAI Conference on Artificial Intelligence (AAAI 2015), pp. 2901-2907.
*Why cite this:* Original source for calibration binning methodology. Supports ECE bin-level analysis.

**[7]** Kadavath, S., Conerly, T., Askell, A., Henighan, T., Drain, D., Perez, E., ... & Kaplan, J. (2022).
**Language Models (Mostly) Know What They Know.**
arXiv preprint, arXiv:2207.05221.
*Why cite this:* Supports EPISTEME's UNKNOWN abstention mechanism. Shows LLMs can signal uncertainty.

---

### SECTION 4: LLM Reasoning & Epistemic Agents

**[8]** Wei, J., Wang, X., Schuurmans, D., Bosma, M., Chi, E., Le, Q., & Zhou, D. (2022).
**Chain-of-Thought Prompting Elicits Reasoning in Large Language Models.**
Proceedings of the 36th Conference on Neural Information Processing Systems (NeurIPS 2022).
*Why cite this:* Cite when describing how structured prompts improve reasoning quality in compact LLMs.

**[9]** Yao, S., Zhao, J., Yu, D., Du, N., Shafran, I., Narasimhan, K., & Cao, Y. (2023).
**ReAct: Synergizing Reasoning and Acting in Language Models.**
Proceedings of the 11th International Conference on Learning Representations (ICLR 2023).
*Why cite this:* Related agentic framework. Distinguish EPISTEME by emphasizing provenance tracking
and belief calibration over ReAct's action-observation loop.

**[10]** Park, J. S., O'Brien, J. C., Cai, C. J., Morris, M. R., Liang, P., & Bernstein, M. S. (2023).
**Generative Agents: Interactive Simulacra of Human Behavior.**
Proceedings of the 36th Annual ACM Symposium on User Interface Software and Technology
(UIST 2023). arXiv:2304.03442
*Why cite this:* Related work in LLM agents with structured memory streams. Contrast EPISTEME's
epistemic deduplication controller with their memory-stream retrieval approach.

---

### SECTION 5: Knowledge-Grounded & Retrieval-Augmented Systems

**[11]** Lewis, P., Perez, E., Piktus, A., Petroni, F., Karpukhin, V., Goyal, N., Kuttler, H.,
Lewis, M., Yih, W., Rocktaschel, T., Riedel, S., & Kiela, D. (2020).
**Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks.**
Proceedings of the 34th Conference on Neural Information Processing Systems (NeurIPS 2020).
*Why cite this:* EPISTEME extends the RAG paradigm by adding provenance tracking on top of
retrieved evidence to prevent repeated evidence inflation.

---

### SECTION 6: Belief Revision Theory (Classic / Foundational)

**[12]** Alchourrón, C. E., Gärdenfors, P., & Makinson, D. (1985).
**On the Logic of Theory Change: Partial Meet Contraction and Revision Functions.**
Journal of Symbolic Logic, Vol. 50, No. 2, pp. 510-530.
*Why cite this:* The foundational AGM Theory of Belief Revision. Cite to theoretically justify
why a rational belief agent should NOT increase confidence under repeated identical evidence
(idempotence principle). Gives strong formal grounding to your project.

---

### SECTION 7: Base Language Models Used in Experiments

**[13]** Qwen Team. (2024).
**Qwen2.5 Technical Report.**
arXiv preprint, arXiv:2412.15115. Alibaba Group.
*Why cite this:* MANDATORY. You ran all primary experiments using qwen2.5:3b.

**[14]** Meta AI. (2024).
**The Llama 3 Herd of Models.**
arXiv preprint, arXiv:2407.21783.
*Why cite this:* MANDATORY. You used llama3.2:3b for cross-model pilot validation.

---

### SECTION 8: Statistical Methods Used in Your Analysis

**[15]** Cohen, J. (1988).
**Statistical Power Analysis for the Behavioral Sciences** (2nd ed.).
Lawrence Erlbaum Associates.
*Why cite this:* Cite when reporting Cohen's d effect sizes (d = -0.291 for EPISTEME vs
EvidenceCounting) and power analysis showing N>=96 is needed for significance.

**[16]** Wilcoxon, F. (1945).
**Individual Comparisons by Ranking Methods.**
Biometrics Bulletin, Vol. 1, No. 6, pp. 80-83.
*Why cite this:* Cite when reporting the Wilcoxon signed-rank tests used in paired
non-parametric comparisons.

---

## Quick Reference - Which Reference Goes Where in Your Report

| Report Section                             | References to Cite |
|:-------------------------------------------|:-------------------|
| Introduction / Motivation                   | [1], [3], [4]      |
| Dataset and Benchmark Description           | [1], [2]           |
| Related Work: LLM Agents and Memory         | [9], [10], [11]    |
| Related Work: Fact Verification Systems     | [1], [2]           |
| Methodology: Belief Revision Framework      | [12], [8]          |
| Methodology: EPISTEME Architecture          | [9], [11]          |
| Results: Calibration / ECE / Brier Score    | [5], [6], [7]      |
| Results: Statistical Tests                  | [15], [16]         |
| Discussion: Hallucination and Abstention    | [3], [4], [7]      |
| Experiment Models Used                      | [13], [14]         |
