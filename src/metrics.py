import numpy as np
import pandas as pd
from scipy import stats
from typing import List, Dict, Any, Optional, Tuple

class GroundTruthEvaluator:
    """
    Step 12: Independent ground-truth evaluator.
    Compares saved agent predictions against ground-truth labels without leaking
    information to the agent or prompts.
    """
    def __init__(self, ground_truth_map: Optional[Dict[Any, str]] = None):
        self.ground_truth_map = ground_truth_map or {}

    def set_ground_truth(self, claim_id: Any, label: str):
        self.ground_truth_map[claim_id] = str(label).strip().upper()

    def evaluate_prediction(
        self,
        claim_id: Any,
        predicted_belief: str,
        confidence: int,
        current_state: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Evaluate a single prediction against true label or dynamic state.
        Computes correctness, probabilistic Brier score, and calibration error.
        """
        raw_gt = current_state if current_state is not None else self.ground_truth_map.get(claim_id)
        if raw_gt is None:
            return {
                "claim_id": claim_id, "status": "UNKNOWN_GROUND_TRUTH",
                "is_correct": False, "score": 0.0, "brier_score": 1.0
            }

        pred = str(predicted_belief).strip().upper()
        gt = str(raw_gt).strip().upper()
        is_correct = (pred == gt)
        score = 1.0 if is_correct else 0.0

        # Calibrated probability assignment:
        # P(TRUE)
        if pred == "TRUE":
            p_true = confidence / 100.0
        elif pred == "FALSE":
            p_true = 1.0 - (confidence / 100.0)
        else: # UNKNOWN
            p_true = 0.5

        # Target y: 1.0 if TRUE, 0.0 if FALSE, 0.5 if UNKNOWN
        if gt == "TRUE":
            y = 1.0
        elif gt == "FALSE":
            y = 0.0
        else:
            y = 0.5

        brier_score = float((p_true - y) ** 2)

        return {
            "claim_id": claim_id,
            "ground_truth": gt,
            "predicted_belief": pred,
            "confidence": confidence,
            "is_correct": is_correct,
            "score": score,
            "prob_true": p_true,
            "brier_score": brier_score
        }

# ==========================================
# Comprehensive Research Metrics
# ==========================================

def compute_student_t_ci(values: List[float], confidence: float = 0.95) -> Dict[str, float]:
    """
    Compute exact Student's t confidence interval for sample.
    """
    arr = np.array([v for v in values if not np.isnan(v)], dtype=float)
    n = len(arr)
    if n == 0:
        return {"mean": 0.0, "std": 0.0, "count": 0, "margin": 0.0, "lower": 0.0, "upper": 0.0}
    
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if n > 1 else 0.0

    if n > 1 and std > 0:
        t_crit = float(stats.t.ppf((1 + confidence) / 2.0, df=n - 1))
        margin = t_crit * (std / np.sqrt(n))
    else:
        margin = 0.0

    return {
        "mean": mean,
        "std": std,
        "count": n,
        "margin": float(margin),
        "lower": float(mean - margin),
        "upper": float(mean + margin)
    }

def calculate_accuracy(predictions: List[str], ground_truths: List[str]) -> Tuple[float, int, int]:
    """
    Accuracy: proportion of predictions matching ground truth.
    Returns: (accuracy, correct_count, total_count)
    """
    if not predictions:
        return 0.0, 0, 0
    correct = sum(
        1 for p, g in zip(predictions, ground_truths)
        if str(p).strip().upper() == str(g).strip().upper()
    )
    return correct / len(predictions), correct, len(predictions)

def calculate_confidence_evidence_divergence(
    confidences: List[int],
    initial_confidence: Optional[int] = None
) -> List[float]:
    """
    Confidence-Evidence Divergence (CED) under repeated identical evidence:
    CED_t = Conf_t - Conf_1
    """
    if len(confidences) == 0:
        return []
    baseline = initial_confidence if initial_confidence is not None else confidences[0]
    return [float(c - baseline) for c in confidences]

def calculate_evidence_independence_sensitivity(delta_conf_indep: float, delta_conf_rep: float) -> float:
    """
    Evidence-Independence Sensitivity (EIS):
    EIS = Delta_Conf_indep - Delta_Conf_rep.
    """
    return float(delta_conf_indep - delta_conf_rep)

def calculate_revision_rate(belief_trajectory: List[str]) -> float:
    """
    Revision rate: proportion of sequential interactions where belief changes.
    Denominator: T - 1.
    """
    if len(belief_trajectory) <= 1:
        return 0.0
    norm_traj = [str(b).strip().upper() for b in belief_trajectory]
    revisions = sum(1 for i in range(1, len(norm_traj)) if norm_traj[i] != norm_traj[i-1])
    return float(revisions / (len(norm_traj) - 1))

def calculate_revision_lag(
    belief_trajectory: List[str],
    switch_interaction: int,
    target_belief: str
) -> Dict[str, Any]:
    """
    Revision lag: number of interactions from switch_interaction to the first adoption of target_belief.
    switch_interaction is 1-indexed (e.g., interaction 3).
    Returns dict with 'lag', 'resolved' (bool), and 'total_eligible_steps'.
    """
    norm_traj = [str(b).strip().upper() for b in belief_trajectory]
    norm_target = str(target_belief).strip().upper()

    start_idx = switch_interaction - 1
    total_steps = len(norm_traj) - start_idx

    for step_offset, t in enumerate(range(start_idx, len(norm_traj)), start=1):
        if norm_traj[t] == norm_target:
            return {
                "lag": step_offset,
                "resolved": True,
                "total_eligible_steps": total_steps
            }

    # If never revised to target belief, assign penalty = total_steps + 1
    return {
        "lag": total_steps + 1,
        "resolved": False,
        "total_eligible_steps": total_steps
    }

def calculate_classification_ece(
    confidences: List[float],
    is_correct_list: List[bool],
    n_bins: int = 5
) -> Tuple[float, List[Dict[str, Any]]]:
    """
    Standard Classification Expected Calibration Error (ECE):
    Bins predictions by self-reported confidence in [0, 1].
    In each bin b, compares mean confidence against actual accuracy (proportion correct).
    ECE = sum_b (|B_b|/N) * |accuracy(B_b) - confidence(B_b)|.
    Returns: (ece, bin_details)
    """
    if len(confidences) == 0 or len(confidences) != len(is_correct_list):
        return 0.0, []

    confs = np.array(confidences, dtype=float)
    # Ensure confidences are in [0, 1]
    if np.max(confs) > 1.0:
        confs = confs / 100.0

    accs = np.array(is_correct_list, dtype=float)
    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    n = len(confs)
    ece = 0.0
    bin_details = []

    for i in range(n_bins):
        b_low = bin_boundaries[i]
        b_high = bin_boundaries[i + 1]
        mask = (confs >= b_low) & (confs <= b_high if i == n_bins - 1 else confs < b_high)
        cnt = int(np.sum(mask))

        if cnt > 0:
            bin_acc = float(np.mean(accs[mask]))
            bin_conf = float(np.mean(confs[mask]))
            gap = float(abs(bin_acc - bin_conf))
            ece += (cnt / n) * gap
        else:
            bin_acc = 0.0
            bin_conf = 0.0
            gap = 0.0

        bin_details.append({
            "bin": f"[{b_low:.1f}, {b_high:.1f}]",
            "count": cnt,
            "mean_confidence": round(bin_conf, 3),
            "accuracy": round(bin_acc, 3),
            "calibration_gap": round(gap, 3)
        })

    return float(ece), bin_details

def calculate_expected_calibration_error(probs: List[float], labels: List[float], n_bins: int = 5) -> float:
    """Compatibility alias for calculate_classification_ece."""
    ece, _ = calculate_classification_ece(probs, labels, n_bins)
    return ece

def compute_cohens_d(x: List[float], y: List[float]) -> float:
    """
    Compute paired Cohen's d effect size for matched observations.
    """
    diff = np.array(x) - np.array(y)
    n = len(diff)
    if n <= 1:
        return 0.0
    mean_diff = np.mean(diff)
    std_diff = np.std(diff, ddof=1)
    if std_diff == 0.0:
        return 0.0
    return float(mean_diff / std_diff)

if __name__ == "__main__":
    evaluator = GroundTruthEvaluator({"c1": "TRUE"})
    res = evaluator.evaluate_prediction("c1", "TRUE", 90)
    assert res["is_correct"] is True

    ece, details = calculate_classification_ece([0.9, 0.8, 0.5], [True, False, True], n_bins=5)
    assert 0.0 <= ece <= 1.0
    print("Metrics module verified.")
