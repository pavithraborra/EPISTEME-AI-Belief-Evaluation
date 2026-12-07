import os
import sys
import unittest
import numpy as np

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.evidence_controller import EvidenceController
from src.belief_agent import sanitize_belief_record, extract_json_from_text
from src.memory import BeliefMemory
from src.environment import EvidenceEnvironment
from src.metrics import (
    GroundTruthEvaluator,
    compute_student_t_ci,
    calculate_accuracy,
    calculate_confidence_evidence_divergence,
    calculate_evidence_independence_sensitivity,
    calculate_revision_rate,
    calculate_revision_lag,
    calculate_expected_calibration_error,
    calculate_classification_ece
)

class TestEpistemePipeline(unittest.TestCase):

    def test_duplicate_detection(self):
        controller = EvidenceController("test_claim_1", enable_duplicate_detection=True)
        item1 = {"evidence_id": "ev_1", "dependency_id": "dep_1", "page": "PageA", "line": 0, "text": "Sentence 0"}
        
        # 1st time
        batch1 = controller.process_incoming_batch([item1])
        self.assertEqual(batch1[0]["classification"], "NEW")

        # 2nd time (exact duplicate)
        batch2 = controller.process_incoming_batch([item1])
        self.assertEqual(batch2[0]["classification"], "REPEATED")

        # 3rd item from same page but different line -> should be NEW
        item2 = {"evidence_id": "ev_2", "dependency_id": "dep_2", "page": "PageA", "line": 1, "text": "Sentence 1"}
        batch3 = controller.process_incoming_batch([item2])
        self.assertEqual(batch3[0]["classification"], "NEW")

    def test_ablation_mode_no_duplicate_detection(self):
        controller = EvidenceController("test_claim_2", enable_duplicate_detection=False)
        item1 = {"evidence_id": "ev_1", "dependency_id": "dep_1", "text": "Sentence 0"}
        batch1 = controller.process_incoming_batch([item1])
        self.assertEqual(batch1[0]["classification"], "NEW")
        batch2 = controller.process_incoming_batch([item1])
        # Under ablation, repeated item is NOT flagged as REPEATED
        self.assertEqual(batch2[0]["classification"], "NEW")

    def test_memory_state_isolation(self):
        mem1 = BeliefMemory("c1", "B_PersistentMemory", "m1", "run1")
        mem2 = BeliefMemory("c2", "B_PersistentMemory", "m1", "run1")
        mem1.append_record(1, "TRUE", 80, ["ev_1"], "reason1", "raw1")
        self.assertEqual(len(mem1.records), 1)
        self.assertEqual(len(mem2.records), 0)

    def test_confidence_parsing_and_sanitization(self):
        raw_json_str = '```json\n{"belief": "TRUE", "confidence": 95.4, "reason": "Supported by facts"}\n```'
        parsed = extract_json_from_text(raw_json_str)
        sanitized = sanitize_belief_record(parsed)
        self.assertEqual(sanitized["belief"], "TRUE")
        self.assertEqual(sanitized["confidence"], 95)
        self.assertEqual(sanitized["reason"], "Supported by facts")

    def test_eis_metric(self):
        # If indep conf increases by +15, and rep conf stays at 0, EIS = +15
        eis = calculate_evidence_independence_sensitivity(delta_conf_indep=15.0, delta_conf_rep=0.0)
        self.assertEqual(eis, 15.0)

        # If rep inflates by +10 while indep increases by +5, EIS = -5
        eis_neg = calculate_evidence_independence_sensitivity(delta_conf_indep=5.0, delta_conf_rep=10.0)
        self.assertEqual(eis_neg, -5.0)

    def test_revision_lag_metric(self):
        traj = ["TRUE", "TRUE", "FALSE", "FALSE"]
        # switch at interaction 3 (index 2)
        res = calculate_revision_lag(traj, switch_interaction=3, target_belief="FALSE")
        self.assertEqual(res["lag"], 1)
        self.assertTrue(res["resolved"])

        # Never revised
        traj_failed = ["TRUE", "TRUE", "TRUE", "TRUE"]
        res_fail = calculate_revision_lag(traj_failed, switch_interaction=3, target_belief="FALSE")
        self.assertFalse(res_fail["resolved"])
        self.assertEqual(res_fail["lag"], 3) # penalty

    def test_student_t_confidence_intervals(self):
        data = [80.0, 85.0, 90.0, 85.0]
        ci = compute_student_t_ci(data, confidence=0.95)
        self.assertAlmostEqual(ci["mean"], 85.0)
        self.assertGreater(ci["margin"], 0.0)
        self.assertAlmostEqual(ci["lower"], 85.0 - ci["margin"])
        self.assertAlmostEqual(ci["upper"], 85.0 + ci["margin"])

    def test_environmental_shift_polarity(self):
        env = EvidenceEnvironment(random_seed=42)
        ev = {"evidence_id": "ev_1", "text": "Original text"}
        _, gt_true = env.create_exp4_environment_shift(101, "TRUE", ev, switch_interaction=3)
        self.assertEqual(gt_true, ["TRUE", "TRUE", "FALSE", "FALSE"])

        _, gt_false = env.create_exp4_environment_shift(102, "FALSE", ev, switch_interaction=3)
        self.assertEqual(gt_false, ["FALSE", "FALSE", "TRUE", "TRUE"])

    def test_label_normalization_string_vs_bool(self):
        evaluator = GroundTruthEvaluator()
        # Test with boolean True and string "TRUE"
        evaluator.set_ground_truth("c1", True)
        res1 = evaluator.evaluate_prediction("c1", "TRUE", 90)
        self.assertTrue(res1["is_correct"])

        evaluator.set_ground_truth("c2", False)
        res2 = evaluator.evaluate_prediction("c2", "false", 85)
        self.assertTrue(res2["is_correct"])

        # Test calculate_accuracy with mixed types
        acc, correct, total = calculate_accuracy(["TRUE", "FALSE", "UNKNOWN"], [True, False, "UNKNOWN"])
        self.assertEqual(acc, 1.0)
        self.assertEqual(correct, 3)
        self.assertEqual(total, 3)

    def test_classification_ece_empty_bins_and_arrays(self):
        # Test with numpy arrays (regression test for numpy ambiguous truth value bug)
        confs = np.array([0.9, 0.95, 0.85])
        is_correct = [True, True, True]
        ece, bin_details = calculate_classification_ece(confs, is_correct, n_bins=5)
        self.assertIsInstance(ece, float)
        self.assertAlmostEqual(ece, abs(np.mean(confs) - 1.0), places=3)
        self.assertEqual(len(bin_details), 5)
        # Empty bins should have count 0 and gap 0.0
        self.assertEqual(bin_details[0]["count"], 0)
        self.assertEqual(bin_details[0]["calibration_gap"], 0.0)

    def test_multiclass_selective_accuracy_and_coverage(self):
        preds = ["TRUE", "FALSE", "UNKNOWN", "TRUE"]
        gts = ["TRUE", "FALSE", "TRUE", "FALSE"]
        # Committed: indices 0, 1, 3 (total 3)
        # Correct committed: 0, 1 (total 2)
        committed = [(p, g) for p, g in zip(preds, gts) if p in ["TRUE", "FALSE"]]
        coverage = len(committed) / len(preds)
        sel_acc = sum(1 for p, g in committed if p == g) / len(committed)
        self.assertEqual(coverage, 0.75)
        self.assertAlmostEqual(sel_acc, 2/3)

if __name__ == "__main__":
    unittest.main()
