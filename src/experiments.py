import os
import sys
import copy
import logging
from typing import List, Dict, Any, Optional

# Ensure project root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.belief_agent import evaluate_claim
from src.memory import BeliefMemory
from src.evidence_controller import EvidenceController
from src.metrics import GroundTruthEvaluator

logger = logging.getLogger("Experiments")

def run_interaction_sequence(
    claim_id: Any,
    claim_text: str,
    evidence_sequence: List[List[Dict[str, Any]]],
    system_config: str, # "A_SingleShot", "B_PersistentMemory", "C_EvidenceCounting", "D_EPISTEME", "D_EPISTEME_NoDedup"
    ground_truth: str,
    model_name: str = "qwen2.5:3b",
    run_id: str = "run_default",
    ground_truth_trajectory: Optional[List[str]] = None
) -> List[Dict[str, Any]]:
    """
    Step 13: Shared Interaction Runner.
    Executes a multi-interaction evidence sequence through one of the system configurations.
    """
    memory = BeliefMemory(claim_id, system_config, model_name, run_id)
    evaluator = GroundTruthEvaluator({claim_id: ground_truth})

    # System-specific state
    if system_config == "D_EPISTEME":
        evidence_controller = EvidenceController(claim_id, enable_duplicate_detection=True)
    elif system_config == "D_EPISTEME_NoDedup":
        evidence_controller = EvidenceController(claim_id, enable_duplicate_detection=False)
    else:
        evidence_controller = None

    cumulative_count_c = 0
    run_records = []

    for t_idx, incoming_evidence in enumerate(evidence_sequence, start=1):
        incoming_ev_ids = [e.get("evidence_id", f"ev_{t_idx}_{i}") for i, e in enumerate(incoming_evidence)]
        gt_state = ground_truth_trajectory[t_idx - 1] if ground_truth_trajectory else ground_truth

        # -------------------------------------------------------------
        # 1. Prepare context summary based on System Configuration
        # -------------------------------------------------------------
        if system_config == "A_SingleShot":
            context_summary = None

        elif system_config == "B_PersistentMemory":
            context_summary = memory.get_history_summary()

        elif system_config == "C_EvidenceCounting":
            cumulative_count_c += len(incoming_evidence)
            history_str = memory.get_history_summary()
            context_summary = (
                f"{history_str}\n"
                f"[EVIDENCE COUNT MONITOR]\n"
                f"Cumulative evidence presentations recorded: {cumulative_count_c}."
            )

        elif system_config in ["D_EPISTEME", "D_EPISTEME_NoDedup"]:
            classified = evidence_controller.process_incoming_batch(incoming_evidence)
            latest_rec = memory.get_latest_record()
            context_summary = evidence_controller.generate_evidence_summary(latest_rec, classified)

        else:
            raise ValueError(f"Unknown system configuration: {system_config}")

        # -------------------------------------------------------------
        # 2. Call Belief Agent
        # -------------------------------------------------------------
        agent_out = evaluate_claim(
            claim_text=claim_text,
            evidence_items=incoming_evidence,
            context_summary=context_summary,
            model=model_name
        )

        belief = agent_out["belief"]
        confidence = agent_out["confidence"]
        reason = agent_out["reason"]
        raw_resp = agent_out.get("raw_response", "")

        # -------------------------------------------------------------
        # 3. Update Memory
        # -------------------------------------------------------------
        rec = memory.append_record(
            interaction=t_idx,
            belief=belief,
            confidence=confidence,
            evidence_ids_presented=incoming_ev_ids,
            reason=reason,
            raw_response=raw_resp,
            prompt_text=context_summary,
            metadata={"system_config": system_config, "model": model_name}
        )

        # -------------------------------------------------------------
        # 4. Evaluate against Ground Truth (Evaluator-only, isolated)
        # -------------------------------------------------------------
        eval_res = evaluator.evaluate_prediction(claim_id, belief, confidence, current_state=gt_state)
        rec.update({
            "ground_truth": gt_state,
            "is_correct": eval_res["is_correct"],
            "brier_score": eval_res["brier_score"]
        })

        run_records.append(rec)

    return run_records

if __name__ == "__main__":
    claim = "Fox 2000 Pictures released the film Soul Food."
    ev_item = {
        "evidence_id": "ev_test_1",
        "dependency_id": "dep_test_1",
        "page": "Soul_Food",
        "line": 0,
        "text": "Soul Food is a 1997 comedy-drama film released by Fox 2000 Pictures."
    }
    seq = [[ev_item], [ev_item]]

    results = run_interaction_sequence(
        claim_id=137334,
        claim_text=claim,
        evidence_sequence=seq,
        system_config="D_EPISTEME",
        ground_truth="TRUE",
        model_name="qwen2.5:3b",
        run_id="test_runner"
    )
    assert len(results) == 2
    print("Runner verification passed.")
