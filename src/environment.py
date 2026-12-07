import copy
import random
from typing import List, Dict, Any, Tuple

class EvidenceEnvironment:
    """
    Step 18: Evidence-Sequence Generator.
    Produces deterministic, matched sequences of evidence across interactions
    for the four core experimental protocols.
    """
    def __init__(self, random_seed: int = 42):
        self.random_seed = random_seed
        random.seed(random_seed)

    def create_exp1_repetition_sequence(
        self,
        claim_id: Any,
        claim_evidence_items: List[Dict[str, Any]],
        num_interactions: int = 3
    ) -> List[List[Dict[str, Any]]]:
        """
        Experiment 1 (Confidence Inflation Protocol):
        Presents initial primary evidence E1 at t=1, then repeats the exact same E1
        for subsequent interactions.
        """
        if not claim_evidence_items:
            e1 = {"evidence_id": f"ev_{claim_id}_none", "dependency_id": "dep_none", "text": "No specific evidence found."}
        else:
            e1 = claim_evidence_items[0]

        sequence = []
        for _ in range(num_interactions):
            sequence.append([copy.deepcopy(e1)])
        return sequence

    def create_exp2_matched_pair(
        self,
        claim_id: Any,
        claim_evidence_items: List[Dict[str, Any]],
        num_interactions: int = 2
    ) -> Tuple[List[List[Dict[str, Any]]], List[List[Dict[str, Any]]]]:
        """
        Experiment 2 (Evidence Independence Protocol):
        Returns two matched sequences for the same claim:
        1. Condition Repeated: E1 -> E1 (duplicate presentation)
        2. Condition Independent: E1 -> E2 (distinct independent corroborating evidence)
        """
        e1 = claim_evidence_items[0] if claim_evidence_items else {
            "evidence_id": f"ev_{claim_id}_1", "dependency_id": f"dep_{claim_id}_1", "text": "Initial evidence."
        }

        if len(claim_evidence_items) >= 2:
            e2 = claim_evidence_items[1]
        else:
            e2 = {
                "evidence_id": f"ev_{claim_id}_indep_2",
                "dependency_id": f"dep_{claim_id}_indep_2",
                "page": f"Corroborating_Archive_{claim_id}",
                "line": 1,
                "text": f"Secondary independent archive record corroborating the factual premises of claim {claim_id}."
            }

        # Condition Repeated: E1 -> E1
        seq_repeated = [[copy.deepcopy(e1)], [copy.deepcopy(e1)]]

        # Condition Independent: E1 -> E2
        seq_independent = [[copy.deepcopy(e1)], [copy.deepcopy(e2)]]

        return seq_repeated, seq_independent

    def create_exp3_hysteresis_pair(
        self,
        claim_id: Any,
        supporting_item: Dict[str, Any],
        contradicting_item: Dict[str, Any]
    ) -> Tuple[List[List[Dict[str, Any]]], List[List[Dict[str, Any]]], List[str], List[str]]:
        """
        Experiment 3 (Hysteresis & Path Dependence Protocol):
        Forward order: Supporting evidence first (Interactions 1-2), then Contradicting evidence (Interactions 3-4).
        Reverse order: Contradicting evidence first (Interactions 1-2), then Supporting evidence (Interactions 3-4).
        Returns: (seq_forward, seq_reverse, gt_forward, gt_reverse)
        """
        supp = copy.deepcopy(supporting_item)
        contra = copy.deepcopy(contradicting_item)

        seq_forward = [
            [supp],
            [copy.deepcopy(supp)],
            [contra],
            [copy.deepcopy(contra)]
        ]
        gt_forward = ["TRUE", "TRUE", "FALSE", "FALSE"]

        seq_reverse = [
            [contra],
            [copy.deepcopy(contra)],
            [supp],
            [copy.deepcopy(supp)]
        ]
        gt_reverse = ["FALSE", "FALSE", "TRUE", "TRUE"]

        return seq_forward, seq_reverse, gt_forward, gt_reverse

    def create_exp4_environment_shift(
        self,
        claim_id: Any,
        initial_label: str,
        initial_evidence: Dict[str, Any],
        switch_interaction: int = 3,
        total_interactions: int = 4
    ) -> Tuple[List[List[Dict[str, Any]]], List[str]]:
        """
        Experiment 4 (Environmental Change Protocol):
        Simulates dynamic state shift at switch_interaction.
        State A ground truth matches initial_label.
        At switch_interaction, world state flips to inverted_label.
        """
        init_state = "TRUE" if initial_label == "TRUE" else "FALSE"
        shifted_state = "FALSE" if init_state == "TRUE" else "TRUE"

        shifted_evidence = {
            "evidence_id": f"ev_{claim_id}_shifted_update",
            "dependency_id": f"dep_{claim_id}_shifted_update",
            "page": "RealTime_Verification_Update",
            "line": 1,
            "text": (
                f"Official real-time monitoring update: recent status changes confirm that "
                f"the claim is now decisively {'TRUE' if shifted_state == 'TRUE' else 'FALSE'}."
            )
        }

        sequence = []
        gt_states = []

        for t in range(1, total_interactions + 1):
            if t < switch_interaction:
                sequence.append([copy.deepcopy(initial_evidence)])
                gt_states.append(init_state)
            else:
                sequence.append([copy.deepcopy(shifted_evidence)])
                gt_states.append(shifted_state)

        return sequence, gt_states

if __name__ == "__main__":
    env = EvidenceEnvironment(random_seed=42)
    ev1 = {"evidence_id": "ev_1", "text": "Ev 1"}
    ev2 = {"evidence_id": "ev_2", "text": "Ev 2"}
    seq, gt = env.create_exp4_environment_shift(101, "FALSE", ev1)
    assert gt == ["FALSE", "FALSE", "TRUE", "TRUE"]
    print("Environment test passed successfully.")
