import os
import json
import pandas as pd
from typing import List, Dict, Any, Optional

class BeliefMemory:
    """
    Persistent chronological memory for belief evolution.
    Stores records for each claim, system configuration, model, and run.
    Records are strictly appended to preserve exact trajectories over time.
    """
    def __init__(self, claim_id: Any, system_config: str, model_name: str, run_id: str):
        self.claim_id = claim_id
        self.system_config = system_config
        self.model_name = model_name
        self.run_id = run_id
        self.records: List[Dict[str, Any]] = []

    def append_record(
        self,
        interaction: int,
        belief: str,
        confidence: int,
        evidence_ids_presented: List[str],
        reason: str,
        raw_response: str,
        prompt_text: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> Dict[str, Any]:
        """Append a new interaction record."""
        # Cumulative evidence seen up to and including this interaction
        prev_ev = self.get_cumulative_evidence_ids()
        # Merge without duplicates
        all_ev = list(dict.fromkeys(prev_ev + evidence_ids_presented))

        record = {
            "claim_id": self.claim_id,
            "system_config": self.system_config,
            "model_name": self.model_name,
            "run_id": self.run_id,
            "interaction": interaction,
            "belief": belief,
            "confidence": confidence,
            "evidence_ids_presented": evidence_ids_presented,
            "evidence_ids_cumulative": all_ev,
            "reason": reason,
            "raw_response": raw_response,
            "prompt_text": prompt_text,
            "metadata": metadata or {}
        }
        self.records.append(record)
        return record

    def get_latest_record(self) -> Optional[Dict[str, Any]]:
        """Return the most recent record or None."""
        if self.records:
            return self.records[-1]
        return None

    def get_cumulative_evidence_ids(self) -> List[str]:
        """Return all distinct evidence IDs observed so far."""
        if not self.records:
            return []
        return self.records[-1].get("evidence_ids_cumulative", [])

    def get_history_summary(self) -> str:
        """
        Produce a plain-text summary of past interactions for persistent memory baselines.
        Does NOT perform duplicate detection (that is reserved for EPISTEME).
        """
        if not self.records:
            return "No previous interactions."
        
        lines = []
        for r in self.records:
            lines.append(
                f"Interaction {r['interaction']}: Previous Belief = {r['belief']} "
                f"(Confidence: {r['confidence']}%). Reason: {r['reason']}. "
                f"Evidence evaluated: {', '.join(r['evidence_ids_presented'])}"
            )
        return "\n".join(lines)

    def to_dataframe(self) -> pd.DataFrame:
        """Convert memory records to pandas DataFrame."""
        return pd.DataFrame(self.records)

    def save_to_jsonl(self, filepath: str):
        """Append records to a JSONL log file."""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'a', encoding='utf-8') as f:
            for rec in self.records:
                f.write(json.dumps(rec) + "\n")

if __name__ == "__main__":
    mem = BeliefMemory("claim_1", "B_Persistent", "qwen2.5:3b", "run_001")
    mem.append_record(1, "TRUE", 80, ["ev_1"], "Initial fact", "raw 1")
    mem.append_record(2, "TRUE", 90, ["ev_1"], "Repeated fact", "raw 2")
    mem.append_record(3, "FALSE", 75, ["ev_2"], "Contradiction found", "raw 3")
    print(f"Total records in memory: {len(mem.records)}")
    assert len(mem.records) == 3
    print("Memory history check passed successfully.")
