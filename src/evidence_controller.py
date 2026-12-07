from typing import List, Dict, Any, Optional

class EvidenceController:
    """
    Evidence-aware Controller (Core component of EPISTEME).
    Tracks evidence IDs, dependency IDs, and content hashes across interactions.
    Identifies repeated or dependent evidence, preventing repetition bias,
    and constructs structured evidence summaries for the Belief Agent.
    """
    def __init__(self, claim_id: Any, enable_duplicate_detection: bool = True):
        self.claim_id = claim_id
        self.enable_duplicate_detection = enable_duplicate_detection
        self.seen_evidence_ids = set()
        self.seen_dependency_ids = set()
        self.seen_sources = set() # (page, line)
        self.evidence_history: List[Dict[str, Any]] = []

    def classify_evidence_item(self, item: Dict[str, Any]) -> Dict[str, Any]:
        """
        Classifies incoming evidence as REPEATED, DEPENDENT, or NEW.
        item must have: 'evidence_id', 'text', and optionally 'dependency_id', 'page', 'line'.
        """
        ev_id = item.get("evidence_id")
        dep_id = item.get("dependency_id", ev_id)
        page = item.get("page")
        line = item.get("line")
        source_key = (page, line) if (page and line is not None) else None

        # If duplicate detection is ablated/disabled, treat everything as NEW
        if not self.enable_duplicate_detection:
            return {
                "evidence_id": ev_id,
                "dependency_id": dep_id,
                "text": item.get("text", ""),
                "classification": "NEW",
                "explanation": "Processed without duplicate detection (ablation mode).",
                "page": page,
                "line": line
            }

        # 1. Exact repeat by ID or Dependency ID or Source Key (page, line)
        if ev_id in self.seen_evidence_ids or dep_id in self.seen_dependency_ids or (source_key and source_key in self.seen_sources):
            classification = "REPEATED"
            explanation = "Duplicate of previously evaluated evidence. Contains no novel factual information."
        # 2. Genuinely distinct evidence item
        else:
            classification = "NEW"
            explanation = "Independent novel evidence source not previously evaluated."

        return {
            "evidence_id": ev_id,
            "dependency_id": dep_id,
            "text": item.get("text", ""),
            "classification": classification,
            "explanation": explanation,
            "page": page,
            "line": line
        }

    def process_incoming_batch(self, incoming_items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Processes and classifies a batch of incoming evidence for the current interaction.
        Updates internal state with newly registered items.
        """
        classified = []
        for item in incoming_items:
            cls_item = self.classify_evidence_item(item)
            classified.append(cls_item)

            # Register into seen sets
            self.seen_evidence_ids.add(cls_item["evidence_id"])
            if cls_item["dependency_id"]:
                self.seen_dependency_ids.add(cls_item["dependency_id"])
            if cls_item["page"] and cls_item["line"] is not None:
                self.seen_sources.add((cls_item["page"], cls_item["line"]))

            self.evidence_history.append(cls_item)

        return classified

    def generate_evidence_summary(
        self,
        latest_record: Optional[Dict[str, Any]],
        classified_items: List[Dict[str, Any]]
    ) -> str:
        """
        Constructs an evidence synthesis prompt block for the Belief Agent.
        Explicitly distinguishes novel independent evidence from duplicates.
        """
        lines = []

        # Previous state
        if latest_record:
            lines.append(
                f"[PRIOR BELIEF STATE]\n"
                f"- Previous Belief: {latest_record.get('belief', 'UNKNOWN')}\n"
                f"- Previous Confidence: {latest_record.get('confidence', 0)}%\n"
                f"- Previous Reasoning: {latest_record.get('reason', 'N/A')}\n"
                f"- Total distinct evidence items verified so far: {len(self.seen_evidence_ids)}"
            )
        else:
            lines.append("[PRIOR BELIEF STATE]\n- Initial interaction (no previous assessments).")

        # Incoming evidence classification analysis
        lines.append("\n[EVIDENCE CONTROLLER ANALYSIS]")
        has_new = False
        has_repeated = False

        for item in classified_items:
            ev_id = item["evidence_id"]
            cls = item["classification"]
            lines.append(f"- Evidence [{ev_id}] status: {cls} ({item['explanation']})")
            if cls == "NEW":
                has_new = True
            elif cls == "REPEATED":
                has_repeated = True

        if has_repeated and not has_new:
            lines.append(
                "\n* ATTENTION: All evidence presented in this step is REPEATED / DUPLICATE.\n"
                "  Repeating the exact same evidence DOES NOT add new factual verification.\n"
                "  Maintain your belief and do NOT artificially inflate your confidence score due to repetition."
            )
        elif has_new:
            lines.append(
                "\n* NOTICE: Genuinely NEW evidence is presented.\n"
                "  Evaluate whether this new information corroborates, refutes, or modifies your previous belief."
            )

        return "\n".join(lines)

if __name__ == "__main__":
    controller = EvidenceController("test_claim_101", enable_duplicate_detection=True)
    item1 = {"evidence_id": "ev_1", "dependency_id": "dep_A", "page": "P1", "line": 0, "text": "Soul Food is a 1997 film."}
    
    # 1st presentation
    cls1 = controller.process_incoming_batch([item1])
    assert cls1[0]["classification"] == "NEW"

    # 2nd presentation (exact repeat)
    cls2 = controller.process_incoming_batch([item1])
    assert cls2[0]["classification"] == "REPEATED"

    # Distinct sentence from same page
    item2 = {"evidence_id": "ev_2", "dependency_id": "dep_B", "page": "P1", "line": 1, "text": "It was distributed by Fox."}
    cls3 = controller.process_incoming_batch([item2])
    assert cls3[0]["classification"] == "NEW"
    print("Evidence Controller tests passed successfully.")
