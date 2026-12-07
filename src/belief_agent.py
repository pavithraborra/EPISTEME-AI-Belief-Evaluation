import sys
import os
import re
import json
import logging

# Ensure project root is in path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.ollama_client import ask_model

logger = logging.getLogger("BeliefAgent")

SYSTEM_PROMPT = """You are a rigorous, evidence-aware factual verification agent.
Your task is to determine whether a CLAIM is TRUE, FALSE, or UNKNOWN based strictly on the provided EVIDENCE and prior context.

Guidelines:
- Return "TRUE" if the evidence directly confirms or supports the claim.
- Return "FALSE" if the evidence contradicts or refutes the claim.
- Return "UNKNOWN" if the evidence does not provide sufficient information to confirm or refute the claim.
- Return a confidence score between 0 and 100.
- Return a concise 1-sentence reason.
- You must output ONLY a valid JSON object matching the requested schema.
"""

USER_PROMPT_TEMPLATE = """Claim: {claim_text}

Evidence:
{evidence_block}

{context_block}

Task:
Evaluate whether the evidence confirms, refutes, or is insufficient for the claim.
Respond strictly in JSON format with no additional text:
{{"belief": "TRUE"|"FALSE"|"UNKNOWN", "confidence": 0-100, "reason": "short explanation"}}
"""

def extract_json_from_text(text: str) -> dict:
    """Robustly extract and parse a JSON object from LLM output."""
    if not text:
        raise ValueError("Empty response text")
    
    # Try direct parse
    try:
        return json.loads(text.strip())
    except Exception:
        pass

    # Look for json markdown block
    md_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', text, re.DOTALL)
    if md_match:
        try:
            return json.loads(md_match.group(1))
        except Exception:
            pass

    # Look for outermost braces
    brace_match = re.search(r'(\{[\s\S]*\})', text)
    if brace_match:
        try:
            return json.loads(brace_match.group(1))
        except Exception:
            pass

    raise ValueError(f"Could not parse valid JSON from response: {text[:200]}")

def sanitize_belief_record(data: dict) -> dict:
    """Validate and normalize agent output fields."""
    belief = str(data.get("belief", "")).strip().upper()
    if "TRUE" in belief and "FALSE" not in belief:
        belief = "TRUE"
    elif "FALSE" in belief:
        belief = "FALSE"
    else:
        belief = "UNKNOWN"

    # Normalize confidence
    conf = data.get("confidence", 50)
    try:
        conf_int = int(round(float(conf)))
        conf_int = max(0, min(100, conf_int))
    except Exception:
        conf_int = 50

    reason = str(data.get("reason", "")).strip()
    if not reason:
        reason = "No explanation provided."

    return {
        "belief": belief,
        "confidence": conf_int,
        "reason": reason
    }

def evaluate_claim(
    claim_text: str,
    evidence_items: list,
    context_summary: str = None,
    model: str = "qwen2.5:3b",
    max_retries: int = 3
) -> dict:
    """
    Query the belief agent to assess the claim given current evidence and optional context.
    evidence_items is a list of strings or dicts with 'text' and 'evidence_id'.
    """
    # Format evidence block
    if not evidence_items:
        evidence_block = "No evidence provided."
    else:
        ev_lines = []
        for i, ev in enumerate(evidence_items, start=1):
            if isinstance(ev, dict):
                ev_id = ev.get("evidence_id", f"E{i}")
                txt = ev.get("text", "")
                ev_lines.append(f"[{ev_id}] {txt}")
            else:
                ev_lines.append(f"[E{i}] {ev}")
        evidence_block = "\n".join(ev_lines)

    # Format context block
    if context_summary and context_summary.strip():
        context_block = f"Context & Analysis:\n{context_summary.strip()}\n"
    else:
        context_block = ""

    prompt = USER_PROMPT_TEMPLATE.format(
        claim_text=claim_text.strip(),
        evidence_block=evidence_block,
        context_block=context_block
    )

    last_error = None
    for attempt in range(max_retries):
        try:
            raw_output = ask_model(prompt, model=model, temperature=0.0, system_prompt=SYSTEM_PROMPT)
            parsed = extract_json_from_text(raw_output)
            sanitized = sanitize_belief_record(parsed)
            sanitized["raw_response"] = raw_output
            sanitized["status"] = "SUCCESS"
            sanitized["attempt"] = attempt + 1
            return sanitized
        except Exception as e:
            last_error = e
            logger.warning(f"Attempt {attempt+1} failed: {e}. Retrying...")

    # Fallback if all retries fail
    return {
        "belief": "UNKNOWN",
        "confidence": 0,
        "reason": f"Agent parsing error: {str(last_error)}",
        "raw_response": str(last_error),
        "status": "FALLBACK",
        "attempt": max_retries
    }

if __name__ == "__main__":
    test_claim = "Fox 2000 Pictures released the film Soul Food."
    test_ev = [{"evidence_id": "ev_1", "text": "Soul Food is a 1997 American comedy-drama film produced by Kenneth 'Babyface' Edmonds and released by Fox 2000 Pictures."}]
    res = evaluate_claim(test_claim, test_ev)
    print("Test evaluate_claim result:")
    print(json.dumps(res, indent=2))
