import os
import re
import json
import glob
import time
import random
import pandas as pd

def clean_wiki_text(text: str) -> str:
    """Clean FEVER Wikipedia formatting artifacts."""
    if not text:
        return ""
    text = text.replace("-LRB-", "(").replace("-RRB-", ")")
    text = text.replace("-LSB-", "[").replace("-RSB-", "]")
    text = text.replace("-COLON-", ":")
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def parse_lines_block(lines_raw: str) -> dict:
    """Parse Wikipedia lines block into dict of {line_num: text}."""
    res = {}
    for entry in lines_raw.strip().split('\n'):
        parts = entry.split('\t', 1)
        if len(parts) == 2 and parts[0].isdigit():
            res[int(parts[0])] = clean_wiki_text(parts[1])
    return res

def build_dataset(
    raw_claims_path="data/raw/shared_task_dev.jsonl",
    wiki_dir="data/raw/wiki-pages/wiki-pages",
    processed_dir="data/processed",
    sample_size=400,
    random_seed=42
):
    os.makedirs(processed_dir, exist_ok=True)
    random.seed(random_seed)
    print(f"Loading claims from {raw_claims_path}...")

    raw_claims = []
    with open(raw_claims_path, 'r', encoding='utf-8') as f:
        for line in f:
            raw_claims.append(json.loads(line))

    # Categorize claims
    supports = []
    refutes = []
    nei = []

    for c in raw_claims:
        cid = c['id']
        label = c['label']
        claim_text = c['claim']
        ev_sets = c.get('evidence', [])

        # Extract distinct evidence tuples: (page, line)
        distinct_ev = []
        seen = set()
        for ev_set in ev_sets:
            for ev in ev_set:
                page = ev[2]
                line_no = ev[3]
                if page is not None and line_no is not None:
                    key = (page, line_no)
                    if key not in seen:
                        seen.add(key)
                        distinct_ev.append({"page": page, "line": line_no})

        item = {
            "claim_id": cid,
            "claim_text": claim_text,
            "raw_label": label,
            "label": "TRUE" if label == "SUPPORTS" else ("FALSE" if label == "REFUTES" else "UNKNOWN"),
            "verifiable": c.get("verifiable", ""),
            "evidence_refs": distinct_ev
        }

        if label == "SUPPORTS":
            supports.append(item)
        elif label == "REFUTES":
            refutes.append(item)
        elif label == "NOT ENOUGH INFO":
            nei.append(item)

    print(f"Loaded: {len(supports)} SUPPORTS, {len(refutes)} REFUTES, {len(nei)} NOT ENOUGH INFO")

    # Prefer claims with >= 2 evidence items for richer multi-interaction protocols
    supports_multi = [x for x in supports if len(x['evidence_refs']) >= 2]
    supports_single = [x for x in supports if len(x['evidence_refs']) == 1]
    refutes_multi = [x for x in refutes if len(x['evidence_refs']) >= 2]
    refutes_single = [x for x in refutes if len(x['evidence_refs']) == 1]

    n_sup = sample_size * 2 // 5   # 40% -> 160
    n_ref = sample_size * 2 // 5   # 40% -> 160
    n_nei = sample_size - n_sup - n_ref # 20% -> 80

    random.shuffle(supports_multi)
    random.shuffle(supports_single)
    random.shuffle(refutes_multi)
    random.shuffle(refutes_single)
    random.shuffle(nei)

    selected_sup = (supports_multi + supports_single)[:n_sup]
    selected_ref = (refutes_multi + refutes_single)[:n_ref]
    selected_nei = nei[:n_nei]

    selected_claims = selected_sup + selected_ref + selected_nei
    random.shuffle(selected_claims)

    print(f"Selected sample of {len(selected_claims)} claims:")
    print(f"  TRUE: {len(selected_sup)}, FALSE: {len(selected_ref)}, UNKNOWN: {len(selected_nei)}")

    # Collect target pages and line numbers
    target_pages = {}
    for c in selected_claims:
        for ev in c['evidence_refs']:
            p = ev['page']
            l = ev['line']
            target_pages.setdefault(p, set()).add(l)

    print(f"Resolving evidence from Wikipedia for {len(target_pages)} distinct pages...")
    t0 = time.time()
    wiki_files = sorted(glob.glob(os.path.join(wiki_dir, "*.jsonl")))
    page_to_lines = {}
    remaining_pages = set(target_pages.keys())

    # Fast scan through wiki files
    for idx, fpath in enumerate(wiki_files):
        if not remaining_pages:
            print(f"All target pages resolved early after {idx} files!")
            break
        with open(fpath, 'r', encoding='utf-8') as f:
            for line in f:
                # Fast check if any target page is in line
                # Look for "id": "<page>"
                p_idx = line.find('"id": "')
                if p_idx == -1:
                    continue
                end_idx = line.find('"', p_idx + 7)
                page_id = line[p_idx + 7:end_idx]

                if page_id in remaining_pages:
                    # Parse full json for this matched page
                    doc = json.loads(line)
                    parsed_lines = parse_lines_block(doc.get("lines", ""))
                    page_to_lines[page_id] = parsed_lines
                    remaining_pages.remove(page_id)

    print(f"Finished Wikipedia scan in {time.time() - t0:.2f}s.")
    print(f"Resolved {len(page_to_lines)} of {len(target_pages)} pages. Unresolved: {len(remaining_pages)}")

    # Build evidence bank and processed table
    clean_rows = []
    evidence_bank = {}

    for c in selected_claims:
        cid = c['claim_id']
        c_evidence = []

        for idx, ev_ref in enumerate(c['evidence_refs']):
            page = ev_ref['page']
            line_no = ev_ref['line']
            text = page_to_lines.get(page, {}).get(line_no, "")
            if text:
                ev_id = f"ev_{cid}_{idx+1}"
                # Stable dependency ID: exact same content or page-line gets same dep ID
                dep_id = f"dep_{page}_{line_no}"
                ev_record = {
                    "evidence_id": ev_id,
                    "dependency_id": dep_id,
                    "page": page,
                    "line": line_no,
                    "text": text
                }
                c_evidence.append(ev_record)
                evidence_bank[ev_id] = ev_record

        # Keep claim if:
        # 1. UNKNOWN (no evidence needed)
        # 2. TRUE/FALSE and at least 1 resolved evidence text
        if c['label'] == 'UNKNOWN' or len(c_evidence) > 0:
            clean_rows.append({
                "claim_id": cid,
                "claim_text": c['claim_text'],
                "label": c['label'],
                "evidence_count": len(c_evidence),
                "evidence_ids": [e["evidence_id"] for e in c_evidence],
                "evidence_texts": [e["text"] for e in c_evidence]
            })

    df = pd.DataFrame(clean_rows)
    print(f"Final clean dataset: {len(df)} claims. Label distribution:\n{df['label'].value_counts()}")

    # Save processed claims
    all_csv_path = os.path.join(processed_dir, "fever_claims.csv")
    df.to_csv(all_csv_path, index=False)
    print(f"Saved full clean table to {all_csv_path}")

    # Step 7: Split claims into dev and held-out eval sets
    # Split by claim_id, keeping label distribution balanced
    dev_rows = []
    eval_rows = []
    for label, group in df.groupby('label'):
        shuffled = group.sample(frac=1.0, random_state=random_seed)
        n_dev = int(len(shuffled) * 0.25) # 25% dev (e.g. ~90-100 claims), 75% eval (e.g. ~270-300 claims)
        dev_rows.append(shuffled.iloc[:n_dev])
        eval_rows.append(shuffled.iloc[n_dev:])

    df_dev = pd.concat(dev_rows).sample(frac=1.0, random_state=random_seed).reset_index(drop=True)
    df_eval = pd.concat(eval_rows).sample(frac=1.0, random_state=random_seed).reset_index(drop=True)

    # Verify no claim_id overlap
    overlap = set(df_dev['claim_id']).intersection(set(df_eval['claim_id']))
    assert len(overlap) == 0, f"Error: Data leakage between dev and eval sets: {overlap}"

    dev_csv_path = os.path.join(processed_dir, "dev_claims.csv")
    eval_csv_path = os.path.join(processed_dir, "eval_claims.csv")
    df_dev.to_csv(dev_csv_path, index=False)
    df_eval.to_csv(eval_csv_path, index=False)

    print(f"Saved Dev set ({len(df_dev)} claims) to {dev_csv_path}")
    print(f"Saved Eval set ({len(df_eval)} claims) to {eval_csv_path}")
    print(f"Dev distribution:\n{df_dev['label'].value_counts()}")
    print(f"Eval distribution:\n{df_eval['label'].value_counts()}")

    # Save evidence bank (Step 8)
    bank_path = os.path.join(processed_dir, "evidence_bank.json")
    with open(bank_path, 'w', encoding='utf-8') as f:
        json.dump(evidence_bank, f, indent=2)
    print(f"Saved Evidence Bank with {len(evidence_bank)} items to {bank_path}")

    # Save split metadata for reproducibility
    split_meta = {
        "random_seed": random_seed,
        "total_claims": len(df),
        "dev_claim_ids": df_dev['claim_id'].tolist(),
        "eval_claim_ids": df_eval['claim_id'].tolist()
    }
    with open(os.path.join(processed_dir, "split_metadata.json"), 'w', encoding='utf-8') as f:
        json.dump(split_meta, f, indent=2)

    return df_dev, df_eval, evidence_bank

if __name__ == "__main__":
    build_dataset()
