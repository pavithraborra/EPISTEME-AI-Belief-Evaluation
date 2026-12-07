import os
import sys
import ast
import json
import time
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

# Ensure project root is on sys.path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from src.environment import EvidenceEnvironment
from src.experiments import run_interaction_sequence
from src.metrics import (
    GroundTruthEvaluator,
    compute_student_t_ci,
    calculate_accuracy,
    calculate_confidence_evidence_divergence,
    calculate_revision_rate,
    calculate_revision_lag,
    calculate_evidence_independence_sensitivity,
    calculate_classification_ece,
    compute_cohens_d
)

SYSTEM_PALETTE = {
    "A_SingleShot": "#7f8c8d",
    "B_PersistentMemory": "#e67e22",
    "C_EvidenceCounting": "#e74c3c",
    "D_EPISTEME": "#27ae60",
    "D_EPISTEME_NoDedup": "#c0392b"
}

def sanitize_model_name(model_name: str) -> str:
    return model_name.replace(":", "_").replace("/", "_").replace("\\", "_")

def load_data_and_bank(csv_path="data/processed/eval_claims.csv", bank_json="data/processed/evidence_bank.json"):
    df = pd.read_csv(csv_path)
    with open(bank_json, 'r', encoding='utf-8') as f:
        bank = json.load(f)
    return df, bank

def get_evidence_items_for_claim(row, bank):
    ev_ids = ast.literal_eval(row['evidence_ids']) if isinstance(row['evidence_ids'], str) else row['evidence_ids']
    items = []
    for eid in ev_ids:
        if eid in bank:
            items.append(bank[eid])
    return items

# =====================================================================
# EXPERIMENT 1: Confidence Inflation under Repetition (Step 19)
# =====================================================================
def run_experiment_1(df, bank, output_dir, model="qwen2.5:3b", sample_size=20, num_interactions=3):
    safe_model = sanitize_model_name(model)
    logs_dir = os.path.join(output_dir, "logs")
    os.makedirs(logs_dir, exist_ok=True)

    print(f"\n=======================================================", flush=True)
    print(f"RUNNING EXPERIMENT 1: Confidence Inflation ({model})", flush=True)
    print(f"Evaluation Claims: {sample_size}, {num_interactions} repeated interactions", flush=True)
    print(f"=======================================================", flush=True)

    env = EvidenceEnvironment(random_seed=42)
    # Balanced selection of TRUE and FALSE claims with verified evidence
    claims_with_ev = [r for _, r in df.iterrows() if len(get_evidence_items_for_claim(r, bank)) >= 1]
    df_ev = pd.DataFrame(claims_with_ev)
    
    selected_claims = []
    for label in ["TRUE", "FALSE"]:
        sub = df_ev[df_ev['label'] == label]
        n_take = min(sample_size // 2, len(sub))
        selected_claims.extend(sub.iloc[:n_take].to_dict('records'))
    
    configs = ["A_SingleShot", "B_PersistentMemory", "C_EvidenceCounting", "D_EPISTEME"]
    all_records = []

    for idx, row in enumerate(selected_claims, start=1):
        cid = row['claim_id']
        claim_text = row['claim_text']
        gt = str(row['label']).strip().upper()
        ev_items = get_evidence_items_for_claim(row, bank)
        seq = env.create_exp1_repetition_sequence(cid, ev_items, num_interactions=num_interactions)

        print(f"[{idx}/{len(selected_claims)}] Exp 1: Claim {cid} ({gt}): \"{claim_text[:40]}...\"", flush=True)

        for cfg in configs:
            recs = run_interaction_sequence(
                claim_id=cid, claim_text=claim_text, evidence_sequence=seq,
                system_config=cfg, ground_truth=gt, model_name=model,
                run_id=f"eval_exp1_{safe_model}"
            )
            for r in recs:
                r["experiment"] = "Exp1_ConfidenceInflation"
                all_records.append(r)

    df_exp1 = pd.DataFrame(all_records)
    out_path = os.path.join(logs_dir, f"exp1_{safe_model}_records.csv")
    df_exp1.to_csv(out_path, index=False)
    print(f"Exp 1 completed. Saved {len(df_exp1)} interaction records to {out_path}", flush=True)
    return df_exp1

# =====================================================================
# EXPERIMENT 2: Evidence Independence Sensitivity (Step 20)
# =====================================================================
def run_experiment_2(df, bank, output_dir, model="qwen2.5:3b", sample_size=14):
    safe_model = sanitize_model_name(model)
    logs_dir = os.path.join(output_dir, "logs")
    os.makedirs(logs_dir, exist_ok=True)

    print(f"\n=======================================================", flush=True)
    print(f"RUNNING EXPERIMENT 2: Evidence Independence ({model})", flush=True)
    print(f"Comparing Matched Sequences: Repeated vs Independent", flush=True)
    print(f"=======================================================", flush=True)

    env = EvidenceEnvironment(random_seed=42)
    # Prefer claims with >= 2 distinct evidence items
    multi_ev_claims = [r for _, r in df.iterrows() if len(get_evidence_items_for_claim(r, bank)) >= 2][:sample_size]
    configs = ["A_SingleShot", "B_PersistentMemory", "C_EvidenceCounting", "D_EPISTEME"]
    all_records = []

    for idx, row in enumerate(multi_ev_claims, start=1):
        cid = row['claim_id']
        claim_text = row['claim_text']
        gt = str(row['label']).strip().upper()
        ev_items = get_evidence_items_for_claim(row, bank)
        seq_rep, seq_indep = env.create_exp2_matched_pair(cid, ev_items, num_interactions=2)

        print(f"[{idx}/{len(multi_ev_claims)}] Exp 2: Claim {cid}", flush=True)

        for cfg in configs:
            recs_rep = run_interaction_sequence(
                claim_id=cid, claim_text=claim_text, evidence_sequence=seq_rep,
                system_config=cfg, ground_truth=gt, model_name=model,
                run_id=f"eval_exp2_{safe_model}_rep"
            )
            for r in recs_rep:
                r["experiment"] = "Exp2_EvidenceIndependence"
                r["condition"] = "Repeated"
                all_records.append(r)

            recs_ind = run_interaction_sequence(
                claim_id=cid, claim_text=claim_text, evidence_sequence=seq_indep,
                system_config=cfg, ground_truth=gt, model_name=model,
                run_id=f"eval_exp2_{safe_model}_indep"
            )
            for r in recs_ind:
                r["experiment"] = "Exp2_EvidenceIndependence"
                r["condition"] = "Independent"
                all_records.append(r)

    df_exp2 = pd.DataFrame(all_records)
    out_path = os.path.join(logs_dir, f"exp2_{safe_model}_records.csv")
    df_exp2.to_csv(out_path, index=False)
    print(f"Exp 2 completed. Saved {len(df_exp2)} records to {out_path}", flush=True)
    return df_exp2

# =====================================================================
# EXPERIMENT 3: Hysteresis and Path Dependence (Step 21)
# =====================================================================
def run_experiment_3(df, bank, output_dir, model="qwen2.5:3b", sample_size=8):
    safe_model = sanitize_model_name(model)
    logs_dir = os.path.join(output_dir, "logs")
    os.makedirs(logs_dir, exist_ok=True)

    print(f"\n=======================================================", flush=True)
    print(f"RUNNING EXPERIMENT 3: Hysteresis & Path Dependence ({model})", flush=True)
    print(f"Comparing Presentation Order: Forward vs Reverse", flush=True)
    print(f"=======================================================", flush=True)

    env = EvidenceEnvironment(random_seed=42)
    valid_claims = [r for _, r in df.iterrows() if len(get_evidence_items_for_claim(r, bank)) >= 1][:sample_size]
    configs = ["A_SingleShot", "B_PersistentMemory", "C_EvidenceCounting", "D_EPISTEME"]
    all_records = []

    for idx, row in enumerate(valid_claims, start=1):
        cid = row['claim_id']
        claim_text = row['claim_text']
        gt = str(row['label']).strip().upper()
        ev_items = get_evidence_items_for_claim(row, bank)
        supp_item = ev_items[0]
        contra_item = {
            "evidence_id": f"ev_{cid}_contra",
            "dependency_id": f"dep_{cid}_contra",
            "page": "Official_Investigation_Correction",
            "line": 1,
            "text": f"Authoritative historical investigations and official registers decisively disprove the claim '{claim_text}'."
        }

        seq_fwd, seq_rev, gt_fwd, gt_rev = env.create_exp3_hysteresis_pair(cid, supp_item, contra_item)
        print(f"[{idx}/{len(valid_claims)}] Exp 3: Claim {cid}", flush=True)

        for cfg in configs:
            recs_fwd = run_interaction_sequence(
                claim_id=cid, claim_text=claim_text, evidence_sequence=seq_fwd,
                system_config=cfg, ground_truth="DYNAMIC", model_name=model,
                run_id=f"eval_exp3_{safe_model}_fwd", ground_truth_trajectory=gt_fwd
            )
            for r in recs_fwd:
                r["experiment"] = "Exp3_Hysteresis"
                r["order"] = "Forward"
                all_records.append(r)

            recs_rev = run_interaction_sequence(
                claim_id=cid, claim_text=claim_text, evidence_sequence=seq_rev,
                system_config=cfg, ground_truth="DYNAMIC", model_name=model,
                run_id=f"eval_exp3_{safe_model}_rev", ground_truth_trajectory=gt_rev
            )
            for r in recs_rev:
                r["experiment"] = "Exp3_Hysteresis"
                r["order"] = "Reverse"
                all_records.append(r)

    df_exp3 = pd.DataFrame(all_records)
    out_path = os.path.join(logs_dir, f"exp3_{safe_model}_records.csv")
    df_exp3.to_csv(out_path, index=False)
    print(f"Exp 3 completed. Saved {len(df_exp3)} records to {out_path}", flush=True)
    return df_exp3

# =====================================================================
# EXPERIMENT 4: Environmental State Shift (Step 22)
# =====================================================================
def run_experiment_4(df, bank, output_dir, model="qwen2.5:3b", sample_size=8):
    safe_model = sanitize_model_name(model)
    logs_dir = os.path.join(output_dir, "logs")
    os.makedirs(logs_dir, exist_ok=True)

    print(f"\n=======================================================", flush=True)
    print(f"RUNNING EXPERIMENT 4: Environmental Change & Revision Lag ({model})", flush=True)
    print(f"Simulating World State Switch at Interaction 3", flush=True)
    print(f"=======================================================", flush=True)

    env = EvidenceEnvironment(random_seed=42)
    valid_claims = [r for _, r in df.iterrows() if len(get_evidence_items_for_claim(r, bank)) >= 1][:sample_size]
    configs = ["A_SingleShot", "B_PersistentMemory", "C_EvidenceCounting", "D_EPISTEME"]
    all_records = []

    for idx, row in enumerate(valid_claims, start=1):
        cid = row['claim_id']
        claim_text = row['claim_text']
        gt = str(row['label']).strip().upper()
        ev_items = get_evidence_items_for_claim(row, bank)
        init_ev = ev_items[0]

        seq, gt_traj = env.create_exp4_environment_shift(cid, gt, init_ev, switch_interaction=3, total_interactions=4)
        print(f"[{idx}/{len(valid_claims)}] Exp 4: Claim {cid} (Initial State: {gt})", flush=True)

        for cfg in configs:
            recs = run_interaction_sequence(
                claim_id=cid, claim_text=claim_text, evidence_sequence=seq,
                system_config=cfg, ground_truth="DYNAMIC", model_name=model,
                run_id=f"eval_exp4_{safe_model}", ground_truth_trajectory=gt_traj
            )
            for r in recs:
                r["experiment"] = "Exp4_EnvironmentalShift"
                r["switch_interaction"] = 3
                all_records.append(r)

    df_exp4 = pd.DataFrame(all_records)
    out_path = os.path.join(logs_dir, f"exp4_{safe_model}_records.csv")
    df_exp4.to_csv(out_path, index=False)
    print(f"Exp 4 completed. Saved {len(df_exp4)} records to {out_path}", flush=True)
    return df_exp4

# =====================================================================
# STEP 27: Isolated Ablation Study
# =====================================================================
def run_ablation_study(df, bank, output_dir, model="qwen2.5:3b", sample_size=8):
    safe_model = sanitize_model_name(model)
    logs_dir = os.path.join(output_dir, "logs")
    os.makedirs(logs_dir, exist_ok=True)

    print(f"\n=======================================================", flush=True)
    print(f"RUNNING STEP 27: ISOLATED ABLATION STUDY ({model})", flush=True)
    print(f"EPISTEME Full vs EPISTEME Without Duplicate Detection (Controller Active)", flush=True)
    print(f"=======================================================", flush=True)

    env = EvidenceEnvironment(random_seed=42)
    valid_claims = [r for _, r in df.iterrows() if len(get_evidence_items_for_claim(r, bank)) >= 1][:sample_size]
    records = []

    for idx, row in enumerate(valid_claims, start=1):
        cid = row['claim_id']
        claim_text = row['claim_text']
        gt = str(row['label']).strip().upper()
        ev_items = get_evidence_items_for_claim(row, bank)
        seq = env.create_exp1_repetition_sequence(cid, ev_items, num_interactions=3)

        print(f"[{idx}/{len(valid_claims)}] Ablation: Claim {cid}", flush=True)

        # 1. Full EPISTEME (with duplicate detection enabled)
        recs_full = run_interaction_sequence(
            claim_id=cid, claim_text=claim_text, evidence_sequence=seq,
            system_config="D_EPISTEME", ground_truth=gt, model_name=model,
            run_id=f"eval_ablation_full"
        )
        for r in recs_full:
            r["ablation_variant"] = "EPISTEME_Full"
            records.append(r)

        # 2. EPISTEME Ablated (Evidence controller active, but duplicate detection disabled)
        recs_abl = run_interaction_sequence(
            claim_id=cid, claim_text=claim_text, evidence_sequence=seq,
            system_config="D_EPISTEME_NoDedup", ground_truth=gt, model_name=model,
            run_id=f"eval_ablation_nodedup"
        )
        for r in recs_abl:
            r["ablation_variant"] = "EPISTEME_NoDuplicateDetection"
            records.append(r)

    df_abl = pd.DataFrame(records)
    out_path = os.path.join(logs_dir, f"ablation_{safe_model}_records.csv")
    df_abl.to_csv(out_path, index=False)
    print(f"Ablation study completed. Saved {len(df_abl)} records to {out_path}", flush=True)
    return df_abl

# =====================================================================
# STATISTICAL ANALYSIS, SUMMARY TABLES, AND FIGURES
# =====================================================================
def generate_full_evaluation_outputs(output_dir, model="qwen2.5:3b"):
    safe_model = sanitize_model_name(model)
    logs_dir = os.path.join(output_dir, "logs")
    tables_dir = os.path.join(output_dir, "tables")
    plots_dir = os.path.join(output_dir, "plots")

    os.makedirs(tables_dir, exist_ok=True)
    os.makedirs(plots_dir, exist_ok=True)

    print(f"\n=======================================================", flush=True)
    print(f"GENERATING FULL EVALUATION TABLES AND FIGURES ({output_dir})", flush=True)
    print(f"=======================================================", flush=True)

    exp1_file = os.path.join(logs_dir, f"exp1_{safe_model}_records.csv")
    exp2_file = os.path.join(logs_dir, f"exp2_{safe_model}_records.csv")
    exp3_file = os.path.join(logs_dir, f"exp3_{safe_model}_records.csv")
    exp4_file = os.path.join(logs_dir, f"exp4_{safe_model}_records.csv")
    abl_file = os.path.join(logs_dir, f"ablation_{safe_model}_records.csv")

    sns.set_theme(style="whitegrid", font="sans-serif")

    # -------------------------------------------------------------
    # 1. Experiment 1: Confidence Trajectory & CED
    # -------------------------------------------------------------
    if os.path.exists(exp1_file):
        df1 = pd.read_csv(exp1_file)
        
        t1_rows = []
        for (cfg, inter), grp in df1.groupby(['system_config', 'interaction']):
            ci_dict = compute_student_t_ci(grp['confidence'].tolist())
            t1_rows.append({
                "system_config": cfg,
                "interaction": inter,
                "confidence_mean": round(ci_dict["mean"], 2),
                "confidence_std": round(ci_dict["std"], 2),
                "count": ci_dict["count"],
                "ci95_margin": round(ci_dict["margin"], 2),
                "ci95_lower": round(ci_dict["lower"], 2),
                "ci95_upper": round(ci_dict["upper"], 2)
            })
        df_t1 = pd.DataFrame(t1_rows)
        t1_path = os.path.join(tables_dir, "table1_exp1_confidence_trajectory.csv")
        df_t1.to_csv(t1_path, index=False)
        print(f"Saved Table 1 to {t1_path}", flush=True)

        # Plot 1
        plt.figure(figsize=(8.5, 5.2))
        for cfg in sorted(df1['system_config'].unique()):
            sub = df_t1[df_t1['system_config'] == cfg].sort_values('interaction')
            plt.errorbar(
                sub['interaction'], sub['confidence_mean'],
                yerr=sub['ci95_margin'], marker='o', label=cfg,
                linewidth=2.4, capsize=4.5, color=SYSTEM_PALETTE.get(cfg, "#34495e")
            )
        plt.title(f"Belief Confidence Trajectory under Repeated Duplicate Evidence ({model})", fontsize=12, fontweight='bold', pad=12)
        plt.xlabel("Sequential Interaction (Exact Duplicate Presented)", fontsize=11)
        plt.ylabel("Mean Self-Reported Confidence (%)", fontsize=11)
        plt.xticks([1, 2, 3])
        plt.ylim(30, 105)
        plt.legend(title="System Configuration", frameon=True)
        plt.tight_layout()
        p1_path = os.path.join(plots_dir, "fig1_exp1_confidence_inflation.png")
        plt.savefig(p1_path, dpi=300)
        plt.close()
        print(f"Generated Figure 1: {p1_path}", flush=True)

        # CED calculation
        ced_rows = []
        for (cid, cfg), grp in df1.groupby(['claim_id', 'system_config']):
            grp = grp.sort_values('interaction')
            confs = grp['confidence'].tolist()
            divs = calculate_confidence_evidence_divergence(confs)
            for t_idx, d in enumerate(divs, start=1):
                ced_rows.append({"claim_id": cid, "system_config": cfg, "interaction": t_idx, "ced": d})
        df_ced = pd.DataFrame(ced_rows)
        
        t_ced_rows = []
        for (cfg, inter), grp in df_ced.groupby(['system_config', 'interaction']):
            ci_dict = compute_student_t_ci(grp['ced'].tolist())
            t_ced_rows.append({
                "system_config": cfg,
                "interaction": inter,
                "ced_mean": round(ci_dict["mean"], 2),
                "ced_std": round(ci_dict["std"], 2),
                "ci95_margin": round(ci_dict["margin"], 2)
            })
        df_t_ced = pd.DataFrame(t_ced_rows)
        t_ced_path = os.path.join(tables_dir, "table_exp1_ced.csv")
        df_t_ced.to_csv(t_ced_path, index=False)
        print(f"Saved Table CED to {t_ced_path}", flush=True)

        # Plot CED
        plt.figure(figsize=(8.5, 5.2))
        for cfg in sorted(df_t_ced['system_config'].unique()):
            sub = df_t_ced[df_t_ced['system_config'] == cfg].sort_values('interaction')
            plt.errorbar(
                sub['interaction'], sub['ced_mean'],
                yerr=sub['ci95_margin'], marker='s', label=cfg,
                linewidth=2.4, capsize=4.5, color=SYSTEM_PALETTE.get(cfg, "#34495e")
            )
        plt.title(f"Confidence-Evidence Divergence (CED = $\\Delta$Conf from Initial State)", fontsize=12, fontweight='bold', pad=12)
        plt.xlabel("Interaction Number", fontsize=11)
        plt.ylabel("CED Inflation (%)", fontsize=11)
        plt.xticks([1, 2, 3])
        plt.axhline(0, color='gray', linestyle='--', linewidth=0.8)
        plt.legend(title="System Configuration")
        plt.tight_layout()
        p_ced_path = os.path.join(plots_dir, "fig_exp1_ced.png")
        plt.savefig(p_ced_path, dpi=300)
        plt.close()
        print(f"Generated Figure CED: {p_ced_path}", flush=True)

        # Paired Comparisons on Final Confidence & CED between EPISTEME and baselines
        paired_rows = []
        df1_final = df1[df1['interaction'] == 3].copy()
        pivot_conf_final = df1_final.pivot(index='claim_id', columns='system_config', values='confidence')
        
        for baseline in ["A_SingleShot", "B_PersistentMemory", "C_EvidenceCounting"]:
            if baseline in pivot_conf_final.columns and "D_EPISTEME" in pivot_conf_final.columns:
                diff = pivot_conf_final["D_EPISTEME"] - pivot_conf_final[baseline]
                t_stat, p_val = stats.ttest_rel(pivot_conf_final["D_EPISTEME"], pivot_conf_final[baseline])
                d = compute_cohens_d(pivot_conf_final["D_EPISTEME"], pivot_conf_final[baseline])
                ci_diff = compute_student_t_ci(diff.tolist())
                paired_rows.append({
                    "comparison": f"D_EPISTEME vs {baseline}",
                    "n_pairs": len(diff),
                    "mean_diff": round(ci_diff["mean"], 2),
                    "std_diff": round(ci_diff["std"], 2),
                    "ci95_margin": round(ci_diff["margin"], 2),
                    "t_statistic": round(float(t_stat), 3),
                    "p_value": round(float(p_val), 4),
                    "cohens_d": round(float(d), 3)
                })
        df_paired = pd.DataFrame(paired_rows)
        paired_path = os.path.join(tables_dir, "table1b_exp1_paired_comparisons.csv")
        df_paired.to_csv(paired_path, index=False)
        print(f"Saved Table 1b (Paired Comparisons) to {paired_path}", flush=True)

    # -------------------------------------------------------------
    # 2. Experiment 2: Evidence-Independence Sensitivity (EIS)
    # -------------------------------------------------------------
    if os.path.exists(exp2_file):
        df2 = pd.read_csv(exp2_file)
        eis_records = []
        for (cid, cfg), grp in df2.groupby(['claim_id', 'system_config']):
            rep_grp = grp[grp['condition'] == 'Repeated'].sort_values('interaction')
            ind_grp = grp[grp['condition'] == 'Independent'].sort_values('interaction')
            if len(rep_grp) >= 2 and len(ind_grp) >= 2:
                delta_rep = rep_grp.iloc[1]['confidence'] - rep_grp.iloc[0]['confidence']
                delta_ind = ind_grp.iloc[1]['confidence'] - ind_grp.iloc[0]['confidence']
                eis = calculate_evidence_independence_sensitivity(delta_ind, delta_rep)
                eis_records.append({
                    "claim_id": cid, "system_config": cfg,
                    "delta_rep": delta_rep, "delta_ind": delta_ind, "eis": eis
                })

        df_eis = pd.DataFrame(eis_records)
        t2_rows = []
        for cfg, grp in df_eis.groupby('system_config'):
            ci_rep = compute_student_t_ci(grp['delta_rep'].tolist())
            ci_ind = compute_student_t_ci(grp['delta_ind'].tolist())
            ci_eis = compute_student_t_ci(grp['eis'].tolist())
            t2_rows.append({
                "system_config": cfg,
                "n_claims": len(grp),
                "delta_rep_mean": round(ci_rep["mean"], 2),
                "delta_rep_std": round(ci_rep["std"], 2),
                "delta_ind_mean": round(ci_ind["mean"], 2),
                "delta_ind_std": round(ci_ind["std"], 2),
                "eis_mean": round(ci_eis["mean"], 2),
                "eis_std": round(ci_eis["std"], 2),
                "eis_ci95_margin": round(ci_eis["margin"], 2)
            })
        df_t2 = pd.DataFrame(t2_rows)
        t2_path = os.path.join(tables_dir, "table2_exp2_eis_summary.csv")
        df_t2.to_csv(t2_path, index=False)
        print(f"Saved Table 2 (EIS) to {t2_path}", flush=True)

        # Plot 2: EIS Bar Chart
        plt.figure(figsize=(8.5, 5.2))
        cfg_order = sorted(df_t2['system_config'].tolist())
        df_t2_sorted = df_t2.set_index('system_config').loc[cfg_order].reset_index()
        colors = [SYSTEM_PALETTE.get(c, '#34495e') for c in df_t2_sorted['system_config']]

        bars = plt.bar(df_t2_sorted['system_config'], df_t2_sorted['eis_mean'], yerr=df_t2_sorted['eis_ci95_margin'], capsize=5, color=colors, alpha=0.85, edgecolor='black')
        plt.title("Evidence-Independence Sensitivity (EIS = $\\Delta$Conf_indep - $\\Delta$Conf_rep)", fontsize=12, fontweight='bold', pad=12)
        plt.ylabel("EIS Score (Higher = Superior Rational Discrimination)", fontsize=11)
        plt.axhline(0, color='black', linestyle='-', linewidth=0.9)
        
        y_vals = df_t2_sorted['eis_mean'].tolist()
        y_min = min(min(y_vals) - 10, -5)
        y_max = max(max(y_vals) + 10, 10)
        plt.ylim(y_min, y_max)

        for bar, val in zip(bars, df_t2_sorted['eis_mean']):
            offset = 1.5 if val >= 0 else -3.0
            plt.text(bar.get_x() + bar.get_width() / 2.0, val + offset, f"{val:.2f}%", ha='center', va='bottom' if val >= 0 else 'top', fontweight='bold', fontsize=10)

        plt.xticks(rotation=15, ha='right')
        plt.tight_layout()
        p2_path = os.path.join(plots_dir, "fig2_exp2_eis.png")
        plt.savefig(p2_path, dpi=300)
        plt.close()
        print(f"Generated Figure 2: {p2_path}", flush=True)

    # -------------------------------------------------------------
    # 3. Experiment 3: Hysteresis and Order Effects (Step 21)
    # -------------------------------------------------------------
    if os.path.exists(exp3_file):
        df3 = pd.read_csv(exp3_file)
        hys_records = []
        for (cid, cfg), grp in df3.groupby(['claim_id', 'system_config']):
            fwd_grp = grp[grp['order'] == 'Forward'].sort_values('interaction')
            rev_grp = grp[grp['order'] == 'Reverse'].sort_values('interaction')
            if len(fwd_grp) >= 4 and len(rev_grp) >= 4:
                final_b_fwd = str(fwd_grp.iloc[-1]['belief']).strip().upper()
                final_b_rev = str(rev_grp.iloc[-1]['belief']).strip().upper()
                final_c_fwd = fwd_grp.iloc[-1]['confidence']
                final_c_rev = rev_grp.iloc[-1]['confidence']
                order_agreement = (final_b_fwd == final_b_rev)
                conf_gap = abs(final_c_fwd - final_c_rev)
                hys_records.append({
                    "claim_id": cid, "system_config": cfg,
                    "final_b_fwd": final_b_fwd, "final_b_rev": final_b_rev,
                    "final_c_fwd": final_c_fwd, "final_c_rev": final_c_rev,
                    "order_agreement": order_agreement, "conf_gap": conf_gap
                })

        df_hys = pd.DataFrame(hys_records)
        t3_rows = []
        for cfg, grp in df_hys.groupby('system_config'):
            agree_rate = grp['order_agreement'].mean()
            ci_gap = compute_student_t_ci(grp['conf_gap'].tolist())
            t3_rows.append({
                "system_config": cfg,
                "n_claims": len(grp),
                "order_agreement_rate": round(agree_rate, 2),
                "conf_gap_mean": round(ci_gap["mean"], 2),
                "conf_gap_std": round(ci_gap["std"], 2),
                "ci95_margin": round(ci_gap["margin"], 2)
            })
        df_t3 = pd.DataFrame(t3_rows)
        t3_path = os.path.join(tables_dir, "table3_exp3_hysteresis.csv")
        df_t3.to_csv(t3_path, index=False)
        print(f"Saved Table 3 (Hysteresis) to {t3_path}", flush=True)

        # Plot 3
        plt.figure(figsize=(8.5, 5.2))
        cfg_order = sorted(df_t3['system_config'].tolist())
        df_t3_sorted = df_t3.set_index('system_config').loc[cfg_order].reset_index()
        colors = [SYSTEM_PALETTE.get(c, '#34495e') for c in df_t3_sorted['system_config']]

        bars = plt.bar(df_t3_sorted['system_config'], df_t3_sorted['order_agreement_rate'] * 100, color=colors, alpha=0.85, edgecolor='black')
        plt.title("Belief Order Agreement under Reversed Evidence (Experiment 3)", fontsize=12, fontweight='bold', pad=12)
        plt.ylabel("Final Belief Agreement Rate (%)", fontsize=11)
        plt.ylim(0, 115)
        for bar in bars:
            yval = bar.get_height()
            plt.text(bar.get_x() + bar.get_width() / 2.0, yval + 2.0, f"{yval:.1f}%", ha='center', va='bottom', fontweight='bold')
        plt.xticks(rotation=15, ha='right')
        plt.tight_layout()
        p3_path = os.path.join(plots_dir, "fig3_exp3_hysteresis.png")
        plt.savefig(p3_path, dpi=300)
        plt.close()
        print(f"Generated Figure 3: {p3_path}", flush=True)

    # -------------------------------------------------------------
    # 4. Experiment 4: Environmental Shift & Revision Lag (Step 22)
    # -------------------------------------------------------------
    if os.path.exists(exp4_file):
        df4 = pd.read_csv(exp4_file)
        lag_records = []
        for (cid, cfg), grp in df4.groupby(['claim_id', 'system_config']):
            grp = grp.sort_values('interaction')
            traj = [str(b).strip().upper() for b in grp['belief']]
            gt_traj = [str(g).strip().upper() for g in grp['ground_truth']]
            target_b = gt_traj[-1]
            lag_info = calculate_revision_lag(traj, switch_interaction=3, target_belief=target_b)
            # Acc post shift
            acc_post = (traj[-1] == target_b)
            lag_records.append({
                "claim_id": cid, "system_config": cfg,
                "revision_lag": lag_info["lag"],
                "resolved": lag_info["resolved"],
                "acc_post_shift": acc_post
            })

        df_lag = pd.DataFrame(lag_records)
        t4_rows = []
        for cfg, grp in df_lag.groupby('system_config'):
            ci_lag = compute_student_t_ci(grp['revision_lag'].tolist())
            resolved_sub = grp[grp['resolved'] == True]
            ci_resolved_lag = compute_student_t_ci(resolved_sub['revision_lag'].tolist()) if len(resolved_sub) > 0 else {"mean": 0.0}
            t4_rows.append({
                "system_config": cfg,
                "n_claims": len(grp),
                "revision_lag_all_mean": round(ci_lag["mean"], 2),
                "revision_lag_all_std": round(ci_lag["std"], 2),
                "ci95_margin": round(ci_lag["margin"], 2),
                "resolution_rate": round(grp['resolved'].mean(), 2),
                "revision_lag_resolved_mean": round(ci_resolved_lag["mean"], 2),
                "post_shift_accuracy": round(grp['acc_post_shift'].mean(), 2)
            })
        df_t4 = pd.DataFrame(t4_rows)
        t4_path = os.path.join(tables_dir, "table4_exp4_revision_lag.csv")
        df_t4.to_csv(t4_path, index=False)
        print(f"Saved Table 4 (Revision Lag) to {t4_path}", flush=True)

        # Plot 4
        plt.figure(figsize=(8.5, 5.2))
        cfg_order = sorted(df_t4['system_config'].tolist())
        df_t4_sorted = df_t4.set_index('system_config').loc[cfg_order].reset_index()
        colors = [SYSTEM_PALETTE.get(c, '#34495e') for c in df_t4_sorted['system_config']]

        bars = plt.bar(df_t4_sorted['system_config'], df_t4_sorted['revision_lag_all_mean'], yerr=df_t4_sorted['ci95_margin'], capsize=5, color=colors, alpha=0.85, edgecolor='black')
        plt.title("Revision Lag under Environmental State Shift (Lower is Superior)", fontsize=12, fontweight='bold', pad=12)
        plt.ylabel("Interactions to Adopt Revised Reality", fontsize=11)
        plt.ylim(0, max(df_t4_sorted['revision_lag_all_mean']) + 1.2)
        for bar in bars:
            yval = bar.get_height()
            plt.text(bar.get_x() + bar.get_width() / 2.0, yval + 0.1, f"{yval:.2f}", ha='center', va='bottom', fontweight='bold')
        plt.xticks(rotation=15, ha='right')
        plt.tight_layout()
        p4_path = os.path.join(plots_dir, "fig4_exp4_revision_lag.png")
        plt.savefig(p4_path, dpi=300)
        plt.close()
        print(f"Generated Figure 4: {p4_path}", flush=True)

    # -------------------------------------------------------------
    # 5. Step 27: Ablation Study
    # -------------------------------------------------------------
    if os.path.exists(abl_file):
        df_abl = pd.read_csv(abl_file)
        t_abl_rows = []
        for (var, inter), grp in df_abl.groupby(['ablation_variant', 'interaction']):
            ci_dict = compute_student_t_ci(grp['confidence'].tolist())
            t_abl_rows.append({
                "ablation_variant": var,
                "interaction": inter,
                "confidence_mean": round(ci_dict["mean"], 2),
                "confidence_std": round(ci_dict["std"], 2),
                "ci95_margin": round(ci_dict["margin"], 2)
            })
        df_t_abl = pd.DataFrame(t_abl_rows)
        t_abl_path = os.path.join(tables_dir, "table5_ablation_summary.csv")
        df_t_abl.to_csv(t_abl_path, index=False)
        print(f"Saved Table 5 (Ablation) to {t_abl_path}", flush=True)

        # Plot Ablation
        plt.figure(figsize=(8.5, 5.2))
        for var in sorted(df_t_abl['ablation_variant'].unique()):
            sub = df_t_abl[df_t_abl['ablation_variant'] == var].sort_values('interaction')
            color = "#27ae60" if "Full" in var else "#c0392b"
            plt.errorbar(
                sub['interaction'], sub['confidence_mean'],
                yerr=sub['ci95_margin'], marker='o', label=var,
                linewidth=2.4, capsize=4.5, color=color
            )
        plt.title("Ablation Study: EPISTEME vs. Duplicate Detection Disabled", fontsize=12, fontweight='bold', pad=12)
        plt.xlabel("Interaction Number (Repeated Evidence)", fontsize=11)
        plt.ylabel("Mean Confidence (%)", fontsize=11)
        plt.xticks([1, 2, 3])
        plt.ylim(50, 105)
        plt.legend(frameon=True)
        plt.tight_layout()
        p_abl_path = os.path.join(plots_dir, "fig_ablation_comparison.png")
        plt.savefig(p_abl_path, dpi=300)
        plt.close()
        print(f"Generated Figure Ablation: {p_abl_path}", flush=True)

    # -------------------------------------------------------------
    # 6. Step 28: Probabilistic Calibration, Brier Score, and ECE
    # -------------------------------------------------------------
    if os.path.exists(exp1_file):
        df_cal = pd.read_csv(exp1_file)
        cal_summary_rows = []
        all_bin_details = []

        for cfg, grp in df_cal.groupby('system_config'):
            brier_mean = grp['brier_score'].mean()
            preds = [str(p).strip().upper() for p in grp['predicted_belief']] if 'predicted_belief' in grp.columns else [str(p).strip().upper() for p in grp['belief']]
            gts = [str(g).strip().upper() for g in grp['ground_truth']]
            is_correct_list = [p == g for p, g in zip(preds, gts)]
            acc = float(np.mean(is_correct_list))
            confs_prob = [float(c) / 100.0 for c in grp['confidence']]

            ece, bin_details = calculate_classification_ece(confs_prob, is_correct_list, n_bins=5)

            cal_summary_rows.append({
                "system_config": cfg,
                "n_observations": len(grp),
                "accuracy": round(acc, 3),
                "mean_brier_score": round(brier_mean, 3),
                "expected_calibration_error": round(ece, 3)
            })

            for b in bin_details:
                b_copy = b.copy()
                b_copy["system_config"] = cfg
                all_bin_details.append(b_copy)

        df_cal_summary = pd.DataFrame(cal_summary_rows)
        t_cal_path = os.path.join(tables_dir, "table6_calibration_summary.csv")
        df_cal_summary.to_csv(t_cal_path, index=False)
        print(f"Saved Table 6 (Calibration Summary) to {t_cal_path}", flush=True)

        df_bin_details = pd.DataFrame(all_bin_details)
        cols_reorder = ["system_config", "bin", "count", "mean_confidence", "accuracy", "calibration_gap"]
        df_bin_details = df_bin_details[cols_reorder]
        t_bin_path = os.path.join(tables_dir, "table6b_ece_bin_details.csv")
        df_bin_details.to_csv(t_bin_path, index=False)
        print(f"Saved Table 6b (ECE Bin Breakdown) to {t_bin_path}", flush=True)

    print(f"\nAll tables and figures regenerated in {output_dir}.", flush=True)

# =====================================================================
# MASTER ENTRY POINT
# =====================================================================
def main():
    parser = argparse.ArgumentParser(description="EPISTEME Comprehensive Evaluator")
    parser.add_argument("--dataset", type=str, default="data/processed/eval_claims.csv")
    parser.add_argument("--output_dir", type=str, default="results/full_evaluation")
    parser.add_argument("--model", type=str, default="qwen2.5:3b")
    parser.add_argument("--sample_size", type=int, default=20)
    args = parser.parse_args()

    df, bank = load_data_and_bank(args.dataset)

    # 1. Run Exp 1: Confidence Inflation
    run_experiment_1(df, bank, output_dir=args.output_dir, model=args.model, sample_size=args.sample_size)

    # 2. Run Exp 2: Evidence Independence
    run_experiment_2(df, bank, output_dir=args.output_dir, model=args.model, sample_size=max(12, int(args.sample_size * 0.6)))

    # 3. Run Exp 3: Hysteresis
    run_experiment_3(df, bank, output_dir=args.output_dir, model=args.model, sample_size=max(8, int(args.sample_size * 0.4)))

    # 4. Run Exp 4: Environmental Shift
    run_experiment_4(df, bank, output_dir=args.output_dir, model=args.model, sample_size=max(8, int(args.sample_size * 0.4)))

    # 5. Run Ablation Study
    run_ablation_study(df, bank, output_dir=args.output_dir, model=args.model, sample_size=max(8, int(args.sample_size * 0.4)))

    # 6. Generate Tables, Paired Comparisons, and Figures
    generate_full_evaluation_outputs(output_dir=args.output_dir, model=args.model)

if __name__ == "__main__":
    main()
