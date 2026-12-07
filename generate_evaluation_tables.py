import os
import sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score, precision_recall_fscore_support

from src.metrics import calculate_classification_ece

def generate_evaluation_artifacts():
    out_tables_dir = os.path.join("results", "full_evaluation", "tables")
    out_plots_dir = os.path.join("results", "full_evaluation", "plots")
    os.makedirs(out_tables_dir, exist_ok=True)
    os.makedirs(out_plots_dir, exist_ok=True)

    records_file = os.path.join("results", "full_evaluation", "logs", "exp1_qwen2.5_3b_records.csv")
    df = pd.read_csv(records_file)
    df['belief'] = df['belief'].astype(str).str.strip().str.upper()
    df['ground_truth'] = df['ground_truth'].astype(str).str.strip().str.upper()

    system_order = ['A_SingleShot', 'B_PersistentMemory', 'C_EvidenceCounting', 'D_EPISTEME']

    # 1. Three-Class Evaluation Table
    threeclass_rows = []
    class_metrics_data = {sys: {} for sys in system_order}

    for sys in system_order:
        sub = df[df['system_config'] == sys]
        y_true = sub['ground_truth'].values
        y_pred = sub['belief'].values
        n_total = len(sub)

        acc = float(np.mean(y_true == y_pred))
        macro_f1 = float(f1_score(y_true, y_pred, average='macro', labels=['TRUE', 'FALSE', 'UNKNOWN'], zero_division=0))
        weighted_f1 = float(f1_score(y_true, y_pred, average='weighted', labels=['TRUE', 'FALSE', 'UNKNOWN'], zero_division=0))

        committed = sub[sub['belief'].isin(['TRUE', 'FALSE'])]
        n_committed = len(committed)
        coverage = float(n_committed / n_total)
        sel_acc = float(np.mean(committed['belief'] == committed['ground_truth'])) if n_committed > 0 else 0.0

        p, r, f1, s = precision_recall_fscore_support(
            y_true, y_pred, labels=['TRUE', 'FALSE', 'UNKNOWN'], zero_division=0
        )

        class_metrics_data[sys] = {
            'TRUE': {'precision': p[0], 'recall': r[0], 'f1': f1[0], 'support': s[0]},
            'FALSE': {'precision': p[1], 'recall': r[1], 'f1': f1[1], 'support': s[1]},
            'UNKNOWN': {'precision': p[2], 'recall': r[2], 'f1': f1[2], 'support': s[2]}
        }

        threeclass_rows.append({
            'system_config': sys,
            'total_observations': n_total,
            'accuracy_3class': round(acc, 4),
            'macro_f1': round(macro_f1, 4),
            'weighted_f1': round(weighted_f1, 4),
            'coverage': round(coverage, 4),
            'selective_accuracy': round(sel_acc, 4),
            'true_precision': round(float(p[0]), 4),
            'true_recall': round(float(r[0]), 4),
            'true_f1': round(float(f1[0]), 4),
            'false_precision': round(float(p[1]), 4),
            'false_recall': round(float(r[1]), 4),
            'false_f1': round(float(f1[1]), 4),
            'abstain_rate': round(float(np.mean(sub['belief'] == 'UNKNOWN')), 4)
        })

    df_threeclass = pd.DataFrame(threeclass_rows)
    threeclass_path = os.path.join(out_tables_dir, "table_threeclass_evaluation.csv")
    df_threeclass.to_csv(threeclass_path, index=False)
    print(f"Saved: {threeclass_path}")

    # 2. Binary Calibration Table (Committed Subset)
    binary_calib_rows = []
    for sys in system_order:
        sub = df[df['system_config'] == sys]
        committed = sub[sub['belief'].isin(['TRUE', 'FALSE'])].copy()
        n_comm = len(committed)

        is_correct = (committed['belief'] == committed['ground_truth']).tolist()
        acc = float(np.mean(is_correct))

        confs = committed['confidence'].values / 100.0
        p_true = np.where(committed['belief'] == 'TRUE', confs, 1.0 - confs)
        y_true = np.where(committed['ground_truth'] == 'TRUE', 1.0, 0.0)
        brier = float(np.mean((p_true - y_true) ** 2))

        ece, _ = calculate_classification_ece(confs, is_correct, n_bins=5)

        binary_calib_rows.append({
            'system_config': sys,
            'n_committed': n_comm,
            'total_observations': len(sub),
            'coverage': round(n_comm / len(sub), 4),
            'selective_accuracy': round(acc, 4),
            'binary_brier_score': round(brier, 4),
            'binary_ece': round(ece, 4)
        })

    df_binary_calib = pd.DataFrame(binary_calib_rows)
    binary_calib_path = os.path.join(out_tables_dir, "table_binary_calibration.csv")
    df_binary_calib.to_csv(binary_calib_path, index=False)
    print(f"Saved: {binary_calib_path}")

    # 3. Compact Summary Table (Consolidating All Experiments)
    # Load other experiment metrics
    ced_df = pd.read_csv(os.path.join(out_tables_dir, "table_exp1_ced.csv"))
    eis_df = pd.read_csv(os.path.join(out_tables_dir, "table2_exp2_eis_summary.csv"))
    hys_df = pd.read_csv(os.path.join(out_tables_dir, "table3_exp3_hysteresis.csv"))
    rev_df = pd.read_csv(os.path.join(out_tables_dir, "table4_exp4_revision_lag.csv"))

    summary_rows = []
    for sys in system_order:
        ced_val = ced_df.loc[(ced_df['system_config'] == sys) & (ced_df['interaction'] == 3), 'ced_mean'].values[0]
        eis_val = eis_df.loc[eis_df['system_config'] == sys, 'eis_mean'].values[0]
        hys_gap = hys_df.loc[hys_df['system_config'] == sys, 'conf_gap_mean'].values[0]
        hys_agr = hys_df.loc[hys_df['system_config'] == sys, 'order_agreement_rate'].values[0]
        rev_lag = rev_df.loc[rev_df['system_config'] == sys, 'revision_lag_all_mean'].values[0]
        rev_res = rev_df.loc[rev_df['system_config'] == sys, 'resolution_rate'].values[0]
        tc = df_threeclass.loc[df_threeclass['system_config'] == sys].iloc[0]
        bc = df_binary_calib.loc[df_binary_calib['system_config'] == sys].iloc[0]

        summary_rows.append({
            'System': sys,
            'Exp1_CED_t3 (%)': ced_val,
            'Exp2_EIS (%)': eis_val,
            'Exp3_Order_Agreement (%)': hys_agr,
            'Exp3_Conf_Gap': hys_gap,
            'Exp4_Resolution_Rate (%)': rev_res,
            'Exp4_Mean_Lag': rev_lag,
            '3Class_Accuracy': tc['accuracy_3class'],
            'Coverage': tc['coverage'],
            'Selective_Accuracy': tc['selective_accuracy'],
            'Binary_Brier': bc['binary_brier_score'],
            'Binary_ECE': bc['binary_ece']
        })

    df_summary = pd.DataFrame(summary_rows)
    summary_path = os.path.join(out_tables_dir, "table_compact_summary.csv")
    df_summary.to_csv(summary_path, index=False)
    print(f"Saved: {summary_path}")

    # 4. Generate Plot: Per-Class Performance
    plt.style.use('seaborn-v0_8-whitegrid' if 'seaborn-v0_8-whitegrid' in plt.style.available else 'default')
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    systems_labels = [s.replace('_', '\n') for s in system_order]
    x = np.arange(len(system_order))
    width = 0.35

    # Left plot: TRUE vs FALSE F1 scores
    true_f1s = [df_threeclass.loc[df_threeclass['system_config'] == s, 'true_f1'].values[0] for s in system_order]
    false_f1s = [df_threeclass.loc[df_threeclass['system_config'] == s, 'false_f1'].values[0] for s in system_order]

    axes[0].bar(x - width/2, true_f1s, width, label='TRUE F1', color='#2b5c8f')
    axes[0].bar(x + width/2, false_f1s, width, label='FALSE F1', color='#d95f02')
    axes[0].set_ylabel('F1 Score')
    axes[0].set_title('Per-Class F1 Score (TRUE vs FALSE)')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(systems_labels, fontsize=9)
    axes[0].set_ylim(0, 1.1)
    axes[0].legend()

    # Right plot: Coverage vs Selective Accuracy
    coverages = [df_threeclass.loc[df_threeclass['system_config'] == s, 'coverage'].values[0] for s in system_order]
    sel_accs = [df_threeclass.loc[df_threeclass['system_config'] == s, 'selective_accuracy'].values[0] for s in system_order]

    axes[1].bar(x - width/2, coverages, width, label='Coverage (Committed %)', color='#7570b3')
    axes[1].bar(x + width/2, sel_accs, width, label='Selective Accuracy (Precision on Committed)', color='#1b9e77')
    axes[1].set_ylabel('Proportion')
    axes[1].set_title('Coverage vs. Selective Accuracy')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(systems_labels, fontsize=9)
    axes[1].set_ylim(0, 1.15)
    axes[1].legend()

    plt.tight_layout()
    plot_path = os.path.join(out_plots_dir, "fig_per_class_performance.png")
    plt.savefig(plot_path, dpi=300)
    plt.close()
    print(f"Saved: {plot_path}")

if __name__ == '__main__':
    generate_evaluation_artifacts()
