import json
import pickle
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message="X does not have valid feature names")
warnings.filterwarnings("ignore", message="IProgress not found")

import matplotlib

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from lightgbm import LGBMClassifier
from scipy import stats
from sklearn.calibration import calibration_curve
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.data_prep import (
    build_preprocessor,
    get_transformed_feature_names,
    load_and_audit_data,
)

sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)

MODEL_COLORS = {
    "LightGBM": "#55a868",
    "XGBoost": "#dd8452",
    "Random Forest": "#8172b3",
    "Logistic Regression": "#4c72b0",
    "k-Nearest Neighbours": "#c44e52",
}


def expected_cost_per_1k(y_true, y_pred, fn_cost=5.0, fp_cost=1.0):
    """Return weighted misclassification cost normalized per 1,000 applicants."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return float((fp * fp_cost + fn * fn_cost) / len(y_true) * 1000.0)


def find_optimal_threshold(y_true, y_prob, fn_cost=5.0, fp_cost=1.0):
    """Grid-search the cutoff between 0.05 and 0.85 that gives the lowest cost."""
    thresholds = np.linspace(0.05, 0.85, 161)
    costs = [expected_cost_per_1k(y_true, (y_prob >= t).astype(int), fn_cost, fp_cost) for t in thresholds]
    best_idx = int(np.argmin(costs))
    return float(thresholds[best_idx]), float(costs[best_idx])


def bootstrap_metric_ci_and_diff(y_true, prob_a, prob_b, thresh_a, thresh_b, n_boot=1000, seed=42):
    """Run paired bootstrap resampling on the test predictions of two models."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    roc_a, roc_b, pr_a, pr_b, cost_a, cost_b = [], [], [], [], [], []

    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if len(np.unique(yt)) < 2:
            continue
        pa, pb = prob_a[idx], prob_b[idx]
        roc_a.append(roc_auc_score(yt, pa))
        roc_b.append(roc_auc_score(yt, pb))
        pr_a.append(average_precision_score(yt, pa))
        pr_b.append(average_precision_score(yt, pb))
        cost_a.append(expected_cost_per_1k(yt, (pa >= thresh_a).astype(int), 5.0, 1.0))
        cost_b.append(expected_cost_per_1k(yt, (pb >= thresh_b).astype(int), 5.0, 1.0))

    roc_diff = np.array(roc_a) - np.array(roc_b)
    pr_diff = np.array(pr_a) - np.array(pr_b)
    cost_diff = np.array(cost_a) - np.array(cost_b)

    p_roc = float(2 * min((roc_diff <= 0).mean(), (roc_diff >= 0).mean()))
    p_pr = float(2 * min((pr_diff <= 0).mean(), (pr_diff >= 0).mean()))
    p_cost = float(2 * min((cost_diff >= 0).mean(), (cost_diff <= 0).mean()))

    return {
        "roc_diff_mean": float(roc_diff.mean()),
        "roc_diff_ci95": [float(np.percentile(roc_diff, 2.5)), float(np.percentile(roc_diff, 97.5))],
        "roc_p_value": p_roc,
        "pr_diff_mean": float(pr_diff.mean()),
        "pr_diff_ci95": [float(np.percentile(pr_diff, 2.5)), float(np.percentile(pr_diff, 97.5))],
        "pr_p_value": p_pr,
        "cost_diff_mean": float(cost_diff.mean()),
        "cost_diff_ci95": [float(np.percentile(cost_diff, 2.5)), float(np.percentile(cost_diff, 97.5))],
        "cost_p_value": p_cost,
    }


def get_model_specs():
    """Define the five classifiers, whether they need scaled inputs, and tuning grids."""
    return {
        "Logistic Regression": {
            "scale_for_linear": True,
            "estimator": LogisticRegression(max_iter=1500, random_state=42),
            "param_grid": {"clf__C": [0.05, 0.25, 1.0, 5.0]},
            "status": "Linear baseline",
        },
        "Random Forest": {
            "scale_for_linear": False,
            "estimator": RandomForestClassifier(n_estimators=200, max_features="sqrt", random_state=42, n_jobs=-1),
            "param_grid": {
                "clf__max_depth": [10, 14],
                "clf__min_samples_leaf": [10, 25],
            },
            "status": "Bagging ensemble",
        },
        "XGBoost": {
            "scale_for_linear": False,
            "estimator": XGBClassifier(
                n_estimators=200,
                min_child_weight=10,
                subsample=0.8,
                colsample_bytree=0.8,
                tree_method="hist",
                eval_metric="logloss",
                random_state=42,
                n_jobs=-1,
            ),
            "param_grid": {
                "clf__max_depth": [3, 4],
                "clf__learning_rate": [0.03, 0.06],
            },
            "status": "Gradient boosting",
        },
        "LightGBM": {
            "scale_for_linear": False,
            "estimator": LGBMClassifier(
                n_estimators=200,
                min_child_samples=30,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                random_state=42,
                verbose=-1,
                n_jobs=-1,
            ),
            "param_grid": {
                "clf__num_leaves": [15, 31],
                "clf__learning_rate": [0.03, 0.06],
            },
            "status": "Gradient boosting",
        },
        "k-Nearest Neighbours": {
            "scale_for_linear": True,
            "estimator": KNeighborsClassifier(n_jobs=-1),
            "param_grid": {
                "clf__n_neighbors": [25, 55],
                "clf__weights": ["uniform", "distance"],
            },
            "status": "Rejected baseline",
        },
    }


def _plot_model_curves(specs, winner_name, y_test, test_probs_all, test_metrics_all, cv_summary, out_path):
    """Plot ROC curves, Precision-Recall curves, and train vs. validation AUC."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    for name in specs:
        fpr, tpr, _ = roc_curve(y_test, test_probs_all[name])
        auc_val = test_metrics_all[name]["roc_auc"]
        ls = "--" if name == "k-Nearest Neighbours" else "-"
        lw = 2.2 if name == winner_name else 1.6
        axes[0].plot(fpr, tpr, linestyle=ls, linewidth=lw, color=MODEL_COLORS[name], label=f"{name} ({auc_val:.3f})")
    axes[0].plot([0, 1], [0, 1], "k:", linewidth=1)
    axes[0].set_title("(a) Held-Out Test ROC Curves", fontweight="bold")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate (Recall)")
    axes[0].legend(fontsize=7.8, loc="lower right")

    baseline_pr = y_test.mean()
    for name in specs:
        prec, rec, _ = precision_recall_curve(y_test, test_probs_all[name])
        ap_val = test_metrics_all[name]["pr_auc"]
        ls = "--" if name == "k-Nearest Neighbours" else "-"
        lw = 2.2 if name == winner_name else 1.6
        axes[1].plot(rec, prec, linestyle=ls, linewidth=lw, color=MODEL_COLORS[name], label=f"{name} ({ap_val:.3f})")
    axes[1].axhline(baseline_pr, color="black", linestyle=":", linewidth=1, label=f"No-Skill ({baseline_pr:.3f})")
    axes[1].set_title("(b) Held-Out Test Precision-Recall Curves", fontweight="bold")
    axes[1].set_xlabel("Recall (Default Detection)")
    axes[1].set_ylabel("Precision")
    axes[1].legend(fontsize=7.8, loc="upper right")

    model_order = ["LightGBM", "XGBoost", "Random Forest", "Logistic Regression", "k-Nearest Neighbours"]
    short_names = ["LightGBM", "XGBoost", "RF", "LogReg", "kNN\n(Rejected)"]
    x_m = np.arange(len(model_order))
    tr_aucs = [cv_summary[m]["train_roc_auc_mean"] for m in model_order]
    va_aucs = [cv_summary[m]["val_roc_auc_mean"] for m in model_order]
    va_stds = [cv_summary[m]["val_roc_auc_std"] for m in model_order]
    w = 0.36
    axes[2].bar(x_m - w / 2, tr_aucs, width=w, color="#a1c9f4", label="CV Train ROC-AUC")
    axes[2].bar(x_m + w / 2, va_aucs, yerr=va_stds, capsize=3, width=w, color="#4c72b0", label="CV Val ROC-AUC (±SD)")
    axes[2].set_xticks(x_m)
    axes[2].set_xticklabels(short_names, fontsize=8.5)
    axes[2].set_ylim(0.65, 0.90)
    axes[2].set_title("(c) Nested 5-Fold Train vs. Val AUC", fontweight="bold")
    axes[2].set_ylabel("ROC-AUC")
    axes[2].legend(fontsize=8, loc="lower left")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_cost_and_calibration(winner_name, y_test, test_probs_all, test_metrics_all, cv_summary, out_path):
    """Plot threshold cost curve, confusion matrix at optimal cutoff, and calibration curves."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))

    taus = np.linspace(0.05, 0.80, 151)
    for name in [winner_name, "Logistic Regression", "k-Nearest Neighbours"]:
        costs_curve = [expected_cost_per_1k(y_test, (test_probs_all[name] >= t).astype(int), 5.0, 1.0) for t in taus]
        axes[0].plot(taus, costs_curve, color=MODEL_COLORS[name], linewidth=1.8, label=name)
    win_tau = cv_summary[winner_name]["oof_opt_tau"]
    axes[0].axvline(0.50, color="gray", linestyle="--", linewidth=1.2, label="Default τ = 0.50")
    axes[0].axvline(win_tau, color="#55a868", linestyle="-.", linewidth=1.5, label=f"CV-Optimal τ* = {win_tau:.2f}")
    axes[0].set_title("(a) Expected Cost vs. Threshold (FN:FP = 5:1)", fontweight="bold")
    axes[0].set_xlabel("Classification Threshold (τ)")
    axes[0].set_ylabel("Cost Units per 1,000 Applicants")
    axes[0].legend(fontsize=7.8)

    cm = test_metrics_all[winner_name]["confusion_matrix_opt"]
    cm_arr = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    sns.heatmap(
        cm_arr, annot=True, fmt="d", cmap="Blues", cbar=False, ax=axes[1],
        xticklabels=["Pred Non-Def", "Pred Default"],
        yticklabels=["Actual Non-Def", "Actual Default"],
    )
    axes[1].set_title(f"(b) {winner_name} Test CM at τ*={win_tau:.2f}", fontweight="bold")

    calib_order = list(dict.fromkeys([winner_name, "LightGBM", "XGBoost", "Random Forest", "Logistic Regression", "k-Nearest Neighbours"]))
    for name in calib_order:
        prob_true, prob_pred = calibration_curve(y_test, test_probs_all[name], n_bins=10, strategy="quantile")
        brier = test_metrics_all[name]["brier_score"]
        axes[2].plot(prob_pred, prob_true, marker="o", markersize=3.5, linewidth=1.5, color=MODEL_COLORS[name], label=f"{name} (Brier={brier:.3f})")
    axes[2].plot([0, 1], [0, 1], "k:", linewidth=1)
    axes[2].set_title("(c) Probability Calibration (Held-Out Test)", fontweight="bold")
    axes[2].set_xlabel("Mean Predicted Default Probability")
    axes[2].set_ylabel("Observed Default Fraction")
    axes[2].legend(fontsize=7.5, loc="upper left")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_shap_and_latency(winner_name, shap_df, cv_summary, test_metrics_all, out_path):
    """Plot top 12 SHAP importances and accuracy vs. inference time bubble chart."""
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))

    top_shap = shap_df.head(12).iloc[::-1]
    axes[0].barh(top_shap["feature"], top_shap["mean_abs_shap"], color="#4c72b0")
    axes[0].set_title(f"(a) Global SHAP Importance ({winner_name}, Top 12)", fontweight="bold")
    axes[0].set_xlabel("Mean |SHAP value| (log-odds impact)")

    model_order = ["LightGBM", "XGBoost", "Random Forest", "Logistic Regression", "k-Nearest Neighbours"]
    latencies = [cv_summary[m]["test_infer_ms_1k"] for m in model_order]
    pr_aucs = [test_metrics_all[m]["pr_auc"] for m in model_order]
    sizes = [max(cv_summary[m]["model_size_kb"], 50) * 0.10 for m in model_order]
    label_offsets = {
        "XGBoost": (8, 2),
        "LightGBM": (12, -16),
        "Random Forest": (10, -4),
        "Logistic Regression": (8, 6),
        "k-Nearest Neighbours": (-26, 18),
    }
    for m, lat, pr, sz in zip(model_order, latencies, pr_aucs, sizes):
        axes[1].scatter(lat, pr, s=min(max(sz, 80), 850), color=MODEL_COLORS[m], alpha=0.85, edgecolors="black", linewidth=1)
        dx, dy = label_offsets[m]
        axes[1].annotate(
            f"{m}\n({lat:.1f} ms/1k)",
            (lat, pr),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8,
            fontweight="bold" if m in {winner_name, "k-Nearest Neighbours"} else "normal",
            arrowprops={"arrowstyle": "-", "color": "gray", "lw": 0.7} if m in {"LightGBM", "XGBoost"} else None,
        )
    axes[1].set_xlim(3, 95)
    axes[1].set_ylim(0.521, 0.571)
    axes[1].set_title("(b) Accuracy vs. Inference Latency (Marker Size ~ Model KB)", fontweight="bold")
    axes[1].set_xlabel("Test Inference Latency (ms per 1,000 predictions)")
    axes[1].set_ylabel("Held-Out Test PR-AUC")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_training_and_evaluation(
    csv_path="data/default_credit_card_clients.csv",
    figures_dir="figures",
    outputs_dir="outputs",
):
    """Run nested 5x3 CV, test-set evaluation, bootstrap tests, threshold tuning, and SHAP."""
    figures_dir = Path(figures_dir)
    outputs_dir = Path(outputs_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    df, _ = load_and_audit_data(csv_path)
    X = df.drop(columns=["DEFAULT"])
    y = df["DEFAULT"].to_numpy()

    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)

    outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    specs = get_model_specs()

    cv_summary = {}
    oof_probs_all = {}
    test_probs_all = {}
    test_metrics_all = {}
    fitted_models = {}

    for name, spec in specs.items():
        print(f"Nested 5x3 CV: {name}", flush=True)
        fold_records = []
        oof_probs = np.zeros(len(X_dev), dtype=float)

        for fold_idx, (tr_idx, val_idx) in enumerate(outer_cv.split(X_dev, y_dev)):
            X_tr, X_val = X_dev.iloc[tr_idx], X_dev.iloc[val_idx]
            y_tr, y_val = y_dev[tr_idx], y_dev[val_idx]

            pipe = Pipeline([
                ("prep", build_preprocessor(mode="engineered", scale_for_linear=spec["scale_for_linear"])),
                ("clf", spec["estimator"]),
            ])
            gs = GridSearchCV(estimator=pipe, param_grid=spec["param_grid"], cv=inner_cv, scoring="roc_auc", n_jobs=1, refit=False)
            gs.fit(X_tr, y_tr)
            best_params = gs.best_params_

            # Refit a clean single pipeline so fit_time excludes inner grid search overhead
            single_pipe = Pipeline([
                ("prep", build_preprocessor(mode="engineered", scale_for_linear=spec["scale_for_linear"])),
                ("clf", spec["estimator"]),
            ])
            single_pipe.set_params(**best_params)
            t0 = time.perf_counter()
            single_pipe.fit(X_tr, y_tr)
            fit_time = time.perf_counter() - t0

            tr_prob = single_pipe.predict_proba(X_tr)[:, 1]
            t_inf0 = time.perf_counter()
            val_prob = single_pipe.predict_proba(X_val)[:, 1]
            infer_time_ms_1k = (time.perf_counter() - t_inf0) * 1000.0 / (len(X_val) / 1000.0)

            oof_probs[val_idx] = val_prob
            val_pred_05 = (val_prob >= 0.50).astype(int)

            fold_records.append({
                "fold": fold_idx + 1,
                "best_params": best_params,
                "train_roc_auc": float(roc_auc_score(y_tr, tr_prob)),
                "val_roc_auc": float(roc_auc_score(y_val, val_prob)),
                "val_pr_auc": float(average_precision_score(y_val, val_prob)),
                "val_brier": float(brier_score_loss(y_val, val_prob)),
                "val_f1_05": float(f1_score(y_val, val_pred_05)),
                "val_bal_acc_05": float(balanced_accuracy_score(y_val, val_pred_05)),
                "val_acc_05": float(accuracy_score(y_val, val_pred_05)),
                "fit_time_s": float(fit_time),
                "infer_ms_1k": float(infer_time_ms_1k),
            })
            print(f"  fold {fold_idx+1}/5: val_roc={fold_records[-1]['val_roc_auc']:.4f} ({fit_time:.2f}s)", flush=True)

        opt_tau, oof_opt_cost = find_optimal_threshold(y_dev, oof_probs, fn_cost=5.0, fp_cost=1.0)
        oof_cost_05 = expected_cost_per_1k(y_dev, (oof_probs >= 0.50).astype(int), 5.0, 1.0)

        print(f"  fitting {name} on full Dev set and scoring Test set...", flush=True)
        final_pipe = Pipeline([
            ("prep", build_preprocessor(mode="engineered", scale_for_linear=spec["scale_for_linear"])),
            ("clf", spec["estimator"]),
        ])
        final_gs = GridSearchCV(estimator=final_pipe, param_grid=spec["param_grid"], cv=outer_cv, scoring="roc_auc", n_jobs=1, refit=False)
        final_gs.fit(X_dev, y_dev)

        best_model = Pipeline([
            ("prep", build_preprocessor(mode="engineered", scale_for_linear=spec["scale_for_linear"])),
            ("clf", spec["estimator"]),
        ])
        best_model.set_params(**final_gs.best_params_)
        t_f0 = time.perf_counter()
        best_model.fit(X_dev, y_dev)
        final_fit_time = time.perf_counter() - t_f0

        model_size_kb = len(pickle.dumps(best_model)) / 1024.0

        t_te0 = time.perf_counter()
        test_prob = best_model.predict_proba(X_test)[:, 1]
        test_infer_ms_1k = (time.perf_counter() - t_te0) * 1000.0 / (len(X_test) / 1000.0)
        dev_prob = best_model.predict_proba(X_dev)[:, 1]

        pred_05 = (test_prob >= 0.50).astype(int)
        pred_opt = (test_prob >= opt_tau).astype(int)

        fold_df = pd.DataFrame(fold_records)
        cv_summary[name] = {
            "status": spec["status"],
            "best_params_full_dev": final_gs.best_params_,
            "fold_val_roc_aucs": [float(v) for v in fold_df["val_roc_auc"]],
            "fold_val_pr_aucs": [float(v) for v in fold_df["val_pr_auc"]],
            "train_roc_auc_mean": float(fold_df["train_roc_auc"].mean()),
            "val_roc_auc_mean": float(fold_df["val_roc_auc"].mean()),
            "val_roc_auc_std": float(fold_df["val_roc_auc"].std()),
            "val_pr_auc_mean": float(fold_df["val_pr_auc"].mean()),
            "val_pr_auc_std": float(fold_df["val_pr_auc"].std()),
            "val_brier_mean": float(fold_df["val_brier"].mean()),
            "val_brier_std": float(fold_df["val_brier"].std()),
            "val_f1_05_mean": float(fold_df["val_f1_05"].mean()),
            "oof_opt_tau": float(opt_tau),
            "oof_cost_05": float(oof_cost_05),
            "oof_cost_opt": float(oof_opt_cost),
            "final_fit_time_s": float(final_fit_time),
            "test_infer_ms_1k": float(test_infer_ms_1k),
            "model_size_kb": float(model_size_kb),
        }

        tn, fp, fn, tp = confusion_matrix(y_test, pred_opt, labels=[0, 1]).ravel()
        test_metrics_all[name] = {
            "train_roc_auc_full": float(roc_auc_score(y_dev, dev_prob)),
            "roc_auc": float(roc_auc_score(y_test, test_prob)),
            "pr_auc": float(average_precision_score(y_test, test_prob)),
            "brier_score": float(brier_score_loss(y_test, test_prob)),
            "acc_05": float(accuracy_score(y_test, pred_05)),
            "bal_acc_05": float(balanced_accuracy_score(y_test, pred_05)),
            "f1_default_05": float(f1_score(y_test, pred_05)),
            "macro_f1_05": float(f1_score(y_test, pred_05, average="macro")),
            "cost_05_ratio5": float(expected_cost_per_1k(y_test, pred_05, 5.0, 1.0)),
            "opt_tau": float(opt_tau),
            "acc_opt": float(accuracy_score(y_test, pred_opt)),
            "bal_acc_opt": float(balanced_accuracy_score(y_test, pred_opt)),
            "precision_opt": float(precision_score(y_test, pred_opt)),
            "recall_opt": float(recall_score(y_test, pred_opt)),
            "f1_default_opt": float(f1_score(y_test, pred_opt)),
            "macro_f1_opt": float(f1_score(y_test, pred_opt, average="macro")),
            "cost_opt_ratio5": float(expected_cost_per_1k(y_test, pred_opt, 5.0, 1.0)),
            "confusion_matrix_opt": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        }

        oof_probs_all[name] = oof_probs
        test_probs_all[name] = test_prob
        fitted_models[name] = best_model

    winner_name = max(
        [m for m in specs if m != "k-Nearest Neighbours"],
        key=lambda m: cv_summary[m]["val_roc_auc_mean"],
    )

    print("Running bootstrap tests, cost sweep, SHAP, and plots...", flush=True)
    stat_tests = {}
    for comp in specs:
        if comp == winner_name:
            continue
        boot = bootstrap_metric_ci_and_diff(
            y_test,
            test_probs_all[winner_name],
            test_probs_all[comp],
            cv_summary[winner_name]["oof_opt_tau"],
            cv_summary[comp]["oof_opt_tau"],
            n_boot=1000,
            seed=42,
        )
        t_stat, t_p = stats.ttest_rel(
            cv_summary[winner_name]["fold_val_roc_aucs"],
            cv_summary[comp]["fold_val_roc_aucs"],
        )
        stat_tests[f"{winner_name}_vs_{comp}"] = {
            "cv_paired_t_stat": float(t_stat),
            "cv_paired_t_p": float(t_p),
            "test_bootstrap": boot,
        }

    cost_sensitivity = []
    naive_preds = np.zeros_like(y_test)
    for ratio in [3.0, 5.0, 8.0, 10.0]:
        row = {"fn_fp_ratio": ratio, "naive_approve_all_cost": expected_cost_per_1k(y_test, naive_preds, ratio, 1.0)}
        for m in ["Logistic Regression", "Random Forest", "XGBoost", winner_name]:
            tau_r, _ = find_optimal_threshold(y_dev, oof_probs_all[m], fn_cost=ratio, fp_cost=1.0)
            row[f"{m}_tau"] = tau_r
            row[f"{m}_cost_opt"] = expected_cost_per_1k(y_test, (test_probs_all[m] >= tau_r).astype(int), ratio, 1.0)
            row[f"{m}_cost_05"] = expected_cost_per_1k(y_test, (test_probs_all[m] >= 0.50).astype(int), ratio, 1.0)
        cost_sensitivity.append(row)

    winner_pipe = fitted_models[winner_name]
    winner_prep = winner_pipe.named_steps["prep"]
    winner_clf = winner_pipe.named_steps["clf"]
    feature_names = get_transformed_feature_names(winner_prep)

    X_test_sample = X_test.iloc[:1500]
    X_test_trans = winner_prep.transform(X_test_sample)
    explainer = shap.TreeExplainer(winner_clf)
    shap_vals_raw = explainer.shap_values(X_test_trans)
    if isinstance(shap_vals_raw, list):
        shap_vals = shap_vals_raw[1]
    elif shap_vals_raw.ndim == 3:
        shap_vals = shap_vals_raw[:, :, 1]
    else:
        shap_vals = shap_vals_raw

    shap_df = pd.DataFrame({
        "feature": feature_names,
        "mean_abs_shap": np.abs(shap_vals).mean(axis=0),
    }).sort_values("mean_abs_shap", ascending=False)

    lr_pipe = fitted_models["Logistic Regression"]
    lr_names = get_transformed_feature_names(lr_pipe.named_steps["prep"])
    lr_coefs = lr_pipe.named_steps["clf"].coef_[0]
    lr_coef_df = pd.DataFrame({
        "feature": lr_names,
        "coef": lr_coefs,
        "odds_ratio": np.exp(lr_coefs),
        "abs_coef": np.abs(lr_coefs),
    }).sort_values("abs_coef", ascending=False)

    _plot_model_curves(specs, winner_name, y_test, test_probs_all, test_metrics_all, cv_summary, figures_dir / "fig4_model_comparison_roc_pr.png")
    _plot_cost_and_calibration(winner_name, y_test, test_probs_all, test_metrics_all, cv_summary, figures_dir / "fig5_cost_and_calibration.png")
    _plot_shap_and_latency(winner_name, shap_df, cv_summary, test_metrics_all, figures_dir / "fig6_explainability_and_cost.png")

    results = {
        "winner_model": winner_name,
        "cv_summary": cv_summary,
        "test_metrics": test_metrics_all,
        "statistical_tests": stat_tests,
        "cost_sensitivity": cost_sensitivity,
        "top_15_shap": shap_df.head(15).to_dict(orient="records"),
        "top_15_lr_coefs": lr_coef_df.head(15).to_dict(orient="records"),
    }
    with open(outputs_dir / "model_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    return results


if __name__ == "__main__":
    res = run_training_and_evaluation()
    print(f"\nBest model: {res['winner_model']}")
    print("\nNested CV & Held-Out Test summary:")
    for m, tm in res["test_metrics"].items():
        cv = res["cv_summary"][m]
        print(
            f"{m:22s} | CV ROC={cv['val_roc_auc_mean']:.4f}+/-{cv['val_roc_auc_std']:.4f} "
            f"| Test ROC={tm['roc_auc']:.4f} | Test PR={tm['pr_auc']:.4f} "
            f"| Brier={tm['brier_score']:.4f} | Cost@0.5={tm['cost_05_ratio5']:.1f} "
            f"| Cost@tau*({tm['opt_tau']:.2f})={tm['cost_opt_ratio5']:.1f} "
            f"| Infer={cv['test_infer_ms_1k']:.1f}ms"
        )
