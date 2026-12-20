import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message="X does not have valid feature names")

import matplotlib

if "ipykernel" not in sys.modules:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from lightgbm import LGBMClassifier
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import silhouette_score
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.data_prep import (
    BILL_COLS,
    MONETARY_COLS,
    WinsorAndSignedLogTransformer,
    add_domain_features,
    build_preprocessor,
    load_and_audit_data,
    recode_implicit_missing,
)

sns.set_theme(style="whitegrid", context="paper", font_scale=1.05)


def compute_outlier_stats(series):
    """Return summary stats and Tukey 1.5*IQR outlier counts for a numeric column."""
    q1 = float(series.quantile(0.25))
    q3 = float(series.quantile(0.75))
    iqr = q3 - q1
    low = q1 - 1.5 * iqr
    high = q3 + 1.5 * iqr
    outliers = int(((series < low) | (series > high)).sum())
    return {
        "mean": float(series.mean()),
        "std": float(series.std()),
        "median": float(series.median()),
        "q1": q1,
        "q3": q3,
        "iqr": float(iqr),
        "min": float(series.min()),
        "max": float(series.max()),
        "skew": float(stats.skew(series)),
        "kurtosis": float(stats.kurtosis(series)),
        "iqr_outliers": outliers,
        "iqr_outlier_pct": float(outliers / len(series) * 100.0),
    }


def _plot_eda_drivers(dev_df, interaction_stats, spearman_corrs, out_path):
    """Plot PAY_0 step jump, PAY_0 x BILL_AMT1 interaction, and Spearman correlations."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))

    pay0_stats = dev_df.groupby("PAY_0")["DEFAULT"].agg(["count", "mean"]).reset_index()
    pay0_stats = pay0_stats[pay0_stats["PAY_0"] <= 4]  # group >=5 together due to small counts
    high_delay = dev_df[dev_df["PAY_0"] >= 5]
    if len(high_delay) > 0:
        pay0_stats = pd.concat([
            pay0_stats,
            pd.DataFrame([{"PAY_0": ">=5", "count": len(high_delay), "mean": high_delay["DEFAULT"].mean()}]),
        ], ignore_index=True)
    pay0_stats["label"] = pay0_stats["PAY_0"].astype(str)
    bar_colors = [
        "#4c72b0" if str(x) in {"-2", "-1", "0"} else "#dd8452" if str(x) == "1" else "#c44e52"
        for x in pay0_stats["label"]
    ]
    bars = axes[0].bar(pay0_stats["label"], pay0_stats["mean"] * 100, color=bar_colors)
    axes[0].axhline(
        dev_df["DEFAULT"].mean() * 100,
        color="black", linestyle="--", linewidth=1,
        label=f"Overall ({dev_df['DEFAULT'].mean()*100:.1f}%)",
    )
    for b in bars:
        h = b.get_height()
        y_txt = h + 1.5 if h > 24 else h / 2.0
        txt_col = "black" if h > 24 else "white"
        va_pos = "bottom" if h > 24 else "center"
        axes[0].text(
            b.get_x() + b.get_width() / 2, y_txt, f"{h:.0f}%",
            ha="center", va=va_pos, fontsize=8, fontweight="bold", color=txt_col,
        )
    axes[0].set_ylim(0, 90)
    axes[0].set_title("(a) Default Rate by PAY_0 Status", fontweight="bold")
    axes[0].set_xlabel("PAY_0 (-2: Inactive, -1: Duly, 0: Revolving, >=1: Delay)")
    axes[0].set_ylabel("Default Rate (%)")
    axes[0].legend(loc="upper left", fontsize=8)

    int_labels = ["No Delay\n(PAY_0 <= 0)", "Delayed Flag &\nBill <= 0 (Noise)", "Delayed Flag &\nBill > 0 (True Risk)"]
    int_rates = [
        dev_df.loc[dev_df["PAY_0"] <= 0, "DEFAULT"].mean() * 100,
        interaction_stats["delayed_nonpos_bill_rate"] * 100,
        interaction_stats["delayed_pos_bill_rate"] * 100,
    ]
    int_counts = [
        int((dev_df["PAY_0"] <= 0).sum()),
        interaction_stats["delayed_nonpos_bill_n"],
        interaction_stats["delayed_pos_bill_n"],
    ]
    b2 = axes[1].bar(int_labels, int_rates, color=["#4c72b0", "#e5ae38", "#c44e52"], width=0.55)
    for b, cnt in zip(b2, int_counts):
        axes[1].text(
            b.get_x() + b.get_width() / 2, b.get_height() + 1.5,
            f"{b.get_height():.1f}%\n(n={cnt:,})", ha="center", va="bottom", fontsize=8.5,
        )
    axes[1].set_ylim(0, 72)
    axes[1].set_title("(b) Multivariate Interaction: PAY_0 × BILL_AMT1", fontweight="bold")
    axes[1].set_ylabel("Default Rate (%)")

    corr_items = sorted(spearman_corrs.items(), key=lambda kv: abs(kv[1]["rho"]))
    names_c = [k for k, _ in corr_items]
    vals_c = [v["rho"] for _, v in corr_items]
    colors_c = ["#c44e52" if v > 0 else "#4c72b0" for v in vals_c]
    axes[2].barh(names_c, vals_c, color=colors_c)
    axes[2].axvline(0, color="black", linewidth=0.8)
    axes[2].set_title("(c) Spearman Correlation with Default", fontweight="bold")
    axes[2].set_xlabel("Spearman rho")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_preprocessing_ablation(dev_df, before_stats, after_stats, ablation_results, out_path):
    """Plot EDUCATION code recoding, before/after skewness, and 5-fold ablation curves."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    w = 0.38

    edu_raw = dev_df["EDUCATION"].value_counts().sort_index()
    edu_clean = recode_implicit_missing(dev_df)["EDUCATION"].fillna(dev_df["EDUCATION"].mode()[0]).value_counts().sort_index()
    edu_idx = sorted(set(edu_raw.index).union(set(edu_clean.index)))
    x_pos = np.arange(len(edu_idx))
    b_before = axes[0].bar(x_pos - w / 2, [edu_raw.get(k, 0) for k in edu_idx], width=w, label="Before (Undoc: 0,5,6)", color="#dd8452")
    b_after = axes[0].bar(x_pos + w / 2, [edu_clean.get(k, 0) for k in edu_idx], width=w, label="After Fold Mode Impute", color="#55a868")
    for idx_val, bb, ba in zip(edu_idx, b_before, b_after):
        if idx_val in {0, 5, 6}:
            axes[0].text(bb.get_x() + w / 2, bb.get_height() + 150, f"{int(bb.get_height())}→0", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#b04a1b")
        elif idx_val == 2:
            diff_val = int(ba.get_height() - bb.get_height())
            axes[0].text(ba.get_x() + w / 2, ba.get_height() + 150, f"+{diff_val}", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#2d6a3e")
    axes[0].set_ylim(0, 12800)
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels([str(int(k)) for k in edu_idx])
    axes[0].set_title("(a) Undocumented EDUCATION Handling", fontweight="bold")
    axes[0].set_xlabel("Education Code (1=Grad, 2=Univ, 3=HS, 4=Other; 0,5,6=Undoc)")
    axes[0].set_ylabel("Record Count (Dev Set)")
    axes[0].legend(fontsize=8)

    skew_cols = ["LIMIT_BAL", "BILL_AMT1", "BILL_AMT6", "PAY_AMT1", "PAY_AMT6"]
    before_skew = [abs(before_stats[c]["skew"]) for c in skew_cols]
    after_skew = [abs(after_stats[c]["skew"]) for c in skew_cols]
    x_s = np.arange(len(skew_cols))
    axes[1].bar(x_s - w / 2, before_skew, width=w, label="Raw (Extreme Outliers)", color="#c44e52")
    axes[1].bar(x_s + w / 2, after_skew, width=w, label="Winsor (1-99%) + Signed Log", color="#4c72b0")
    axes[1].set_xticks(x_s)
    axes[1].set_xticklabels(skew_cols, rotation=20, ha="right", fontsize=8.5)
    axes[1].set_title("(b) |Skewness| Before vs. After Transform", fontweight="bold")
    axes[1].set_ylabel("Absolute Skewness")
    axes[1].legend(fontsize=8)

    ab_df = pd.DataFrame(ablation_results)
    modes_order = ["raw", "cleaned", "engineered"]
    for model_name, color, marker in [("Logistic Regression", "#4c72b0", "o"), ("LightGBM", "#55a868", "s")]:
        sub = ab_df[ab_df["model"] == model_name].set_index("mode").loc[modes_order]
        axes[2].errorbar(
            ["Raw", "Cleaned", "Cleaned +\nEngineered"],
            sub["pr_auc_mean"], yerr=sub["pr_auc_std"],
            marker=marker, linewidth=2, capsize=4, label=f"{model_name} (PR-AUC)", color=color,
        )
    axes[2].set_title("(c) 5-Fold CV Ablation Impact", fontweight="bold")
    axes[2].set_ylabel("PR-AUC (Average Precision)")
    axes[2].legend(fontsize=8.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_clusters(pca_coords, pca, ordered_clusters, cluster_table, sil_score, out_path):
    """Plot PCA scatter colored by K-Means cluster and default rate per segment."""
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.3))
    rng = np.random.default_rng(42)
    sample_idx = rng.choice(len(pca_coords), size=min(4000, len(pca_coords)), replace=False)
    palette = ["#4c72b0", "#55a868", "#dd8452", "#c44e52"]

    for seg_id in range(4):
        mask = ordered_clusters[sample_idx] == seg_id
        rate_pct = cluster_table.loc[cluster_table["segment_id"] == seg_id, "default_rate"].values[0] * 100
        axes[0].scatter(
            pca_coords[sample_idx][mask, 0], pca_coords[sample_idx][mask, 1],
            s=10, alpha=0.45, color=palette[seg_id], label=f"Seg {seg_id+1} (Def: {rate_pct:.1f}%)",
        )
    axes[0].set_title(f"(a) K-Means (k=4) in PCA Space (Silh={sil_score:.2f})", fontweight="bold")
    axes[0].set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]*100:.1f}% var)")
    axes[0].set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]*100:.1f}% var)")
    axes[0].legend(fontsize=8, loc="upper right")

    seg_labels = [f"Seg {int(r['segment_id'])+1}\n(n={int(r['count']):,})" for _, r in cluster_table.iterrows()]
    bars_cl = axes[1].bar(seg_labels, cluster_table["default_rate"] * 100, color=palette)
    for b, (_, r) in zip(bars_cl, cluster_table.iterrows()):
        axes[1].text(
            b.get_x() + b.get_width() / 2, b.get_height() + 1.2,
            f"{r['default_rate']*100:.1f}%\nUtil:{r['avg_util']*100:.0f}%\nDelM:{r['avg_delay_months']:.1f}",
            ha="center", va="bottom", fontsize=7.8,
        )
    axes[1].set_ylim(0, max(cluster_table["default_rate"] * 100) + 18)
    axes[1].set_title("(b) Default Risk & Profile by Unsupervised Segment", fontweight="bold")
    axes[1].set_ylabel("Segment Default Rate (%)")

    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_eda_and_ablation(
    csv_path="data/default_credit_card_clients.csv",
    figures_dir="figures",
    outputs_dir="outputs",
):
    """Run dev-set EDA, clustering, and 5-fold preprocessing ablation, then save JSON and plots."""
    figures_dir = Path(figures_dir)
    outputs_dir = Path(outputs_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    df, audit = load_and_audit_data(csv_path)
    X = df.drop(columns=["DEFAULT"])
    y = df["DEFAULT"]

    # Hold out 20% for final testing before inspecting distributions or fitting transforms
    X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    dev_df = X_dev.copy()
    dev_df["DEFAULT"] = y_dev

    before_stats = {c: compute_outlier_stats(dev_df[c]) for c in ["LIMIT_BAL", "AGE", "BILL_AMT1", "BILL_AMT6", "PAY_AMT1", "PAY_AMT6"]}
    wl = WinsorAndSignedLogTransformer(0.01, 0.99, signed_log=True)
    transformed_mon = pd.DataFrame(wl.fit_transform(dev_df[MONETARY_COLS]), columns=MONETARY_COLS, index=dev_df.index)
    after_stats = {c: compute_outlier_stats(transformed_mon[c]) for c in ["LIMIT_BAL", "BILL_AMT1", "BILL_AMT6", "PAY_AMT1", "PAY_AMT6"]}

    dev_eng = add_domain_features(recode_implicit_missing(dev_df))
    spearman_corrs = {}
    for col in [
        "PAY_0", "PAY_2", "LIMIT_BAL", "BILL_AMT1", "PAY_AMT1", "AGE",
        "MAX_DELAY", "NUM_DELAYED_MONTHS", "NUM_SEVERE_DELAYS",
        "UTIL_1", "UTIL_MAX", "PAY_RATIO_1", "PAY_RATIO_TOTAL",
    ]:
        rho, pval = stats.spearmanr(dev_eng[col], dev_eng["DEFAULT"], nan_policy="omit")
        spearman_corrs[col] = {"rho": float(rho), "p_value": float(pval)}

    bill_corr = dev_df[BILL_COLS].corr(method="spearman")
    off_diag = bill_corr.values[np.triu_indices(len(BILL_COLS), k=1)]
    collinearity_summary = {
        "bill_spearman_min": float(off_diag.min()),
        "bill_spearman_mean": float(off_diag.mean()),
        "bill_spearman_max": float(off_diag.max()),
    }

    delayed_dev = dev_df[dev_df["PAY_0"] >= 1]
    ct = pd.crosstab(delayed_dev["BILL_AMT1"] > 0, delayed_dev["DEFAULT"])
    chi2, chi2_p, _, _ = stats.chi2_contingency(ct)
    interaction_stats = {
        "delayed_nonpos_bill_n": int(((dev_df["PAY_0"] >= 1) & (dev_df["BILL_AMT1"] <= 0)).sum()),
        "delayed_nonpos_bill_rate": float(dev_df.loc[(dev_df["PAY_0"] >= 1) & (dev_df["BILL_AMT1"] <= 0), "DEFAULT"].mean()),
        "delayed_pos_bill_n": int(((dev_df["PAY_0"] >= 1) & (dev_df["BILL_AMT1"] > 0)).sum()),
        "delayed_pos_bill_rate": float(dev_df.loc[(dev_df["PAY_0"] >= 1) & (dev_df["BILL_AMT1"] > 0), "DEFAULT"].mean()),
        "chi2_stat": float(chi2),
        "chi2_p_value": float(chi2_p),
    }

    cluster_features = ["LIMIT_BAL", "UTIL_MEAN", "PAY_RATIO_TOTAL", "MEAN_DELAY", "NUM_DELAYED_MONTHS", "INACTIVE_MONTHS"]
    cl_df = dev_eng[cluster_features].copy()
    cl_scaled = StandardScaler().fit_transform(WinsorAndSignedLogTransformer(0.01, 0.99, signed_log=True).fit_transform(cl_df))
    kmeans = KMeans(n_clusters=4, random_state=42, n_init=10)
    clusters = kmeans.fit_predict(cl_scaled)
    sil_score = float(silhouette_score(cl_scaled, clusters, sample_size=5000, random_state=42))
    pca = PCA(n_components=2, random_state=42)
    pca_coords = pca.fit_transform(cl_scaled)

    cluster_summary_df = dev_eng[cluster_features].copy()
    cluster_summary_df["cluster"] = clusters
    cluster_summary_df["DEFAULT"] = dev_df["DEFAULT"].values
    cluster_table = (
        cluster_summary_df.groupby("cluster")
        .agg(
            count=("DEFAULT", "size"),
            default_rate=("DEFAULT", "mean"),
            avg_limit=("LIMIT_BAL", "median"),
            avg_util=("UTIL_MEAN", "median"),
            avg_pay_ratio=("PAY_RATIO_TOTAL", "median"),
            avg_delay_months=("NUM_DELAYED_MONTHS", "mean"),
            avg_inactive_months=("INACTIVE_MONTHS", "mean"),
        )
        .reset_index()
        .sort_values("default_rate")
        .reset_index(drop=True)
    )
    rank_map = {int(row["cluster"]): idx for idx, row in cluster_table.iterrows()}
    ordered_clusters = np.array([rank_map[c] for c in clusters])
    cluster_table["segment_id"] = range(len(cluster_table))

    # Keep outer CV n_jobs=1 so LightGBM uses its own threads cleanly without loky contention
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    ablation_results = []
    for mode in ["raw", "cleaned", "engineered"]:
        ablation_models = [
            ("Logistic Regression", True, LogisticRegression(max_iter=1000, C=1.0, random_state=42)),
            ("LightGBM", False, LGBMClassifier(
                n_estimators=250, learning_rate=0.05, num_leaves=31,
                subsample_for_bin=50000, random_state=42, verbose=-1, n_jobs=-1,
            )),
        ]
        for model_name, scale_lin, estimator in ablation_models:
            pipe = Pipeline([
                ("prep", build_preprocessor(mode=mode, scale_for_linear=scale_lin)),
                ("clf", estimator),
            ])
            cv_out = cross_validate(
                pipe, X_dev, y_dev, cv=skf,
                scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision"},
                n_jobs=1,
            )
            ablation_results.append({
                "model": model_name,
                "mode": mode,
                "roc_auc_mean": float(cv_out["test_roc_auc"].mean()),
                "roc_auc_std": float(cv_out["test_roc_auc"].std()),
                "pr_auc_mean": float(cv_out["test_pr_auc"].mean()),
                "pr_auc_std": float(cv_out["test_pr_auc"].std()),
            })
        print(f"  ablation mode '{mode}' finished", flush=True)

    _plot_eda_drivers(dev_df, interaction_stats, spearman_corrs, figures_dir / "fig1_eda_risk_drivers.png")
    _plot_preprocessing_ablation(dev_df, before_stats, after_stats, ablation_results, figures_dir / "fig2_preprocessing_before_after.png")
    _plot_clusters(pca_coords, pca, ordered_clusters, cluster_table, sil_score, figures_dir / "fig3_unsupervised_segments.png")

    summary = {
        "audit": audit,
        "dev_rows": int(len(X_dev)),
        "test_rows": int(len(X_test)),
        "dev_default_rate": float(y_dev.mean()),
        "test_default_rate": float(y_test.mean()),
        "before_stats": before_stats,
        "after_stats": after_stats,
        "spearman_corrs": spearman_corrs,
        "collinearity_summary": collinearity_summary,
        "interaction_stats": interaction_stats,
        "unsupervised_segmentation": {
            "silhouette_score": sil_score,
            "pca_explained_variance_ratio": [float(v) for v in pca.explained_variance_ratio_],
            "clusters": cluster_table.to_dict(orient="records"),
        },
        "ablation_results": ablation_results,
    }
    with open(outputs_dir / "eda_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    res = run_eda_and_ablation()
    print("Ablation results:")
    for r in res["ablation_results"]:
        print(f"  {r['model']:20s} | {r['mode']:10s} | ROC-AUC={r['roc_auc_mean']:.4f}+/-{r['roc_auc_std']:.4f} | PR-AUC={r['pr_auc_mean']:.4f}+/-{r['pr_auc_std']:.4f}")
    print("\nClusters:")
    for c in res["unsupervised_segmentation"]["clusters"]:
        print(f"  Seg {c['segment_id']+1}: n={c['count']}, default={c['default_rate']*100:.2f}%, med_util={c['avg_util']:.2f}")
