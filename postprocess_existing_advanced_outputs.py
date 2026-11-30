from __future__ import annotations

import ast
import json
import math
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.patches import Patch
from scipy.stats import kruskal, pearsonr, spearmanr, ttest_1samp


PROJECT_DIR = Path(__file__).resolve().parent
SEED = 42
N_BOOT = 2000
METRICS = [
    "mean_accuracy",
    "mean_precision",
    "mean_recall",
    "mean_f1",
    "mean_auc",
    "mean_gmean",
    "mean_overfit_gap",
]


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def savefig(path: Path, fig=None) -> None:
    if fig is None:
        fig = plt.gcf()
    ensure_dir(path.parent)
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def parse_list(value):
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        value = value.strip()
        if value.startswith("[") and value.endswith("]"):
            try:
                parsed = ast.literal_eval(value)
                if isinstance(parsed, list):
                    return parsed
            except Exception:
                return []
    return []


def bootstrap_ci(values, n_boot=N_BOOT, ci=0.95, seed=SEED):
    values = pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy(dtype=float)
    if len(values) == 0:
        return float("nan"), float("nan"), float("nan")
    if len(values) == 1:
        v = float(values[0])
        return v, v, v
    rng = np.random.default_rng(seed)
    boots = rng.choice(values, size=(n_boot, len(values)), replace=True).mean(axis=1)
    lo = np.percentile(boots, (1 - ci) / 2 * 100)
    hi = np.percentile(boots, (1 + ci) / 2 * 100)
    return float(values.mean()), float(lo), float(hi)


def cohens_d(values, mu0):
    values = pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy(dtype=float)
    if len(values) < 2:
        return float("nan")
    sd = float(np.std(values, ddof=1))
    if sd == 0:
        if values.mean() > mu0:
            return float("inf")
        if values.mean() < mu0:
            return float("-inf")
        return 0.0
    return float((values.mean() - mu0) / sd)


def effect_label(value):
    if not np.isfinite(value):
        return "very large"
    ad = abs(value)
    if ad < 0.2:
        return "negligible"
    if ad < 0.5:
        return "small"
    if ad < 0.8:
        return "medium"
    if ad < 1.2:
        return "large"
    return "very large"


def bh_fdr(p_values):
    p_values = np.asarray(p_values, dtype=float)
    adjusted = np.full_like(p_values, np.nan, dtype=float)
    valid = ~np.isnan(p_values)
    p = p_values[valid]
    if len(p) == 0:
        return adjusted
    order = np.argsort(p)
    ranked = p[order]
    m = len(ranked)
    raw_adj = ranked * m / np.arange(1, m + 1)
    monotone = np.minimum.accumulate(raw_adj[::-1])[::-1]
    monotone = np.clip(monotone, 0, 1)
    out = np.empty_like(monotone)
    out[order] = monotone
    adjusted[valid] = out
    return adjusted


def load_results(root: Path, final_subdir: str | None = None):
    result_base = root / final_subdir if final_subdir else root
    candidates = [
        result_base / "all_results_final.csv",
        result_base / "all_results_checkpoint.csv",
        root / "all_results_final.csv",
        root / "all_results_checkpoint.csv",
    ]
    for path in candidates:
        if path.exists():
            df = pd.read_csv(path)
            break
    else:
        raise FileNotFoundError(f"No all_results_final/checkpoint CSV found under {root}")

    df = df.copy()
    for col in df.columns:
        if col.startswith("mean_") or col.startswith("std_") or col in [
            "n_samples",
            "n_classes",
            "n_genes_total",
            "n_genes_selected",
            "imbalance_ratio",
        ]:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ["fold_f1s", "fold_accs", "fold_aucs"]:
        if col in df.columns:
            df[col] = df[col].apply(parse_list)
    if "cancer_type" not in df.columns and "name" in df.columns:
        df["cancer_type"] = df["name"].astype(str).str.split("_").str[0]
    ok_df = df[df.get("mean_f1", pd.Series(index=df.index, dtype=float)).notna()].copy()
    return df, ok_df, path, result_base


def metric_summary(ok_df: pd.DataFrame):
    rows = []
    for metric in METRICS:
        if metric not in ok_df.columns:
            continue
        vals = pd.to_numeric(ok_df[metric], errors="coerce")
        mean, lo, hi = bootstrap_ci(vals)
        rows.append(
            {
                "metric": metric,
                "n": int(vals.notna().sum()),
                "mean": mean,
                "ci95_low": lo,
                "ci95_high": hi,
                "min": float(vals.min()) if vals.notna().any() else np.nan,
                "max": float(vals.max()) if vals.notna().any() else np.nan,
            }
        )
    return pd.DataFrame(rows)


def aggregate_plots(ok_df: pd.DataFrame, out_dir: Path) -> None:
    agg_dir = ensure_dir(out_dir / "aggregate")
    type_order = sorted(ok_df["cancer_type"].dropna().unique())

    summary = metric_summary(ok_df)
    summary.to_csv(agg_dir / "metric_summary_with_ci.csv", index=False)

    if type_order:
        type_f1 = [ok_df[ok_df["cancer_type"] == t]["mean_f1"].dropna().values for t in type_order]
        fig, ax = plt.subplots(figsize=(max(10, len(type_order) * 1.4), 6))
        bp = ax.boxplot(type_f1, tick_labels=type_order, patch_artist=True, medianprops=dict(color="black", lw=2))
        for patch, color in zip(bp["boxes"], plt.cm.Set2(np.linspace(0, 1, len(type_order)))):
            patch.set_facecolor(color)
        for row in ok_df.itertuples():
            if pd.isna(row.mean_f1) or row.cancer_type not in type_order:
                continue
            jx = type_order.index(row.cancer_type) + 1
            ax.scatter(jx + np.random.uniform(-0.15, 0.15), row.mean_f1, s=25, c="black", alpha=0.5, zorder=5)
        ax.axhline(0.5, color="red", ls="--", alpha=0.5, label="50% baseline")
        ax.set_title("TransCanNet - F1 by cancer type", fontsize=14, fontweight="bold")
        ax.set_xlabel("Cancer type")
        ax.set_ylabel("Mean F1 (cross-validation)")
        ax.legend()
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        savefig(agg_dir / "01_f1_by_cancer_type.png", fig)

    fig, axes = plt.subplots(1, 4, figsize=(18, 6))
    for ax, metric, color in zip(
        axes,
        ["mean_accuracy", "mean_f1", "mean_auc", "mean_gmean"],
        ["steelblue", "coral", "seagreen", "mediumpurple"],
    ):
        if metric not in ok_df:
            ax.axis("off")
            continue
        vals = pd.to_numeric(ok_df[metric], errors="coerce").dropna()
        ax.boxplot(vals, patch_artist=True, boxprops=dict(facecolor=color, alpha=0.6), medianprops=dict(color="black", lw=2))
        ax.scatter(np.ones(len(vals)) + np.random.uniform(-0.1, 0.1, len(vals)), vals, s=20, c="black", alpha=0.4, zorder=5)
        mean, sd = vals.mean(), vals.std()
        ax.axhline(mean, color="red", ls="--", lw=1)
        ax.text(1.18, mean + 0.01, f"{mean:.3f}+/-{sd:.3f}", fontsize=8, color="red")
        ax.set_title(metric.replace("mean_", "").upper())
        ax.set_xticks([])
        ax.set_ylabel("Score")
        ax.set_ylim(0, 1.05)
    fig.suptitle("TransCanNet - metric distributions", fontsize=13, fontweight="bold")
    plt.tight_layout()
    savefig(agg_dir / "02_metric_distributions.png", fig)

    heat_cols = [c for c in ["mean_accuracy", "mean_f1", "mean_auc", "mean_gmean", "mean_overfit_gap"] if c in ok_df]
    if heat_cols and "name" in ok_df:
        heat_data = ok_df.set_index("name")[heat_cols].sort_values("mean_f1", ascending=False)
        fig, ax = plt.subplots(figsize=(9, max(8, len(heat_data) * 0.22)))
        sns.heatmap(
            heat_data,
            ax=ax,
            cmap="RdYlGn",
            vmin=0,
            vmax=1,
            annot=(len(heat_data) <= 40),
            fmt=".2f",
            linewidths=0.3,
            linecolor="white",
            cbar_kws={"shrink": 0.6},
        )
        ax.set_title("TransCanNet - all datasets", fontsize=12, fontweight="bold")
        ax.set_xticklabels([c.replace("mean_", "").upper() for c in heat_data.columns], rotation=30, ha="right")
        plt.tight_layout()
        savefig(agg_dir / "03_performance_heatmap.png", fig)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    for ax, xcol, xlabel in [
        (axes[0], "n_samples", "Number of samples"),
        (axes[1], "imbalance_ratio", "Imbalance ratio"),
        (axes[2], "n_classes", "Number of classes"),
    ]:
        if xcol not in ok_df:
            ax.axis("off")
            continue
        x = pd.to_numeric(ok_df[xcol], errors="coerce").to_numpy(dtype=float)
        y = pd.to_numeric(ok_df["mean_f1"], errors="coerce").to_numpy(dtype=float)
        valid = ~(np.isnan(x) | np.isnan(y))
        ax.scatter(x[valid], y[valid], s=50, alpha=0.7, c="steelblue")
        if valid.sum() > 2:
            r, p = pearsonr(x[valid], y[valid])
            ax.set_title(f"r={r:.3f}, p={p:.3f}", fontsize=10)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Mean F1")
        ax.set_ylim(-0.05, 1.05)
    fig.suptitle("F1 vs dataset properties", fontsize=12, fontweight="bold")
    plt.tight_layout()
    savefig(agg_dir / "04_f1_vs_properties.png", fig)

    if "mean_overfit_gap" in ok_df and "name" in ok_df:
        fig, ax = plt.subplots(figsize=(10, max(4, len(ok_df) * 0.18)))
        sd = ok_df.sort_values("mean_overfit_gap")
        bar_c = ["#2ecc71" if g < 0.05 else "#e67e22" if g < 0.15 else "#e74c3c" for g in sd["mean_overfit_gap"]]
        ax.barh(range(len(sd)), sd["mean_overfit_gap"], color=bar_c)
        ax.set_yticks(range(len(sd)))
        ax.set_yticklabels(sd["name"], fontsize=6)
        ax.axvline(0.05, color="orange", ls="--", lw=1)
        ax.axvline(0.15, color="red", ls="--", lw=1)
        ax.legend(
            handles=[
                Patch(color="#2ecc71", label="< 5% no overfit"),
                Patch(color="#e67e22", label="5-15% mild"),
                Patch(color="#e74c3c", label="> 15% warning"),
            ],
            fontsize=8,
        )
        ax.set_title("Overfitting gap per dataset", fontsize=12, fontweight="bold")
        ax.set_xlabel("train_acc - val_acc at best epoch")
        plt.tight_layout()
        savefig(agg_dir / "05_overfitting_analysis.png", fig)


def statistical_analysis(ok_df: pd.DataFrame, out_dir: Path):
    stat_dir = ensure_dir(out_dir / "statistical")
    type_order = sorted(ok_df["cancer_type"].dropna().unique())
    stat_rows = []

    for _, row in ok_df.iterrows():
        fold_accs = row.get("fold_accs", [])
        if not isinstance(fold_accs, list) or len(fold_accs) < 2:
            fold_accs = [row.get("mean_accuracy", np.nan)] * max(2, int(row.get("n_classes", 2)))
        fold_accs = pd.to_numeric(pd.Series(fold_accs), errors="coerce").dropna().to_numpy(dtype=float)
        n_classes = int(row.get("n_classes", 2)) if not pd.isna(row.get("n_classes", np.nan)) else 2
        chance = 1.0 / max(n_classes, 1)
        if len(fold_accs) >= 2:
            if np.std(fold_accs, ddof=1) == 0:
                if fold_accs.mean() > chance:
                    t_stat, p_raw = float("inf"), 0.0
                elif fold_accs.mean() == chance:
                    t_stat, p_raw = 0.0, 1.0
                else:
                    t_stat, p_raw = float("-inf"), 1.0
            else:
                t_res = ttest_1samp(fold_accs, popmean=chance, alternative="greater")
                t_stat, p_raw = float(t_res.statistic), float(t_res.pvalue)
        else:
            t_stat, p_raw = float("nan"), float("nan")
        d = cohens_d(fold_accs, chance)
        mean, lo, hi = bootstrap_ci(fold_accs)
        stat_rows.append(
            {
                "name": row["name"],
                "cancer_type": row["cancer_type"],
                "n_classes": n_classes,
                "chance_level": round(chance, 4),
                "mean_acc": round(mean, 4),
                "acc_ci_lo": round(lo, 4),
                "acc_ci_hi": round(hi, 4),
                "t_stat": t_stat,
                "p_raw": p_raw,
                "cohens_d": d,
                "effect_size": effect_label(d),
            }
        )

    stat_df = pd.DataFrame(stat_rows)
    stat_df["p_fdr"] = bh_fdr(stat_df["p_raw"].to_numpy(dtype=float))
    stat_df["significant_fdr"] = stat_df["p_fdr"] < 0.05
    merge_cols = [c for c in ["name", "mean_f1", "mean_auc", "mean_gmean", "mean_overfit_gap"] if c in ok_df.columns]
    stat_merged = stat_df.merge(ok_df[merge_cols], on="name", how="left") if "name" in merge_cols else stat_df
    stat_merged.to_csv(stat_dir / "per_dataset_stats.csv", index=False)

    groups = [ok_df[ok_df["cancer_type"] == t]["mean_f1"].dropna().values for t in type_order]
    valid_groups = [g for g in groups if len(g) >= 2]
    if len(valid_groups) >= 2:
        h_stat, kw_p = kruskal(*valid_groups)
        h_stat, kw_p = float(h_stat), float(kw_p)
    else:
        h_stat, kw_p = float("nan"), float("nan")

    corr_results = {}
    for feat in ["n_samples", "n_classes", "imbalance_ratio"]:
        if feat not in ok_df:
            continue
        x = pd.to_numeric(ok_df[feat], errors="coerce").to_numpy(dtype=float)
        y = pd.to_numeric(ok_df["mean_f1"], errors="coerce").to_numpy(dtype=float)
        valid = ~(np.isnan(x) | np.isnan(y))
        if valid.sum() > 4:
            rho, p_val = spearmanr(x[valid], y[valid])
            corr_results[feat] = {"rho": float(rho), "p": float(p_val), "n": int(valid.sum())}

    summary = {
        "generated": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "n_datasets": int(len(ok_df)),
        "n_significant_fdr": int(stat_df["significant_fdr"].sum()),
        "kruskal_h": h_stat,
        "kruskal_p": kw_p,
        "spearman": corr_results,
    }
    (stat_dir / "statistical_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    plot_statistical_figures(ok_df, stat_df, type_order, h_stat, kw_p, stat_dir)
    return stat_df, summary


def plot_statistical_figures(ok_df, stat_df, type_order, h_stat, kw_p, stat_dir):
    fig, ax = plt.subplots(figsize=(max(12, len(stat_df) * 0.18), 6))
    sd_s = stat_df.sort_values("mean_acc", ascending=False).reset_index(drop=True)
    errs = np.array([sd_s["mean_acc"] - sd_s["acc_ci_lo"], sd_s["acc_ci_hi"] - sd_s["mean_acc"]])
    errs = np.nan_to_num(errs, nan=0.0)
    colors = ["#2ecc71" if s else "#e74c3c" for s in sd_s["significant_fdr"]]
    ax.bar(sd_s.index, sd_s["mean_acc"], color=colors, alpha=0.75, edgecolor="white", yerr=errs, capsize=2, error_kw={"lw": 1})
    ax.scatter(sd_s.index, sd_s["chance_level"], c="black", marker="_", s=60, zorder=5)
    ax.legend(handles=[Patch(color="#2ecc71", label="FDR significant"), Patch(color="#e74c3c", label="Not significant")])
    ax.set_xticks(sd_s.index)
    ax.set_xticklabels(sd_s["name"].astype(str).str.split("_").str[-1], rotation=90, fontsize=6)
    ax.set_ylabel("CV accuracy (mean +/- 95% CI)")
    ax.set_title("TransCanNet vs chance (Benjamini-Hochberg FDR)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    savefig(stat_dir / "A_accuracy_vs_chance.png", fig)

    fig, ax = plt.subplots(figsize=(max(12, len(stat_df) * 0.18), 5))
    sd_e = stat_df.copy()
    finite_d = sd_e["cohens_d"].replace([np.inf, -np.inf], np.nan)
    max_finite = finite_d.max(skipna=True)
    sd_e["plot_d"] = sd_e["cohens_d"].replace(np.inf, max(2.0, max_finite if pd.notna(max_finite) else 2.0))
    sd_e["plot_d"] = sd_e["plot_d"].replace(-np.inf, -2.0)
    sd_e = sd_e.sort_values("plot_d", ascending=False).reset_index(drop=True)
    ax.bar(sd_e.index, sd_e["plot_d"], color=plt.cm.RdYlGn(np.clip(sd_e["plot_d"] / 5, 0, 1)), edgecolor="white")
    for thresh, label, color in [(0.2, "small", "orange"), (0.5, "medium", "green"), (0.8, "large", "blue"), (1.2, "very large", "purple")]:
        ax.axhline(thresh, color=color, ls="--", lw=1, alpha=0.6, label=f"d={thresh} ({label})")
    ax.set_xticks(sd_e.index)
    ax.set_xticklabels(sd_e["name"].astype(str).str.split("_").str[-1], rotation=90, fontsize=6)
    ax.set_ylabel("Cohen's d")
    ax.set_title("Effect size above random chance", fontsize=12, fontweight="bold")
    ax.legend(fontsize=8)
    plt.tight_layout()
    savefig(stat_dir / "B_cohens_d.png", fig)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, col, title in [(axes[0], "p_raw", "Raw p-values"), (axes[1], "p_fdr", "FDR-adjusted (BH)")]:
        vals = -np.log10(np.clip(pd.to_numeric(stat_df[col], errors="coerce").fillna(1).to_numpy(dtype=float), 1e-10, 1))
        colors = ["#2ecc71" if v > -np.log10(0.05) else "#bdc3c7" for v in vals]
        ax.bar(range(len(vals)), vals, color=colors)
        ax.axhline(-np.log10(0.05), color="red", ls="--", label="p=0.05")
        ax.set_xlabel("Dataset index")
        ax.set_ylabel("-log10(p)")
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=8)
    fig.suptitle("Statistical significance vs chance", fontsize=12, fontweight="bold")
    plt.tight_layout()
    savefig(stat_dir / "C_pvalue_landscape.png", fig)

    if type_order:
        fig, ax = plt.subplots(figsize=(max(10, len(type_order) * 1.3), 5))
        bp = ax.boxplot([ok_df[ok_df["cancer_type"] == t]["mean_f1"].dropna().values for t in type_order], tick_labels=type_order, patch_artist=True, medianprops=dict(color="black", lw=2))
        for patch, color in zip(bp["boxes"], plt.cm.Set3(np.linspace(0, 1, len(type_order)))):
            patch.set_facecolor(color)
        kw_lbl = f"H={h_stat:.2f}, p={kw_p:.3f}" if not np.isnan(h_stat) else "n/a"
        ax.set_title(f"F1 by cancer type | Kruskal-Wallis {kw_lbl}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Cancer type")
        ax.set_ylabel("Mean F1")
        ax.set_ylim(0, 1.1)
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        savefig(stat_dir / "D_kruskal_wallis.png", fig)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, feat, xlabel in [
        (axes[0], "n_samples", "Number of samples"),
        (axes[1], "n_classes", "Number of classes"),
        (axes[2], "imbalance_ratio", "Imbalance ratio"),
    ]:
        if feat not in ok_df:
            ax.axis("off")
            continue
        x = pd.to_numeric(ok_df[feat], errors="coerce").to_numpy(dtype=float)
        y = pd.to_numeric(ok_df["mean_f1"], errors="coerce").to_numpy(dtype=float)
        valid = ~(np.isnan(x) | np.isnan(y))
        rho, p_val = float("nan"), float("nan")
        if valid.sum() > 2:
            rho, p_val = spearmanr(x[valid], y[valid])
            if np.unique(x[valid]).size > 1:
                slope, intercept = np.polyfit(x[valid], y[valid], 1)
                xr = np.linspace(x[valid].min(), x[valid].max(), 100)
                ax.plot(xr, slope * xr + intercept, "r--", lw=1.5)
        ax.scatter(x[valid], y[valid], s=50, alpha=0.7, c="steelblue")
        ax.set_title(f"Spearman rho={rho:+.3f}, p={p_val:.3f}", fontsize=10)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Mean F1")
    fig.suptitle("Spearman correlations (F1 vs dataset properties)", fontsize=12, fontweight="bold")
    plt.tight_layout()
    savefig(stat_dir / "E_spearman.png", fig)


def aggregate_xai(dataset_root: Path, out_dir: Path):
    agg_dir = ensure_dir(out_dir / "aggregate")
    shap_rows, gene_rows, class_rows, status_rows = [], [], [], []
    skip_dirs = {"aggregate", "analysis", "comparison", "logs", "metrics", "source_bootstrap", "statistical", "tuning", "figures", "tables", "bioinformatics", "xai", "review", "jupyter_runtime"}

    for ds_dir in sorted([p for p in dataset_root.iterdir() if p.is_dir() and p.name not in skip_dirs]):
        xai_dir = ds_dir / "xai"
        if not xai_dir.exists():
            continue
        status_rows.append(
            {
                "dataset": ds_dir.name,
                "has_shap_summary": (xai_dir / "shap_summary.csv").exists(),
                "has_gene_importance": (xai_dir / "gene_importance.csv").exists(),
                "has_class_attributions": (xai_dir / "class_attributions.csv").exists(),
                "has_html_report": (xai_dir / "transformers_interpret.html").exists(),
                "has_local_arrays": (xai_dir / "shap_values.npy").exists(),
            }
        )
        if (xai_dir / "shap_summary.csv").exists():
            df = pd.read_csv(xai_dir / "shap_summary.csv")
            df["dataset"] = ds_dir.name
            shap_rows.append(df)
        if (xai_dir / "gene_importance.csv").exists():
            df = pd.read_csv(xai_dir / "gene_importance.csv")
            df["dataset"] = ds_dir.name
            gene_rows.append(df)
        if (xai_dir / "class_attributions.csv").exists():
            df = pd.read_csv(xai_dir / "class_attributions.csv")
            df["dataset"] = ds_dir.name
            class_rows.append(df)

    shap_all = pd.concat(shap_rows, ignore_index=True) if shap_rows else pd.DataFrame()
    gene_all = pd.concat(gene_rows, ignore_index=True) if gene_rows else pd.DataFrame()
    class_all = pd.concat(class_rows, ignore_index=True) if class_rows else pd.DataFrame()
    status = pd.DataFrame(status_rows)
    shap_all.to_csv(agg_dir / "shap_summary_all_datasets.csv", index=False)
    gene_all.to_csv(agg_dir / "gene_importance_all_datasets.csv", index=False)
    class_all.to_csv(agg_dir / "class_attributions_all_datasets.csv", index=False)
    status.to_csv(agg_dir / "xai_artifact_status.csv", index=False)

    recurrent = pd.DataFrame()
    if not shap_all.empty and "gene" in shap_all.columns:
        candidates = [c for c in ["shap_importance", "importance", "mean_abs_importance", "score"] if c in shap_all.columns]
        imp_col = candidates[0] if candidates else [c for c in shap_all.columns if c not in ["rank", "gene", "dataset"]][0]
        recurrent = (
            shap_all.groupby("gene")
            .agg(n_datasets=("dataset", "nunique"), mean_shap=(imp_col, "mean"))
            .sort_values(["n_datasets", "mean_shap"], ascending=False)
            .reset_index()
        )
        recurrent.to_csv(agg_dir / "recurrent_shap_genes.csv", index=False)
        top = recurrent.head(25).sort_values("mean_shap")
        fig, ax = plt.subplots(figsize=(8, max(5, len(top) * 0.25)))
        ax.barh(top["gene"], top["mean_shap"], color="#0f766e")
        ax.set_xlabel("Mean SHAP-like importance")
        ax.set_title("Recurrent SHAP-important genes")
        plt.tight_layout()
        savefig(agg_dir / "recurrent_shap_genes.png", fig)

    return {
        "xai_datasets": int(len(status)),
        "shap_rows": int(len(shap_all)),
        "gene_rows": int(len(gene_all)),
        "class_rows": int(len(class_all)),
        "recurrent_rows": int(len(recurrent)),
    }


def baseline_audit(ok_df: pd.DataFrame, out_dir: Path):
    baseline_path = PROJECT_DIR / "CuMiDa_result_final_with_gmean - Copy.csv"
    if not baseline_path.exists() or "name" not in ok_df.columns:
        return None
    comparison_dir = ensure_dir(out_dir / "comparison")
    base_df = pd.read_csv(baseline_path).rename(columns={"file_name": "name", "G Mean": "baseline_gmean"})
    if "name" in base_df.columns:
        base_df = base_df.drop_duplicates(subset=["name"], keep="first")
    keep = [c for c in ["name", "base_accuracy", "base_accuracy2", "baseline_gmean", "decision"] if c in base_df.columns]
    merged = ok_df.merge(base_df[keep], on="name", how="left")
    for col in ["base_accuracy", "base_accuracy2", "baseline_gmean"]:
        if col in merged:
            merged[col] = pd.to_numeric(merged[col], errors="coerce")
    if "base_accuracy" in merged:
        merged["delta_vs_base_accuracy"] = merged["mean_accuracy"] - merged["base_accuracy"]
        merged["beats_base_accuracy"] = merged["delta_vs_base_accuracy"] > 0
    if "base_accuracy2" in merged:
        merged["delta_vs_base_accuracy2"] = merged["mean_accuracy"] - merged["base_accuracy2"]
        merged["beats_base_accuracy2"] = merged["delta_vs_base_accuracy2"] > 0
    if "baseline_gmean" in merged:
        merged["delta_gmean_vs_baseline"] = merged["mean_gmean"] - merged["baseline_gmean"]
        merged["improves_gmean"] = merged["delta_gmean_vs_baseline"] > 0
    merged.to_csv(comparison_dir / "final_baseline_audit.csv", index=False)

    if "delta_vs_base_accuracy2" in merged:
        audit_cols = ["name", "mean_accuracy", "base_accuracy2", "delta_vs_base_accuracy2"]
        biggest_gains = merged.sort_values("delta_vs_base_accuracy2", ascending=False).head(15)[audit_cols]
        biggest_losses = merged.sort_values("delta_vs_base_accuracy2", ascending=True).head(15)[audit_cols]
        biggest_gains.to_csv(comparison_dir / "top_gains_vs_base2.csv", index=False)
        biggest_losses.to_csv(comparison_dir / "top_losses_vs_base2.csv", index=False)
        plot_df = pd.concat([biggest_gains.assign(group="Largest gains"), biggest_losses.assign(group="Largest losses")], ignore_index=True)
        plot_df = plot_df.sort_values("delta_vs_base_accuracy2")
        fig, ax = plt.subplots(figsize=(10, max(6, 0.35 * len(plot_df))))
        colors = ["#0f766e" if x >= 0 else "#b91c1c" for x in plot_df["delta_vs_base_accuracy2"]]
        ax.barh(plot_df["name"], plot_df["delta_vs_base_accuracy2"], color=colors)
        ax.axvline(0, color="black", lw=1, ls="--")
        ax.set_xlabel("TransCanNet accuracy - base_accuracy2")
        ax.set_title("Largest gains and losses vs base_accuracy2", fontsize=12, fontweight="bold")
        plt.tight_layout()
        savefig(comparison_dir / "final_gains_losses_vs_base2.png", fig)

    return {
        "rows": int(len(merged)),
        "comparison_dir": str(comparison_dir),
    }


def write_summary(collection, out_dir, results_path, all_results, ok_df, stat_summary, xai_summary):
    agg_summary_path = out_dir / "aggregate" / "metric_summary_with_ci.csv"
    metrics_text = "Metric summary not available."
    if agg_summary_path.exists():
        summary_df = pd.read_csv(agg_summary_path)
        metrics_text = "\n".join(
            f"- {r.metric}: mean={r.mean:.4f}, 95% CI [{r.ci95_low:.4f}, {r.ci95_high:.4f}], range [{r.min:.4f}, {r.max:.4f}]"
            for r in summary_df.itertuples()
        )

    report = f"""# {collection} Post-Processing Summary

Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}

This report was generated without retraining. It reads existing saved result CSVs and XAI artifacts.

## Source

- Results CSV: `{results_path}`
- Output folder: `{out_dir}`
- Successful datasets: {len(ok_df)} / {len(all_results)}

## Aggregate Metrics

{metrics_text}

## Statistical Validation

- Significant above chance after FDR: {stat_summary.get('n_significant_fdr')} / {stat_summary.get('n_datasets')}
- Kruskal-Wallis H: {stat_summary.get('kruskal_h')}
- Kruskal-Wallis p: {stat_summary.get('kruskal_p')}

## XAI Aggregation

- XAI dataset folders summarized: {xai_summary.get('xai_datasets')}
- SHAP rows: {xai_summary.get('shap_rows')}
- Gene-importance rows: {xai_summary.get('gene_rows')}
- Class-attribution rows: {xai_summary.get('class_rows')}
- Recurrent-gene rows: {xai_summary.get('recurrent_rows')}
"""
    path = out_dir / "POSTPROCESS_SUMMARY.md"
    path.write_text(report, encoding="utf-8")
    return path


def process_collection(collection, root, final_subdir=None, do_baseline=False):
    root = PROJECT_DIR / root
    all_results, ok_df, results_path, result_base = load_results(root, final_subdir)
    out_dir = result_base
    aggregate_plots(ok_df, out_dir)
    stat_df, stat_summary = statistical_analysis(ok_df, out_dir)
    xai_summary = aggregate_xai(out_dir, out_dir)
    baseline_summary = baseline_audit(ok_df, out_dir) if do_baseline else None
    report_path = write_summary(collection, out_dir, results_path, all_results, ok_df, stat_summary, xai_summary)
    return {
        "collection": collection,
        "results_path": str(results_path),
        "output_dir": str(out_dir),
        "n_results": int(len(all_results)),
        "n_success": int(len(ok_df)),
        "n_significant_fdr": stat_summary.get("n_significant_fdr"),
        "xai_summary": xai_summary,
        "baseline_summary": baseline_summary,
        "report_path": str(report_path),
    }


def main():
    summaries = [
        process_collection("CuMiDa advanced", Path("results") / "TransCanNet_Advanced", final_subdir="final", do_baseline=True),
        process_collection("BarraCurda advanced", Path("results") / "BarraCurda_Advanced", final_subdir=None, do_baseline=False),
    ]
    out_path = PROJECT_DIR / "results" / "advanced_postprocess_summary.json"
    out_path.write_text(json.dumps(summaries, indent=2), encoding="utf-8")
    print(json.dumps(summaries, indent=2))
    print(f"Post-processing summary written to {out_path}")


if __name__ == "__main__":
    main()
