"""
Data integrity / alignment check for the genomic parquet used by pipeline.py

Usage:
    python3 verify_data.py --data-path /path/to/processed_data.parquet
    python3 verify_data.py --data-path /path/to/processed_data.parquet --max-genes 5000 --out check_plots
"""
import argparse
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import f_classif
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score

EXCLUDE = {"SampleID", "label", "class_weight", "fold", "split"}


def flag(ok, msg_ok, msg_bad):
    print(("  [OK]   " if ok else "  [WARN] ") + (msg_ok if ok else msg_bad))
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-path", required=True)
    ap.add_argument("--max-genes", type=int, default=5000,
                    help="top-variance genes used for the model/PCA checks (speed)")
    ap.add_argument("--out", default="data_check")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    issues = 0

    df = pd.read_parquet(args.data_path)
    print(f"\nLoaded {df.shape[0]:,} rows x {df.shape[1]:,} columns")

    # ---- 1. structure -------------------------------------------------
    print("\n1) STRUCTURE")
    issues += not flag("label" in df.columns, "'label' column present", "'label' column MISSING")
    has_id = "SampleID" in df.columns
    flag(has_id, "'SampleID' column present",
         "no SampleID: pipeline.py will generate IDs with monotonically_increasing_id(), "
         "which is tied to partitioning - add a real stable ID")
    gene_cols = [c for c in df.columns if c not in EXCLUDE]
    non_numeric = [c for c in gene_cols if not pd.api.types.is_numeric_dtype(df[c])]
    issues += not flag(not non_numeric, f"all {len(gene_cols):,} gene columns numeric",
                       f"{len(non_numeric)} non-numeric gene columns, e.g. {non_numeric[:5]}")
    gene_cols = [c for c in gene_cols if c not in non_numeric]
    dup_cols = df.columns[df.columns.duplicated()].tolist()
    issues += not flag(not dup_cols, "no duplicated column names", f"duplicated columns: {dup_cols[:5]}")

    # ---- 2. labels ----------------------------------------------------
    print("\n2) LABELS")
    y = df["label"]
    issues += not flag(y.notna().all(), "no null labels", f"{y.isna().sum()} null labels")
    vals = sorted(y.dropna().unique().tolist())
    issues += not flag(set(vals) <= {0, 1, 0.0, 1.0}, f"labels are binary {vals}",
                       f"unexpected label values: {vals}")
    print("  class counts:", y.value_counts().to_dict())
    minority = y.value_counts(normalize=True).min()
    flag(minority >= 0.10, f"minority class = {minority:.1%}", f"strong imbalance, minority = {minority:.1%}")
    y = y.astype(int).to_numpy()

    # ---- 3. IDs / duplicates -----------------------------------------
    print("\n3) DUPLICATES")
    if has_id:
        n_dup_id = df["SampleID"].duplicated().sum()
        issues += not flag(n_dup_id == 0, "SampleIDs unique", f"{n_dup_id} duplicated SampleIDs")
    X_all = df[gene_cols]
    dup_rows = X_all.duplicated(keep=False)
    issues += not flag(dup_rows.sum() == 0, "no identical expression rows",
                       f"{dup_rows.sum()} rows have identical expression vectors")
    if dup_rows.any():
        g = df[dup_rows].groupby(list(gene_cols[:50]))["label"].nunique()
        conflict = int((g > 1).sum())
        issues += not flag(conflict == 0, "duplicate rows share the same label",
                           f"{conflict} duplicate groups have CONFLICTING labels (likely misalignment)")

    # ---- 4. values ----------------------------------------------------
    print("\n4) VALUES")
    X = X_all.to_numpy(dtype=np.float64)
    n_nan, n_inf = int(np.isnan(X).sum()), int(np.isinf(X).sum())
    issues += not flag(n_nan == 0, "no NaN", f"{n_nan:,} NaN cells "
                       f"({np.isnan(X).any(axis=0).sum()} genes, {np.isnan(X).any(axis=1).sum()} samples)")
    issues += not flag(n_inf == 0, "no Inf", f"{n_inf:,} Inf cells")
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    print(f"  min={X.min():.3f}  max={X.max():.3f}  mean={X.mean():.3f}  std={X.std():.3f}")
    flag(X.max() < 50, "range looks log-scaled / normalised",
         "max value is large - data may be raw counts, not log/normalised")
    gene_var = X.var(axis=0)
    const = int((gene_var == 0).sum())
    flag(const == 0, "no constant genes", f"{const:,} constant (zero-variance) genes")
    row_mean = X.mean(axis=1)
    z = (row_mean - row_mean.mean()) / (row_mean.std() + 1e-12)
    flag((np.abs(z) < 5).all(), "no extreme sample-level outliers",
         f"{int((np.abs(z) >= 5).sum())} samples with |z|>=5 on mean expression (batch/scale problem?)")

    # ---- 5. alignment tests ------------------------------------------
    print("\n5) ALIGNMENT (does expression actually carry the label signal?)")
    top = np.argsort(gene_var)[::-1][:args.max_genes]
    Xs = X[:, top]

    f_vals, _ = f_classif(Xs, y)
    f_vals = np.nan_to_num(f_vals)
    print(f"  ANOVA F: max={f_vals.max():.1f}, median={np.median(f_vals):.2f}, "
          f"genes with F>10: {(f_vals > 10).sum()}")

    skf = StratifiedKFold(5, shuffle=True, random_state=0)
    rf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=0, min_samples_leaf=3)
    real = roc_auc_score(y, cross_val_predict(rf, Xs, y, cv=skf, method="predict_proba")[:, 1])

    rng = np.random.default_rng(0)
    shuf = roc_auc_score(y, cross_val_predict(rf, Xs, rng.permutation(y), cv=skf,
                                              method="predict_proba")[:, 1])
    shifted = roc_auc_score(y, cross_val_predict(rf, Xs, np.roll(y, 1), cv=skf,
                                                 method="predict_proba")[:, 1])
    print(f"  5-fold CV AUC  real labels={real:.3f} | shuffled labels={shuf:.3f} | "
          f"labels shifted by 1 row={shifted:.3f}")
    issues += not flag(real > 0.7, "real labels are clearly predictable",
                       "real-label AUC is low -> labels may be misaligned with samples "
                       "(or the data has no signal)")
    flag(abs(shuf - 0.5) < 0.1, "shuffled-label AUC ~0.5 (no leakage)",
         "shuffled-label AUC far from 0.5 -> leakage / duplicated samples")
    flag(real - shifted > 0.1, "shifting labels destroys the signal (rows aligned)",
         "shifting labels barely changes AUC -> rows may be sorted by label or misaligned")

    # ---- 6. PCA plot --------------------------------------------------
    print("\n6) PCA PLOT")
    Xc = Xs - Xs.mean(axis=0)
    pcs = PCA(n_components=2, random_state=0).fit_transform(Xc)
    plt.figure(figsize=(7, 6))
    for lab, col in [(0, "#2E86AB"), (1, "#C73E1D")]:
        m = y == lab
        plt.scatter(pcs[m, 0], pcs[m, 1], s=12, alpha=0.6, c=col, label=f"label={lab}")
    plt.xlabel("PC1"); plt.ylabel("PC2"); plt.legend(); plt.title("PCA coloured by label")
    plt.savefig(os.path.join(args.out, "pca_by_label.png"), dpi=200, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(7, 4))
    plt.hist(row_mean, bins=50)
    plt.xlabel("per-sample mean expression"); plt.title("Sample mean distribution")
    plt.savefig(os.path.join(args.out, "sample_mean_hist.png"), dpi=200, bbox_inches="tight")
    plt.close()
    print(f"  saved plots to {args.out}/")

    print("\n" + "=" * 60)
    print("RESULT:", "no blocking issues found" if issues == 0 else f"{issues} blocking issue(s) - see [WARN] above")
    print("=" * 60)


if __name__ == "__main__":
    main()