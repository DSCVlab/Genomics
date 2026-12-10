import argparse, numpy as np, pandas as pd
from sklearn.feature_selection import f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, average_precision_score, balanced_accuracy_score

ap = argparse.ArgumentParser()
ap.add_argument("--data", required=True); ap.add_argument("--status", required=True)
ap.add_argument("--id-col"); ap.add_argument("--label-col"); ap.add_argument("--study-col")
ap.add_argument("--data-label-col", help="label column inside the parquet (used as y)")
ap.add_argument("--status-label-col", help="text label column in status file, only for a consistency check")
ap.add_argument("--data-id-col", help="sample-ID column in the parquet (omit if IDs are the index)")
ap.add_argument("--k", type=int, default=300); ap.add_argument("--out", default="loso_results.csv")
a = ap.parse_args()

X = pd.read_parquet(a.data); S = pd.read_csv(a.status)
print("parquet shape:", X.shape, "| first columns:", list(X.columns[:5]), "| index:", X.index[:3].tolist())
print("status columns:", S.columns.tolist())
if not (a.id_col and a.study_col and (a.label_col or a.data_label_col)):
    raise SystemExit("Now rerun with --id-col, --label-col, --study-col (and --data-id-col if needed).")
if a.data_id_col: X = X.set_index(a.data_id_col)
X.index = X.index.astype(str); S[a.id_col] = S[a.id_col].astype(str)
S = S.set_index(a.id_col)
common = X.index.intersection(S.index)
assert len(common) == len(X) == len(S), f"ID mismatch: X={len(X)} S={len(S)} common={len(common)}"
S = S.loc[common]; X = X.loc[common]
if a.data_label_col:
    y = X[a.data_label_col].astype(int).values; X = X.drop(columns=[a.data_label_col])
else:
    y = S[a.label_col].astype(int).values
if a.status_label_col:
    print("\nCONSISTENCY CHECK (parquet label vs status-file label; each row must map to ONE column):")
    print(pd.crosstab(pd.Series(y, index=common, name="parquet_label"), S[a.status_label_col].astype(str)))
X = X.select_dtypes("number"); g = S[a.study_col].astype(str).values
print("\nsamples per study x class:"); print(pd.crosstab(pd.Series(g, name="study"), pd.Series(y, name="label"), margins=True))
print("samples, genes:", X.shape, "| class counts:", np.bincount(y))
Xv = X.values.astype(float)

rows = []
for study in sorted(set(g)):
    te = g == study
    if len(set(y[te])) < 2: continue     
    tr = ~te
    F, _ = f_classif(Xv[tr], y[tr]); F = np.nan_to_num(F)
    idx = np.argsort(F)[::-1][:a.k]              # selection uses training studies only
    models = {"logistic_regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, class_weight="balanced")),
              "random_forest": RandomForestClassifier(n_estimators=500, class_weight="balanced", n_jobs=-1, random_state=42)}
    for name, m in models.items():
        m.fit(Xv[tr][:, idx], y[tr]); p = m.predict_proba(Xv[te][:, idx])[:, 1]
        rows.append(dict(held_out_study=study, model=name, n_test=int(te.sum()), n_class0=int((y[te]==0).sum()),
                         n_class1=int((y[te]==1).sum()), roc_auc=roc_auc_score(y[te], p),
                         pr_auc=average_precision_score(y[te], p),
                         balanced_acc=balanced_accuracy_score(y[te], (p>=0.5).astype(int))))
r = pd.DataFrame(rows); print(r.round(4).to_string(index=False)); r.to_csv(a.out, index=False)
print("\nmean ROC-AUC by model:\n", r.groupby("model").roc_auc.mean().round(4))
