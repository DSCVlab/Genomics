#!/usr/bin/env python3
"""Both-engine report from pipeline results (does not modify pipeline.py).
Reads, per method / seed / engine:
  Spark  : <results>/<method>/seed_<S>/metrics.json, predictions_test.parquet
  sklearn: <results>/<method>/seed_<S>/engine_sklearn/metrics.json, predictions_test.parquet
Confusion counts come from TP/TN/FP/FN in metrics.json, i.e. at the threshold chosen on the
validation split (not 0.5). ROC/PR curves come from the saved test probabilities.
Usage: python make_report.py --results results_nocombat --out report_nocombat
"""
import argparse, json, os
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve

MODELS = ["logistic_regression", "random_forest", "gradient_boosting", "stacking_ensemble"]
MLAB = {"logistic_regression": "LR", "random_forest": "RF",
        "gradient_boosting": "GBT", "stacking_ensemble": "Stacking"}
METHODS = ["rf", "anova", "pca", "hybrid"]
MEAN_COLS = ["ROC-AUC", "PR-AUC", "Balanced Accuracy", "F1-score", "Macro-F1", "MCC",
             "Sensitivity", "Specificity", "Accuracy"]

ap = argparse.ArgumentParser()
ap.add_argument("--results", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)


def seed_dirs(method_dir):
    out = {}
    if not os.path.isdir(method_dir):
        return out
    for d in os.listdir(method_dir):
        if d.startswith("seed_") and d[5:].isdigit():
            out[int(d[5:])] = os.path.join(method_dir, d)
    return dict(sorted(out.items()))


def engine_dir(sd, engine):
    return sd if engine == "spark" else os.path.join(sd, "engine_sklearn")


def macro_mcc(m):
    tp, tn, fp, fn = (float(m[k]) for k in ("TP", "TN", "FP", "FN"))
    f1_1 = 2 * tp / max(2 * tp + fp + fn, 1e-12)
    f1_0 = 2 * tn / max(2 * tn + fn + fp, 1e-12)
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / den if den > 0 else 0.0
    return (f1_1 + f1_0) / 2, mcc


rows, cms = [], {}
for method in METHODS:
    for engine in ("spark", "sklearn"):
        for seed, sd in seed_dirs(os.path.join(a.results, method)).items():
            mp = os.path.join(engine_dir(sd, engine), "metrics.json")
            if not os.path.exists(mp):
                continue
            with open(mp) as f:
                met = json.load(f)
            for model in MODELS:
                m = met.get(model)
                if not m or "TP" not in m:
                    continue
                r = dict(m)
                r["Macro-F1"], r["MCC"] = macro_mcc(m)
                r.update(method=method, engine=engine, seed=seed, model=model)
                rows.append(r)
if not rows:
    raise SystemExit("No metrics.json found under " + a.results)
raw = pd.DataFrame(rows)
raw.to_csv(os.path.join(a.out, "per_seed_metrics_both_engines.csv"), index=False)

# ---- mean +- SD table ----
recs = []
for (method, engine, model), g in raw.groupby(["method", "engine", "model"]):
    rec = {"Method": method, "Engine": engine, "Model": MLAB[model], "n_seeds": len(g)}
    for c in MEAN_COLS:
        rec[c] = f"{g[c].mean():.4f} ± {g[c].std(ddof=1) if len(g) > 1 else 0:.4f}"
    for c in ("TP", "TN", "FP", "FN"):
        rec[c + "_sum"] = int(g[c].sum())
    recs.append(rec)
tab = pd.DataFrame(recs)
tab["_o"] = tab.Method.map({m: i for i, m in enumerate(METHODS)})
tab["_m"] = tab.Model.map({MLAB[m]: i for i, m in enumerate(MODELS)})
tab = tab.sort_values(["_o", "Engine", "_m"]).drop(columns=["_o", "_m"])
tab.to_csv(os.path.join(a.out, "table_mean_sd_both_engines.csv"), index=False)
with open(os.path.join(a.out, "table_mean_sd_both_engines.md"), "w") as f:
    f.write(tab.to_markdown(index=False))

# ---- majority-class baseline from the test counts ----
b = raw[(raw.model == "stacking_ensemble")].groupby(["method", "engine", "seed"]).first()
P = (b.TP + b.FN).sum(); N = (b.TN + b.FP).sum()
acc = P / (P + N); f1 = 2 * P / (2 * P + N)
with open(os.path.join(a.out, "majority_baseline.txt"), "w") as f:
    f.write(f"All-NSCLC baseline on pooled test samples: accuracy {acc:.3f}, F1 {f1:.3f}, "
            f"balanced accuracy 0.500, sensitivity 1.000, specificity 0.000\n")

# ---- confusion matrices (summed over seeds, validation-chosen threshold) ----
for engine in ("spark", "sklearn"):
    for method in METHODS:
        g = raw[(raw.engine == engine) & (raw.method == method)]
        if g.empty:
            continue
        fig, axs = plt.subplots(1, 4, figsize=(13, 3.4))
        for ax, model in zip(axs, MODELS):
            h = g[g.model == model]
            cm = np.array([[h.TN.sum(), h.FP.sum()], [h.FN.sum(), h.TP.sum()]])
            ax.imshow(cm, cmap="Blues")
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, int(cm[i, j]), ha="center", va="center",
                            color="white" if cm[i, j] > cm.max() / 2 else "black")
            ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
            ax.set_xticklabels(["Normal", "NSCLC"]); ax.set_yticklabels(["Normal", "NSCLC"])
            ax.set_xlabel("Predicted"); ax.set_ylabel("True")
            ax.set_title(f"{MLAB[model]} ({h.seed.nunique()} seeds)")
        fig.suptitle(f"{method} - {engine} - counts summed over seeds, validation-chosen threshold")
        fig.tight_layout()
        fig.savefig(os.path.join(a.out, f"confusion_{method}_{engine}.png"), dpi=200)
        plt.close(fig)

# ---- ROC / PR curves from saved test probabilities (mean over seeds, +-SD band) ----
grid = np.linspace(0, 1, 201)
for engine in ("spark", "sklearn"):
    for kind in ("roc", "pr"):
        fig, axs = plt.subplots(1, len(METHODS), figsize=(4.2 * len(METHODS), 4), sharey=True)
        any_plot = False
        for ax, method in zip(np.atleast_1d(axs), METHODS):
            for model in MODELS:
                ys = []
                for seed, sd in seed_dirs(os.path.join(a.results, method)).items():
                    p = os.path.join(engine_dir(sd, engine), "predictions_test.parquet")
                    if not os.path.exists(p):
                        continue
                    df = pd.read_parquet(p)
                    col = f"{model}_prob"
                    if col not in df.columns:
                        continue
                    y, s = df["label"].to_numpy(), df[col].to_numpy()
                    if kind == "roc":
                        fpr, tpr, _ = roc_curve(y, s)
                        ys.append(np.interp(grid, fpr, tpr))
                    else:
                        pr, rc, _ = precision_recall_curve(y, s)
                        o = np.argsort(rc)
                        ys.append(np.interp(grid, rc[o], pr[o]))
                if ys:
                    any_plot = True
                    Y = np.array(ys); mu = Y.mean(0); sdv = Y.std(0)
                    ax.plot(grid, mu, label=MLAB[model])
                    ax.fill_between(grid, mu - sdv, np.minimum(mu + sdv, 1), alpha=0.2)
            if kind == "roc":
                ax.set_xlabel("False positive rate")
                ax.set_xlim(0, 0.3); ax.set_ylim(0.8, 1.01)
            else:
                ax.axhline(acc, color="k", ls="--", lw=0.8)
                ax.set_xlabel("Recall")
                ax.set_xlim(0.7, 1.0); ax.set_ylim(0.8, 1.005)
            ax.set_title(method)
        np.atleast_1d(axs)[0].set_ylabel("True positive rate" if kind == "roc" else "Precision")
        np.atleast_1d(axs)[0].legend(loc="lower right" if kind == "roc" else "lower left")
        fig.suptitle(f"{kind.upper()} - {engine} - mean over seeds, band = ±1 SD "
                     + ("(axes zoomed: FPR 0-0.3, TPR 0.8-1)" if kind == "roc" else "(dashed = NSCLC prevalence; recall axis zoomed to 0.7-1)"))
        fig.tight_layout()
        if any_plot:
            fig.savefig(os.path.join(a.out, f"{kind}_curves_{engine}.png"), dpi=200)
        plt.close(fig)

# ---- cross-selector figure: stacking ensemble, all four selectors on one axis, per engine ----
def _curve(seed_map, engine, col, kind):
    ys = []
    for seed, sd in seed_map.items():
        p = os.path.join(engine_dir(sd, engine), "predictions_test.parquet")
        if not os.path.exists(p):
            continue
        df = pd.read_parquet(p)
        if col not in df.columns:
            continue
        y, sc = df["label"].to_numpy(), df[col].to_numpy()
        if kind == "roc":
            fpr, tpr, _ = roc_curve(y, sc); ys.append(np.interp(grid, fpr, tpr))
        else:
            pr, rc, _ = precision_recall_curve(y, sc); o = np.argsort(rc)
            ys.append(np.interp(grid, rc[o], pr[o]))
    return np.array(ys)

for engine in ("spark", "sklearn"):
    for kind in ("roc", "pr"):
        fig, ax = plt.subplots(figsize=(7, 6)); drawn = False
        for method in METHODS:
            Y = _curve(seed_dirs(os.path.join(a.results, method)), engine, "stacking_ensemble_prob", kind)
            if Y.size:
                drawn = True
                _i = METHODS.index(method)
                ax.plot(grid, Y.mean(0), label=f"{method} ({len(Y)} seeds)", ls=["-", "--", "-.", ":"][_i % 4], lw=2.2 - 0.3 * _i)
                ax.fill_between(grid, Y.mean(0) - Y.std(0), np.minimum(Y.mean(0) + Y.std(0), 1), alpha=0.08)
        if kind == "roc":
            ax.plot([0, 1], [0, 1], "k--", lw=0.8); ax.set_xlabel("False positive rate"); ax.set_ylabel("True positive rate")
            ax.set_xlim(0, 0.3); ax.set_ylim(0.8, 1.01)
        else:
            ax.axhline(acc, color="k", ls="--", lw=0.8); ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
            ax.set_xlim(0.7, 1.0); ax.set_ylim(0.85, 1.01)
        ax.set_title(f"Stacking ensemble, all selectors - {engine} (zoomed; mean ± 1 SD)")
        ax.legend(loc="lower right" if kind == "roc" else "lower left")
        fig.tight_layout()
        if drawn:
            fig.savefig(os.path.join(a.out, f"cross_selector_{kind}_{engine}.png"), dpi=200)
        plt.close(fig)

print("Wrote:", sorted(os.listdir(a.out)))
print(open(os.path.join(a.out, "majority_baseline.txt")).read())
