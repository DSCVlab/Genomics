# Feature selection and stacked ensembles for NSCLC gene-expression classification (Spark MLlib vs scikit-learn)

Code for the paper *"A Reproducible Comparison of Feature Selection Methods and Stacked Ensembles for NSCLC Gene-Expression Classification"*.

The pipeline compares four feature-selection / dimensionality-reduction methods (RF importance, ANOVA F-test, PCA, hybrid ANOVA→RF) inside a stacked ensemble (LR + RF + GBT base learners, logistic-regression meta-learner), implemented twice: **Apache Spark MLlib** (standalone mode on **one machine**, not a multi-node cluster) and **scikit-learn**. Five seeds (42, 123, 456, 789, 999), hash-based stratified 80/10/10 split.

## Data

Public NSCLC meta-dataset (Lim et al., *Sci. Data* 2018), Figshare: https://doi.org/10.6084/m9.figshare.5350321 (1,118 samples, 925 NSCLC / 193 normal, 10,077 genes). The paper uses the version **without ComBat** correction.

Convert it to a Parquet file with samples in rows, gene columns, and a binary `label` column (1 = NSCLC, 0 = normal), saved as `nocombat_raw.parquet`. The data are **not** included in this repository.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
java -version            # Java 17 needed by PySpark
```

Start a local standalone Spark master and workers (the paper used 4 workers x 8 cores x 20 GiB on one computer):

```bash
export SPARK_HOME=/path/to/spark-4.0.1-bin-hadoop3
$SPARK_HOME/sbin/start-master.sh
for i in 1 2 3 4; do
  SPARK_WORKER_CORES=8 SPARK_WORKER_MEMORY=20g $SPARK_HOME/sbin/start-worker.sh spark://127.0.0.1:7077
done
```

(The default master is `spark://127.0.0.1:7077`; change it with `SPARK_MASTER`. `SPARK_MASTER=local[*]` also works for a quick test.)

## 1. Main experiment (4 methods x 5 seeds x 2 engines)

```bash
export DATA_PATH=$PWD/nocombat_raw.parquet
export RESULTS_DIR=results

for m in rf anova pca hybrid; do
  python pipeline.py --feature-method $m --with-sklearn-baseline \
      --data-path $DATA_PATH --output-dir $RESULTS_DIR
done

python pipeline.py --aggregate --output-dir $RESULTS_DIR --data-path $DATA_PATH
```

Options: `--engine spark|sklearn` (one engine only), `--seed N` with `--feature-method M` (single run), `--with-sklearn-baseline` (run scikit-learn on the same splits as well).
Useful environment variables: `K` (selected genes, default 300), `PCA_K` (default 50), `SKIP_LEARNING_CURVES=1`, `SPARK_EXECUTOR_MEMORY`, `SPARK_DRIVER_MEMORY`, `SPARK_SHUFFLE_PARTITIONS`, `CHECKPOINT_DIR`.

Outputs per method/seed: `metrics.json`, `predictions_test.parquet` (Spark in `seed_<S>/`, scikit-learn in `seed_<S>/engine_sklearn/`). The aggregate step writes tables, stability and timing summaries under `$RESULTS_DIR/aggregated/`.

## 2. Report figures and tables (both engines)

```bash
python scripts/make_report.py --results $RESULTS_DIR --out report
```

Produces the mean ± SD tables, per-seed metrics, ROC/PR curves and confusion matrices used in the paper.

## 3. Statistical tests (Nadeau-Bengio corrected paired t-test, Holm correction)

```bash
python scripts/posthoc_stats.py analyze --results $RESULTS_DIR --engine spark   --out posthoc_spark
python scripts/posthoc_stats.py analyze --results $RESULTS_DIR --engine sklearn --out posthoc_sklearn
```

## 4. Gene-count sensitivity sweep (scikit-learn)

```bash
KS="5 10 20 50 100 300 500 1000" PCS="5 10 20 50 100 200" \
DATA_PATH=$DATA_PATH bash scripts/run_sweep.sh sweep
```

## 5. Leave-one-study-out validation (ANOVA K=300, LR and RF)

Run once with no column arguments to print the column names, then rerun with them:

```bash
python scripts/loso.py --data nocombat_raw.parquet --status Patient_Status_Study.csv
python scripts/loso.py --data nocombat_raw.parquet --status Patient_Status_Study.csv \
    --id-col SampleID --label-col label --study-col study
```

## 6. Data integrity check

```bash
python scripts/verify_data.py --data-path nocombat_raw.parquet --out data_check
```

## Repository layout

| Path | Purpose |
|---|---|
| `pipeline.py` | Spark MLlib and scikit-learn pipelines, aggregation |
| `scripts/make_report.py` | both-engine tables and figures |
| `scripts/posthoc_stats.py` | paired tests with Holm correction |
| `scripts/run_sweep.sh` | gene-count sensitivity sweep |
| `scripts/loso.py` | leave-one-study-out validation |
| `scripts/verify_data.py` | data integrity check |
| `requirements.txt`, `LICENSE`, `.gitignore` | environment, MIT license, ignored outputs |

## Notes

- Spark was run in standalone mode on one computer, so timing comparisons reflect framework overhead, not multi-node scaling.
- Results can differ slightly between runs of tree-based models on Spark; seeds fix the data splits.

## License and citation

MIT License (see `LICENSE`). If you use this code, please cite the paper (citation to be added after publication).
