# Feature selection and stacked ensembles for NSCLC gene-expression classification (Spark MLlib vs scikit-learn)

Code for the paper *"A Reproducible Comparison of Feature Selection Methods and Stacked Ensembles for NSCLC Gene-Expression Classification"*.

The pipeline compares four feature-selection / dimensionality-reduction methods (RF importance, ANOVA F-test, PCA, hybrid ANOVA→RF) inside a stacked ensemble (LR + RF + GBT base learners, logistic-regression meta-learner), implemented twice: **Apache Spark MLlib** (standalone mode on **one machine**, not a multi-node cluster) and **scikit-learn**. Five seeds (42, 123, 456, 789, 999), hash-based stratified 80/10/10 split.

## Data

Public NSCLC meta-dataset (Lim et al., *Sci. Data* 2018), Figshare: https://doi.org/10.6084/m9.figshare.5350321 (1,118 samples, 925 NSCLC / 193 normal, 10,077 genes). 

Convert it to a Parquet file with samples in rows, gene columns, and a binary `label` column (1 = NSCLC, 0 = normal). The data are **not** included in this repository.

Start a local standalone Spark master and workers (the paper used 4 workers x 8 cores x 20 GiB on one computer):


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

## 3. Leave-one-study-out validation (ANOVA K=300, LR and RF)

Run once with no column arguments to print the column names, then rerun with them:

```bash
python scripts/loso.py --data nocombat_raw.parquet --status Patient_Status_Study.csv
python scripts/loso.py --data nocombat_raw.parquet --status Patient_Status_Study.csv \
    --id-col SampleID --label-col label --study-col study
```
## 4. Data integrity check

```bash
python scripts/verify_data.py --data-path nocombat_raw.parquet --out data_check
```
OS: UBUNTU 24.04.1 LTS

conda create --name myenv python=3.10
conda activate spark
pip install -r requirements.txt

# Contact

Dr Mohsin Sattar, mohsin08@gmail.com

