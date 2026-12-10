#!/usr/bin/env python3
"""
pipeline.py - stacked-ensemble NSCLC gene-expression classification, Spark MLlib vs scikit-learn.

Feature selection methods : rf (RF importance), anova (ANOVA F-test), pca, hybrid (ANOVA -> RF)
Base learners / meta      : LR, RF, GBT / logistic-regression meta-learner (5-fold out-of-fold stacking)
Seeds                     : 42, 123, 456, 789, 999 (hash-based stratified 80/10/10 split)
Spark runs in standalone mode on ONE machine (see README); it is not a multi-node cluster.

Usage (see README.md for the full workflow):
    python pipeline.py --feature-method anova --with-sklearn-baseline         --data-path nocombat_raw.parquet --output-dir results
    python pipeline.py --aggregate --output-dir results --data-path nocombat_raw.parquet

Environment variables: DATA_PATH, RESULTS_DIR, SPARK_MASTER, SPARK_EXECUTOR_MEMORY,
SPARK_DRIVER_MEMORY, SPARK_SHUFFLE_PARTITIONS, CHECKPOINT_DIR, K (default 300),
PCA_K (default 50), SKIP_LEARNING_CURVES (1 = skip the learning-curve diagnostics).
"""
import time
import os
import sys
import json
import logging
import gc
import resource
import platform
import argparse
import subprocess
import hashlib
import warnings
from datetime import datetime
from typing import Dict, List, Optional, Any
from collections import defaultdict

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from scipy import stats as scipy_stats

from sklearn.metrics import (
    confusion_matrix, roc_curve, auc, precision_recall_curve,
    roc_auc_score, average_precision_score
)
from sklearn.linear_model import LogisticRegression as SkLogisticRegression
from sklearn.ensemble import RandomForestClassifier as SkRandomForestClassifier
from sklearn.ensemble import GradientBoostingClassifier as SkGradientBoostingClassifier
from sklearn.feature_selection import f_classif
from sklearn.decomposition import PCA as SkPCA
from sklearn.preprocessing import StandardScaler as SkStandardScaler

from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType, StringType, FloatType, IntegerType
from pyspark.storagelevel import StorageLevel

from pyspark.ml import Pipeline
from pyspark.ml.feature import (
    VectorAssembler, StandardScaler, PCA, PCAModel, UnivariateFeatureSelector
)
from pyspark.ml.classification import (
    LogisticRegression, RandomForestClassifier, GBTClassifier
)
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.tuning import TrainValidationSplit, ParamGridBuilder
from pyspark.ml.linalg import DenseVector, SparseVector

try:
    from py4j.protocol import Py4JJavaError, Py4JError
except ImportError:
    Py4JJavaError = Exception
    Py4JError = Exception

# =============================================================================
# LOGGING
# =============================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger(__name__)

# =============================================================================
# CONFIGURATION
# =============================================================================

SPARK_MASTER = os.environ.get("SPARK_MASTER", "spark://127.0.0.1:7077")
SPARK_APP_NAME = "GenomicStacking"
SPARK_EXECUTOR_MEMORY = os.environ.get("SPARK_EXECUTOR_MEMORY", "20g")
SPARK_DRIVER_MEMORY = os.environ.get("SPARK_DRIVER_MEMORY", "32g")
SPARK_DRIVER_OVERHEAD = os.environ.get("SPARK_DRIVER_OVERHEAD", "10g")
SPARK_EXECUTOR_OVERHEAD = os.environ.get("SPARK_EXECUTOR_OVERHEAD", "8g")
SPARK_SHUFFLE_PARTITIONS = int(os.environ.get("SPARK_SHUFFLE_PARTITIONS", 8))
SPARK_MEMORY_FRACTION = 0.4
SPARK_MEMORY_STORAGE_FRACTION = 0.2

DATA_PATH = os.environ.get(
    "DATA_PATH",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "processed_data.parquet"),
)
RESULTS_DIR = os.environ.get("RESULTS_DIR", ".spark_results")
CHECKPOINT_DIR = os.environ.get("CHECKPOINT_DIR", "/tmp/spark_checkpoints")

SPLIT_CACHE_DIR = os.path.join(RESULTS_DIR, "_shared_split_cache")

TRAIN_RATIO = 0.80
VAL_RATIO = 0.10

NUM_SELECTED_GENES = int(os.environ.get("K", 300))
PCA_COMPONENTS = int(os.environ.get("PCA_K", 50))
if NUM_SELECTED_GENES < 1:
    raise ValueError("K must be >= 1")
if not 1 <= PCA_COMPONENTS <= 500:
    raise ValueError("PCA_K must be in [1, 500]")

SKIP_LEARNING_CURVES = os.environ.get("SKIP_LEARNING_CURVES", "0") == "1"

N_FOLDS = 5
RANDOM_SEEDS = [42, 123, 456, 789, 999]
DEFAULT_THRESHOLD = 0.3
FOLD_PARTITIONS = 8

TUNING_TRAIN_RATIO = 0.8
ANOVA_FILTER_FACTOR = 2

RF_SELECTOR_NUM_TREES = 50
RF_SELECTOR_MAX_DEPTH = 5
RF_SELECTOR_MIN_SAMPLES_LEAF = 5

CONFIG_TAG = (f"k{NUM_SELECTED_GENES}_pca{PCA_COMPONENTS}_af{ANOVA_FILTER_FACTOR}"
              f"_rf{RF_SELECTOR_NUM_TREES}x{RF_SELECTOR_MAX_DEPTH}x{RF_SELECTOR_MIN_SAMPLES_LEAF}")
FEATURE_CACHE_DIR = os.path.join(RESULTS_DIR, "_feature_cache", CONFIG_TAG)

LEARNING_CURVE_TRAIN_SIZES = np.linspace(0.1, 1.0, 10)

FEATURE_METHODS = ["rf", "anova", "pca", "hybrid"]
FEATURE_METHOD_LABELS = {
    "rf": "Random Forest Importance",
    "anova": "ANOVA F-test",
    "pca": "PCA",
    "hybrid": "ANOVA + RF Hybrid",
}

BASE_MODELS = ["logistic_regression", "random_forest", "gradient_boosting"]

MODEL_LABELS = {
    'logistic_regression': 'Logistic Regression',
    'random_forest': 'Random Forest',
    'gradient_boosting': 'Gradient Boosting Trees',
    'stacking_ensemble': 'Stacking Ensemble',
}

COLORS = {
    'logistic_regression': '#2E86AB',
    'random_forest': '#A23B72',
    'gradient_boosting': '#F18F01',
    'stacking_ensemble': '#C73E1D',
}

DIAGNOSTIC_STEPS = {"learning_curves"}

# Silence sklearn's ConvergenceWarning noise *after* fixing the max_iter
# issue — this is now just to keep the log clean.
try:
    from sklearn.exceptions import ConvergenceWarning
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
except Exception:
    pass


def run_config_snapshot() -> Dict[str, Any]:
    import sklearn
    import pyspark
    return {
        "num_selected_genes_K": NUM_SELECTED_GENES,
        "pca_components": PCA_COMPONENTS,
        "hybrid_anova_filter_factor": ANOVA_FILTER_FACTOR,
        "rf_selector": {"num_trees": RF_SELECTOR_NUM_TREES, "max_depth": RF_SELECTOR_MAX_DEPTH,
                        "min_samples_leaf": RF_SELECTOR_MIN_SAMPLES_LEAF},
        "n_threshold_candidates": 21,
        "train_ratio": TRAIN_RATIO, "val_ratio": VAL_RATIO, "n_folds": N_FOLDS,
        "tuning_train_ratio": TUNING_TRAIN_RATIO,
        "seeds": RANDOM_SEEDS,
        "config_tag": CONFIG_TAG,
        "spark_master": SPARK_MASTER,
        "spark_deployment": ("single-node standalone Spark" if "127.0.0.1" in SPARK_MASTER
                             or SPARK_MASTER.startswith("local") else "multi-node Spark"),
        "versions": {"python": platform.python_version(), "pyspark": pyspark.__version__,
                     "scikit-learn": sklearn.__version__, "numpy": np.__version__,
                     "pandas": pd.__version__},
        "generated_at": datetime.now().isoformat(),
    }


def split_cache_dir_for_seed(seed: int) -> str:
    return os.path.join(SPLIT_CACHE_DIR, f"seed_{seed}")


def feature_cache_dir_for(method: str, seed: int) -> str:
    return os.path.join(FEATURE_CACHE_DIR, method, f"seed_{seed}")


# =============================================================================
# SPARK SESSION
# =============================================================================

def create_spark_session(label) -> SparkSession:
    spark = (SparkSession.builder
             .master(SPARK_MASTER)
             .appName(f"{SPARK_APP_NAME}_{label}")
             .config("spark.executor.memory", SPARK_EXECUTOR_MEMORY)
             .config("spark.driver.memory", SPARK_DRIVER_MEMORY)
             .config("spark.driver.memoryOverhead", SPARK_DRIVER_OVERHEAD)
             .config("spark.executor.memoryOverhead", SPARK_EXECUTOR_OVERHEAD)
             .config("spark.driver.maxResultSize", "8g")
             .config("spark.sql.adaptive.enabled", "true")
             .config("spark.sql.shuffle.partitions", str(SPARK_SHUFFLE_PARTITIONS))
             .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
             .config("spark.memory.fraction", str(SPARK_MEMORY_FRACTION))
             .config("spark.memory.storageFraction", str(SPARK_MEMORY_STORAGE_FRACTION))
             .config("spark.rdd.compress", "true")
             .config("spark.sql.autoBroadcastJoinThreshold", "10m")
             .config("spark.sql.broadcastTimeout", "300")
             .config("spark.cleaner.referenceTracking", "true")
             .config("spark.cleaner.referenceTracking.blocking", "false")
             .config("spark.cleaner.referenceTracking.cleanCheckpoints", "true")
             .config("spark.cleaner.periodicGC.interval", "1min")
             .config("spark.driver.extraJavaOptions",
                     "-XX:+UseG1GC -XX:InitiatingHeapOccupancyPercent=35")
             .config("spark.executor.extraJavaOptions",
                     "-XX:+UseG1GC -XX:InitiatingHeapOccupancyPercent=35")
             .getOrCreate())
    spark.sparkContext.setLogLevel("WARN")
    return spark


def force_jvm_gc(spark: SparkSession):
    try:
        spark.sparkContext._jvm.System.gc()
    except Exception:
        pass
    gc.collect()


def is_spark_alive(spark: Optional[SparkSession]) -> bool:
    if spark is None:
        return False
    try:
        return not spark.sparkContext._jsc.sc().isStopped()
    except Exception:
        return False


def safe_stop_spark(spark: Optional[SparkSession]):
    if spark is None:
        return
    try:
        if is_spark_alive(spark):
            spark.catalog.clearCache()
    except Exception:
        pass
    try:
        spark.stop()
    except Exception:
        pass


# =============================================================================
# RESOURCE TRACKING
# =============================================================================

def get_dir_size_bytes(path: str) -> int:
    if not os.path.exists(path):
        return 0
    if os.path.isfile(path):
        return os.path.getsize(path)
    total = 0
    for dirpath, _, filenames in os.walk(path):
        for fn in filenames:
            try:
                total += os.path.getsize(os.path.join(dirpath, fn))
            except OSError:
                pass
    return total


def get_peak_memory_mb() -> float:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    if platform.system() == "Darwin":
        return usage.ru_maxrss / (1024 * 1024)
    return usage.ru_maxrss / 1024


def parse_mem_gb(s) -> float:
    if isinstance(s, (int, float)):
        return float(s)
    s = str(s).strip().lower()
    if s.endswith("g"):
        return float(s[:-1])
    if s.endswith("m"):
        return float(s[:-1]) / 1024.0
    if s.endswith("t"):
        return float(s[:-1]) * 1024.0
    return float(s) / (1024 ** 3)


# =============================================================================
# UTILITIES
# =============================================================================

def get_gene_columns(df) -> List[str]:
    exclude_cols = {
        'SampleID', 'label', 'class_weight', 'fold', 'split',
        'pca_features', 'pca_raw_features',
        'anova_raw_features', 'anova_selected_features',
    }
    return [c for c in df.columns if c not in exclude_cols]


def probability_udf():
    def _get_probability(vector):
        if isinstance(vector, (DenseVector, SparseVector)):
            return float(vector[1]) if len(vector) > 1 else 0.0
        return 0.0
    return F.udf(_get_probability, DoubleType())


def checkpoint_df(spark, df, label: str, partitions: int = FOLD_PARTITIONS):
    df = df.repartition(partitions)
    df = df.persist(StorageLevel.MEMORY_AND_DISK)
    df = df.checkpoint()
    count = df.count()
    logger.info(f"Checkpointed [{label}] - rows: {count:,}, partitions: {partitions}")
    return df


def cleanup_cache(spark):
    if not is_spark_alive(spark):
        return
    try:
        spark.catalog.clearCache()
    except Exception:
        pass
    force_jvm_gc(spark)


def safe_get_param(obj, param_name):
    try:
        attr = getattr(obj, param_name)
        return attr() if callable(attr) else attr
    except Exception:
        return None


def hash_fraction(sample_id: str, salt: str = "") -> float:
    h = hashlib.md5(f"{sample_id}{salt}".encode("utf-8")).hexdigest()
    return (int(h[:8], 16) % 100) / 100.0


# =============================================================================
# DATA LOADING
# =============================================================================

def load_data(spark, path: str):
    logger.info(f"Loading data from {path}")
    df = spark.read.parquet(path)
    if "SampleID" not in df.columns:
        df = df.withColumn("SampleID", F.monotonically_increasing_id().cast(StringType()))
    total_samples = df.count()
    total_genes = len(get_gene_columns(df))
    logger.info(f"Loaded {total_samples:,} samples with {total_genes:,} genes")
    return df, total_genes


# =============================================================================
# DATA SPLITTING
# =============================================================================

def deterministic_stratified_split(df, train_ratio: float = 0.80, val_ratio: float = 0.10,
                                    seed: Optional[int] = None):
    salt = "" if seed is None else f"::seed{seed}"
    logger.info(f"Performing split (train={train_ratio:.0%}, val={val_ratio:.0%}, seed={seed})")

    df = (df
          .withColumn("sample_hash", F.md5(F.concat(F.col("SampleID").cast(StringType()), F.lit(salt))))
          .withColumn("hash_value",
                     (F.conv(F.substring(F.col("sample_hash"), 1, 8), 16, 10) % 100)
                     .cast(FloatType()) / 100))

    window = Window.partitionBy("label").orderBy(F.col("hash_value").asc(), F.col("SampleID").asc())
    df = (df
          .withColumn("rank", F.row_number().over(window))
          .withColumn("total", F.count("*").over(Window.partitionBy("label")))
          .withColumn("split",
                     F.when(F.col("rank") / F.col("total") <= train_ratio, "train")
                      .when(F.col("rank") / F.col("total") <= train_ratio + val_ratio, "val")
                      .otherwise("test"))
          .drop("rank", "total", "sample_hash", "hash_value"))

    spark = df.sparkSession
    train_df = checkpoint_df(spark, df.filter(F.col("split") == "train").drop("split"), "train")
    val_df = checkpoint_df(spark, df.filter(F.col("split") == "val").drop("split"), "val")
    test_df = checkpoint_df(spark, df.filter(F.col("split") == "test").drop("split"), "test")

    logger.info(f"Split sizes - train: {train_df.count():,}, val: {val_df.count():,}, test: {test_df.count():,}")
    return train_df, val_df, test_df


def compute_class_weights(df):
    logger.info("Computing class weights...")
    class_stats = df.groupBy("label").count().collect()
    total_samples = sum(row["count"] for row in class_stats)
    weights = {}
    for row in class_stats:
        label = float(row["label"])
        count = row["count"]
        weights[label] = total_samples / (2.0 * count)
        logger.info(f"  Class {int(label)}: count={count:,}, weight={weights[label]:.4f}")
    return weights


def add_weight_column(df, weights: Dict):
    @F.udf(FloatType())
    def weight_udf(label):
        return weights.get(float(label), 1.0)
    return df.withColumn("class_weight", weight_udf(F.col("label")))


def precompute_split_for_seed(data_path: str, seed: int) -> Dict[str, Any]:
    cache_dir = split_cache_dir_for_seed(seed)
    meta_path = os.path.join(cache_dir, "metadata.json")
    train_path = os.path.join(cache_dir, "train.parquet")
    val_path = os.path.join(cache_dir, "val.parquet")
    test_path = os.path.join(cache_dir, "test.parquet")

    if all(os.path.exists(p) for p in [meta_path, train_path, val_path, test_path]):
        with open(meta_path) as f:
            meta = json.load(f)
        if (meta.get("source_data_path") == data_path
                and meta.get("train_ratio") == TRAIN_RATIO
                and meta.get("val_ratio") == VAL_RATIO):
            logger.info(f"✓ Reusing cached split for seed={seed}")
            return meta
        logger.warning(f"Cached split for seed={seed} was built from a different data path "
                       f"or ratios — recomputing.")

    logger.info(f"No cached split found for seed={seed} - computing...")
    os.makedirs(cache_dir, exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    spark = create_spark_session(f"prep_split_seed{seed}")
    try:
        spark.sparkContext.setCheckpointDir(os.path.join(CHECKPOINT_DIR, f"prep_split_seed{seed}"))
        df, total_genes = load_data(spark, data_path)
        train_df, val_df, test_df = deterministic_stratified_split(df, TRAIN_RATIO, VAL_RATIO, seed=seed)

        weights = compute_class_weights(train_df)
        train_df = add_weight_column(train_df, weights)

        train_df.write.mode("overwrite").parquet(train_path)
        val_df.write.mode("overwrite").parquet(val_path)
        test_df.write.mode("overwrite").parquet(test_path)

        meta = {
            "seed": seed,
            "total_genes": total_genes,
            "train_rows": train_df.count(),
            "val_rows": val_df.count(),
            "test_rows": test_df.count(),
            "class_weights": weights,
            "source_data_path": data_path,
            "train_ratio": TRAIN_RATIO,
            "val_ratio": VAL_RATIO,
            "source_dataset_size_bytes": get_dir_size_bytes(data_path),
            "computed_at": datetime.now().isoformat(),
        }
        with open(meta_path, "w") as f:
            json.dump(meta, f, indent=2, default=str)
        logger.info(f"✓ Cached split for seed={seed}")
        return meta
    finally:
        safe_stop_spark(spark)
        gc.collect()
        time.sleep(2)


# =============================================================================
# FEATURE SELECTION (Spark)
# =============================================================================

def select_top_features_rf(df, gene_cols: List[str], num_select: int, seed: int):
    logger.info(f"[rf] Selecting top {num_select} features...")
    assembler = VectorAssembler(inputCols=gene_cols, outputCol="features", handleInvalid="error")
    rf = RandomForestClassifier(
        featuresCol="features", labelCol="label", weightCol="class_weight",
        numTrees=RF_SELECTOR_NUM_TREES, maxDepth=RF_SELECTOR_MAX_DEPTH,
        minInstancesPerNode=RF_SELECTOR_MIN_SAMPLES_LEAF, seed=seed,
    )
    model = Pipeline(stages=[assembler, rf]).fit(df)
    importance = model.stages[-1].featureImportances.toArray()
    sorted_indices = np.argsort(importance)[::-1]
    selected_genes = [gene_cols[i] for i in sorted_indices[:num_select]]
    logger.info(f"[rf] Selected {len(selected_genes)} genes")
    return selected_genes


def _anova_top_genes_spark(df, gene_cols: List[str], num_select: int, tag: str) -> List[str]:
    """Top-k genes by one-way ANOVA F statistic, computed from per-class means/variances in Spark.
    Spark's UnivariateFeatureSelector ranks by p-value; with many genes at p < ~1e-16 the p-values tie and the
    'top k' is arbitrary (Jaccard vs the true top-k by F was ~0.03 in a test). F ranking matches
    sklearn.feature_selection.f_classif (max rel. diff ~1e-12)."""
    from pyspark.ml.stat import Summarizer
    assembled = VectorAssembler(inputCols=gene_cols, outputCol="anova_raw_features",
                                handleInvalid="error").transform(df)
    summ = Summarizer.metrics("mean", "variance", "count")
    rows = assembled.groupBy("label").agg(summ.summary(F.col("anova_raw_features")).alias("s")).collect()
    n_k = np.array([float(r["s"]["count"]) for r in rows])
    means = np.vstack([np.asarray(r["s"]["mean"].toArray()) for r in rows])
    var_k = np.vstack([np.asarray(r["s"]["variance"].toArray()) for r in rows])
    N, K = n_k.sum(), len(rows)
    grand = (n_k[:, None] * means).sum(0) / N
    ssb = (n_k[:, None] * (means - grand) ** 2).sum(0)
    ssw = ((n_k[:, None] - 1.0) * var_k).sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        f_vals = (ssb / (K - 1)) / (ssw / (N - K))
    f_vals = np.nan_to_num(f_vals, nan=-np.inf, posinf=np.finfo(float).max)
    order = np.argsort(f_vals)[::-1][:num_select]
    logger.info(f"[{tag}] ANOVA F ranking (Spark aggregates): kept {len(order)} genes")
    return [gene_cols[i] for i in order]


def select_top_features_anova(df, gene_cols: List[str], num_select: int):
    logger.info(f"[anova] Selecting top {num_select} features...")
    selected_genes = _anova_top_genes_spark(df, gene_cols, num_select, "anova")
    logger.info(f"[anova] Selected {len(selected_genes)} genes")
    return selected_genes


def select_top_features_hybrid(df, gene_cols: List[str], num_select: int, seed: int):
    logger.info("[hybrid] Starting hybrid feature selection...")
    logger.info(f"[hybrid] Total genes: {len(gene_cols):,}")

    anova_keep_count = int(num_select * ANOVA_FILTER_FACTOR)
    logger.info(f"[hybrid] Step 1: ANOVA filtering to top {anova_keep_count} genes...")

    anova_selected_genes = _anova_top_genes_spark(df, gene_cols, anova_keep_count, "hybrid")

    logger.info(f"[hybrid] ANOVA filtered to {len(anova_selected_genes)} genes")
    logger.info("[hybrid] Step 2: RF importance ranking on filtered genes...")

    df_filtered = df.select(*(["SampleID", "label", "class_weight"] + anova_selected_genes))
    assembler_rf = VectorAssembler(inputCols=anova_selected_genes, outputCol="features", handleInvalid="error")
    rf = RandomForestClassifier(
        featuresCol="features", labelCol="label", weightCol="class_weight",
        numTrees=RF_SELECTOR_NUM_TREES, maxDepth=RF_SELECTOR_MAX_DEPTH,
        minInstancesPerNode=RF_SELECTOR_MIN_SAMPLES_LEAF, seed=seed,
    )
    model = Pipeline(stages=[assembler_rf, rf]).fit(df_filtered)
    importance = model.stages[-1].featureImportances.toArray()
    sorted_indices = np.argsort(importance)[::-1]
    selected_genes = [anova_selected_genes[i] for i in sorted_indices[:num_select]]
    logger.info(f"[hybrid] Final selection: {len(selected_genes)} genes")
    return selected_genes


def fit_pca_model(df, gene_cols: List[str], k: int, max_features_for_pca: int = 2000):
    logger.info(f"[pca] Starting with {len(gene_cols):,} genes")
    logger.info(f"[pca] Variance filtering to top {max_features_for_pca} genes...")
    var_exprs = [F.variance(F.col(c)).alias(c) for c in gene_cols]
    var_df = df.select(var_exprs).collect()[0]
    gene_var = {c: var_df[c] for c in gene_cols if var_df[c] is not None}
    sorted_genes = sorted(gene_var.items(), key=lambda x: x[1], reverse=True)
    top_genes = [g for g, _ in sorted_genes[:max_features_for_pca]]

    assembler = VectorAssembler(inputCols=top_genes, outputCol="pca_raw_features", handleInvalid="error")
    assembled = assembler.transform(df)
    pca = PCA(k=k, inputCol="pca_raw_features", outputCol="pca_features")
    pca_model = pca.fit(assembled)
    logger.info(f"[pca] Top 5 explained variance: "
                f"{[round(v, 4) for v in pca_model.explainedVariance.toArray()[:5]]}")
    return pca_model


# =============================================================================
# BASE MODEL BUILDERS
# =============================================================================

def build_model_pipeline(model_type: str, genes: List[str], params: Dict = None,
                          precomputed_col: Optional[str] = None):
    if params is None:
        params = {}

    if precomputed_col is not None:
        if model_type == "logistic_regression":
            scaler = StandardScaler(inputCol=precomputed_col, outputCol="features",
                                    withMean=True, withStd=True)
            classifier = LogisticRegression(
                featuresCol="features", labelCol="label", weightCol="class_weight",
                family="binomial", maxIter=100,
                regParam=float(params.get("regParam", 0.01)),
                elasticNetParam=float(params.get("elasticNetParam", 0.0)),
            )
            return Pipeline(stages=[scaler, classifier]), classifier
        elif model_type == "random_forest":
            classifier = RandomForestClassifier(
                featuresCol=precomputed_col, labelCol="label", weightCol="class_weight",
                numTrees=int(params.get("numTrees", 50)),
                maxDepth=int(params.get("maxDepth", 8)),
                minInstancesPerNode=5,
                seed=params.get("seed", 42),
            )
            return Pipeline(stages=[classifier]), classifier
        elif model_type == "gradient_boosting":
            classifier = GBTClassifier(
                featuresCol=precomputed_col, labelCol="label", weightCol="class_weight",
                maxIter=int(params.get("maxIter", 30)),
                maxDepth=int(params.get("maxDepth", 3)),
                stepSize=float(params.get("stepSize", 0.1)),
                seed=params.get("seed", 42),
            )
            return Pipeline(stages=[classifier]), classifier
        else:
            raise ValueError(f"Unknown model_type: {model_type}")

    assembler = VectorAssembler(
        inputCols=genes,
        outputCol="raw_features" if model_type == "logistic_regression" else "features",
        handleInvalid="error",
    )
    if model_type == "logistic_regression":
        scaler = StandardScaler(inputCol="raw_features", outputCol="features",
                                withMean=True, withStd=True)
        classifier = LogisticRegression(
            featuresCol="features", labelCol="label", weightCol="class_weight",
            family="binomial", maxIter=100,
            regParam=float(params.get("regParam", 0.01)),
            elasticNetParam=float(params.get("elasticNetParam", 0.0)),
        )
        return Pipeline(stages=[assembler, scaler, classifier]), classifier
    elif model_type == "random_forest":
        classifier = RandomForestClassifier(
            featuresCol="features", labelCol="label", weightCol="class_weight",
            numTrees=int(params.get("numTrees", 50)),
            maxDepth=int(params.get("maxDepth", 8)),
            minInstancesPerNode=5,
            seed=params.get("seed", 42),
        )
        return Pipeline(stages=[assembler, classifier]), classifier
    elif model_type == "gradient_boosting":
        scaler = StandardScaler(inputCol="features", outputCol="scaled_features",
                                withMean=True, withStd=True)
        classifier = GBTClassifier(
            featuresCol="scaled_features", labelCol="label", weightCol="class_weight",
            maxIter=int(params.get("maxIter", 30)),
            maxDepth=int(params.get("maxDepth", 3)),
            stepSize=float(params.get("stepSize", 0.1)),
            seed=params.get("seed", 42),
        )
        return Pipeline(stages=[assembler, scaler, classifier]), classifier
    else:
        raise ValueError(f"Unknown model_type: {model_type}")


def get_param_grid(model_type: str, classifier):
    if model_type == "logistic_regression":
        return (ParamGridBuilder()
                .addGrid(classifier.regParam, [0.0001, 0.001, 0.01, 0.1])
                .addGrid(classifier.elasticNetParam, [0.0, 0.5, 1.0])
                .build())
    elif model_type == "random_forest":
        return (ParamGridBuilder()
                .addGrid(classifier.numTrees, [30, 50])
                .addGrid(classifier.maxDepth, [5, 8])
                .build())
    elif model_type == "gradient_boosting":
        return (ParamGridBuilder()
                .addGrid(classifier.maxIter, [20, 30, 40])
                .addGrid(classifier.maxDepth, [3, 5, 7])
                .addGrid(classifier.stepSize, [0.01, 0.1])
                .build())
    return []


def get_meta_param_grid(meta_classifier):
    return (ParamGridBuilder()
            .addGrid(meta_classifier.regParam, [0.001, 0.01, 0.1])
            .addGrid(meta_classifier.elasticNetParam, [0.0, 0.5])
            .build())


# =============================================================================
# SKLEARN PARAM GRIDS
# =============================================================================

def sk_param_grid(model_type: str) -> List[Dict[str, float]]:
    if model_type == "logistic_regression":
        return [{"regParam": rp, "elasticNetParam": en}
                for rp in [0.0001, 0.001, 0.01, 0.1]
                for en in [0.0, 0.5, 1.0]]
    elif model_type == "random_forest":
        return [{"numTrees": nt, "maxDepth": md}
                for nt in [30, 50]
                for md in [5, 8]]
    elif model_type == "gradient_boosting":
        return [{"maxIter": mi, "maxDepth": md, "stepSize": ss}
                for mi in [20, 30, 40]
                for md in [3, 5, 7]
                for ss in [0.01, 0.1]]
    return [{}]


def sk_meta_param_grid() -> List[Dict[str, float]]:
    return [{"regParam": rp, "elasticNetParam": en}
            for rp in [0.001, 0.01, 0.1]
            for en in [0.0, 0.5]]


# =============================================================================
# METRICS
# =============================================================================

def calculate_metrics(y_true, y_prob, y_pred, threshold: float = 0.5) -> Dict:
    tp = sum((yt == 1) and (yp == 1) for yt, yp in zip(y_true, y_pred))
    tn = sum((yt == 0) and (yp == 0) for yt, yp in zip(y_true, y_pred))
    fp = sum((yt == 0) and (yp == 1) for yt, yp in zip(y_true, y_pred))
    fn = sum((yt == 1) and (yp == 0) for yt, yp in zip(y_true, y_pred))

    sensitivity = tp / (tp + fn + 1e-10)
    specificity = tn / (tn + fp + 1e-10)
    precision = tp / (tp + fp + 1e-10)
    f1 = 2 * precision * sensitivity / (precision + sensitivity + 1e-10)
    accuracy = (tp + tn) / (tp + tn + fp + fn + 1e-10)

    return {
        "ROC-AUC": float(roc_auc_score(y_true, y_prob)),
        "PR-AUC": float(average_precision_score(y_true, y_prob)),
        "Sensitivity": float(sensitivity),
        "Specificity": float(specificity),
        "Precision": float(precision),
        "F1-score": float(f1),
        "Accuracy": float(accuracy),
        "Balanced Accuracy": float((sensitivity + specificity) / 2),
        "Threshold": float(threshold),
        "TP": int(tp), "TN": int(tn), "FP": int(fp), "FN": int(fn),
    }


def best_threshold_from_lists(y_true, y_prob, n_thresholds: int = 21):
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    if len(y_prob) == 0:
        return 0.5, -1.0
    lo = max(float(np.min(y_prob)), 0.01)
    hi = min(float(np.max(y_prob)), 0.99)
    if hi <= lo:
        lo, hi = 0.01, 0.99
    best_t, best_bacc = 0.5, -1.0
    for t in np.linspace(lo, hi, n_thresholds):
        pred = (y_prob >= t).astype(int)
        tp = int(np.sum((y_true == 1) & (pred == 1)))
        fn = int(np.sum((y_true == 1) & (pred == 0)))
        tn = int(np.sum((y_true == 0) & (pred == 0)))
        fp = int(np.sum((y_true == 0) & (pred == 1)))
        sens = tp / (tp + fn + 1e-10)
        spec = tn / (tn + fp + 1e-10)
        bacc = (sens + spec) / 2
        if bacc > best_bacc:
            best_bacc, best_t = bacc, float(t)
    return best_t, best_bacc


# =============================================================================
# SPARK PIPELINE
# =============================================================================

class GenomicStackingPipeline:
    def __init__(self, spark, feature_method: str, num_genes: int, seed: int = 42):
        self.spark = spark
        self.feature_method = feature_method
        self.num_genes = num_genes
        self.seed = seed

        self.train_df = None
        self.val_df = None
        self.test_df = None

        self.selected_genes = None
        self.precomputed_col = None
        self.class_weights = None
        self.base_models = {}
        self.best_params = {}
        self.meta_model = None

        self.optimal_thresholds: Dict[str, float] = {}
        self.optimal_threshold = DEFAULT_THRESHOLD

        self.metrics = {}
        self.execution_times = {}
        self.predictions = {}
        self.cached_dfs = []
        self.resource_metrics = {}
        self.learning_curves = {}

        self.seed_checkpoint_dir = os.path.join(CHECKPOINT_DIR, feature_method, f"seed_{seed}")
        logger.info(f"Initialized Spark pipeline (method={feature_method}, seed={seed}, K={num_genes})")

    def _persist_df(self, df, label: str):
        df = checkpoint_df(self.spark, df, label)
        self.cached_dfs.append(df)
        return df

    def _cleanup_cached_dfs(self):
        for df in self.cached_dfs:
            try:
                df.unpersist()
            except Exception:
                pass
        self.cached_dfs = []
        cleanup_cache(self.spark)

    def _ensure_checkpoint_dir(self):
        os.makedirs(self.seed_checkpoint_dir, exist_ok=True)
        self.spark.sparkContext.setCheckpointDir(self.seed_checkpoint_dir)

    def load_cached_split(self, split_meta: Dict):
        start = time.time()
        self._ensure_checkpoint_dir()
        self.total_genes = split_meta["total_genes"]
        self.class_weights = {float(k): v for k, v in split_meta["class_weights"].items()}
        seed_split_dir = split_cache_dir_for_seed(self.seed)

        train_df = self.spark.read.parquet(os.path.join(seed_split_dir, "train.parquet"))
        val_df = self.spark.read.parquet(os.path.join(seed_split_dir, "val.parquet"))
        test_df = self.spark.read.parquet(os.path.join(seed_split_dir, "test.parquet"))

        self.train_df = self._persist_df(train_df, "train_cached")
        self.val_df = self._persist_df(val_df, "val_cached")
        self.test_df = self._persist_df(test_df, "test_cached")
        self.execution_times["load_cached_split"] = time.time() - start
        return self

    def select_features(self, feature_meta: Dict):
        start = time.time()
        method = self.feature_method
        logger.info(f"Running feature selection: method={method}")

        if method == "rf":
            gene_cols = get_gene_columns(self.train_df)
            self.selected_genes = select_top_features_rf(
                self.train_df, gene_cols, self.num_genes, self.seed)
            self.precomputed_col = None
            self._trim_to_selected_genes()
        elif method == "anova":
            self.selected_genes = feature_meta["selected_genes"]
            self.precomputed_col = None
            self._trim_to_selected_genes()
        elif method == "hybrid":
            self.selected_genes = feature_meta["selected_genes"]
            self.precomputed_col = None
            self._trim_to_selected_genes()
        elif method == "pca":
            pca_model = PCAModel.load(feature_meta["pca_model_path"])
            filtered_genes = feature_meta.get("variance_filtered_genes") or feature_meta["gene_order"]
            assembler = VectorAssembler(
                inputCols=filtered_genes, outputCol="pca_raw_features", handleInvalid="error")

            def add_pca(df, has_weight):
                out = pca_model.transform(assembler.transform(df))
                cols = ["SampleID", "label", "pca_features"]
                if has_weight:
                    cols.insert(2, "class_weight")
                return out.select(*cols)

            self.train_df = self._persist_df(add_pca(self.train_df, True), "train_pca")
            self.val_df = self._persist_df(add_pca(self.val_df, False), "val_pca")
            self.test_df = self._persist_df(add_pca(self.test_df, False), "test_pca")
            self.selected_genes = [f"PC{i+1}" for i in range(PCA_COMPONENTS)]
            self.precomputed_col = "pca_features"
        else:
            raise ValueError(f"Unknown feature method: {method}")

        self.execution_times["feature_selection"] = time.time() - start
        return self

    def _trim_to_selected_genes(self):
        train_cols = ["SampleID", "label", "class_weight"] + self.selected_genes
        other_cols = ["SampleID", "label"] + self.selected_genes
        self.train_df = self._persist_df(self.train_df.select(*train_cols), "train_trimmed")
        self.val_df = self._persist_df(self.val_df.select(*other_cols), "val_trimmed")
        self.test_df = self._persist_df(self.test_df.select(*other_cols), "test_trimmed")

    def tune_and_train_base_models(self):
        start = time.time()
        logger.info("=" * 60)
        logger.info("TUNING AND TRAINING BASE MODELS (LR, RF, GBT)")
        logger.info("=" * 60)

        self._ensure_checkpoint_dir()
        evaluator = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderROC")

        for model_type in BASE_MODELS:
            logger.info(f"\n▶ {model_type.upper()}")
            pipeline, classifier = build_model_pipeline(
                model_type, self.selected_genes, {"seed": self.seed},
                precomputed_col=self.precomputed_col,
            )
            tvs = TrainValidationSplit(
                estimator=pipeline, estimatorParamMaps=get_param_grid(model_type, classifier),
                evaluator=evaluator, trainRatio=TUNING_TRAIN_RATIO, seed=self.seed, parallelism=1,
            )
            tvs_model = tvs.fit(self.train_df)
            best_model = tvs_model.bestModel
            best_classifier = best_model.stages[-1]

            if model_type == "logistic_regression":
                self.best_params[model_type] = {
                    "regParam": float(best_classifier.getRegParam()),
                    "elasticNetParam": float(best_classifier.getElasticNetParam()),
                }
            elif model_type == "random_forest":
                nt = safe_get_param(best_classifier, "getNumTrees")
                md = safe_get_param(best_classifier, "getMaxDepth")
                self.best_params[model_type] = {
                    "numTrees": int(nt) if nt is not None else 50,
                    "maxDepth": int(md) if md is not None else 8,
                }
            elif model_type == "gradient_boosting":
                self.best_params[model_type] = {
                    "maxIter": int(best_classifier.getMaxIter()),
                    "maxDepth": int(best_classifier.getMaxDepth()),
                    "stepSize": float(best_classifier.getStepSize()),
                }

            self.base_models[model_type] = best_model
            logger.info(f"  ✓ Best parameters: {self.best_params[model_type]}")

            del tvs_model, tvs, pipeline
            self._cleanup_cached_dfs()
            force_jvm_gc(self.spark)

        self.execution_times["base_models"] = time.time() - start
        logger.info(f"\n✓ Base models done in {self.execution_times['base_models']:.1f}s")
        return self

    def generate_oof_predictions(self, n_folds: int = 5):
        start = time.time()
        logger.info("\n" + "=" * 60)
        logger.info("GENERATING OOF PREDICTIONS")
        logger.info("=" * 60)

        self._ensure_checkpoint_dir()
        self._cleanup_cached_dfs()

        df_with_folds = self._assign_folds(self.train_df, n_folds)
        oof_parts = []
        prob_udf = probability_udf()
        model_alias = {"logistic_regression": "pred_lr", "random_forest": "pred_rf",
                       "gradient_boosting": "pred_gbt"}

        for fold_idx in range(n_folds):
            logger.info(f"\n▶ Fold {fold_idx + 1}/{n_folds}")
            train_fold = self._persist_df(
                df_with_folds.filter(F.col("fold") != fold_idx).drop("fold"),
                f"fold_{fold_idx}_train")
            val_fold = self._persist_df(
                df_with_folds.filter(F.col("fold") == fold_idx).drop("fold"),
                f"fold_{fold_idx}_val")

            fold_result = val_fold.select("SampleID", "label", "class_weight")
            for model_type in BASE_MODELS:
                pipeline, _ = build_model_pipeline(
                    model_type, self.selected_genes, self.best_params.get(model_type, {}),
                    precomputed_col=self.precomputed_col)
                model = pipeline.fit(train_fold)
                prob_col = model.transform(val_fold).select(
                    "SampleID", prob_udf(F.col("probability")).alias(model_alias[model_type]))
                fold_result = fold_result.join(prob_col, on="SampleID", how="left")
                del model, pipeline

            fold_result = self._persist_df(fold_result, f"oof_fold_{fold_idx}")
            oof_parts.append(fold_result)
            train_fold.unpersist()
            val_fold.unpersist()
            self._cleanup_cached_dfs()
            force_jvm_gc(self.spark)

        oof_df = oof_parts[0]
        for part in oof_parts[1:]:
            oof_df = oof_df.unionByName(part)
        oof_df = self._persist_df(oof_df, "oof_all")
        for part in oof_parts:
            if part != oof_df:
                part.unpersist()

        self.execution_times["oof_generation"] = time.time() - start
        logger.info(f"\n✓ OOF generation complete in {self.execution_times['oof_generation']:.1f}s")
        return oof_df

    def _assign_folds(self, df, n_folds: int):
        df = (df
              .withColumn("sample_hash", F.md5(F.col("SampleID").cast(StringType())))
              .withColumn("hash_value",
                         (F.conv(F.substring(F.col("sample_hash"), 1, 8), 16, 10) % 100)
                         .cast(FloatType()) / 100))
        window = Window.partitionBy("label").orderBy(F.col("hash_value").asc(), F.col("SampleID").asc())
        df = (df
              .withColumn("rank", F.row_number().over(window))
              .withColumn("total", F.count("*").over(Window.partitionBy("label")))
              .withColumn("fold", ((F.col("rank") - 1) * n_folds / F.col("total")).cast(IntegerType()))
              .drop("rank", "total", "sample_hash", "hash_value"))
        return self._persist_df(df, "folded_data")

    def train_meta_learner(self, oof_df):
        start = time.time()
        logger.info("\n" + "=" * 60)
        logger.info("TRAINING META LEARNER")
        logger.info("=" * 60)

        self._ensure_checkpoint_dir()
        meta_features = ["pred_lr", "pred_rf", "pred_gbt"]

        assembler = VectorAssembler(inputCols=meta_features, outputCol="meta_features",
                                    handleInvalid="error")
        scaler = StandardScaler(inputCol="meta_features", outputCol="meta_scaled",
                                withMean=True, withStd=True)
        meta_lr = LogisticRegression(
            featuresCol="meta_scaled", labelCol="label", weightCol="class_weight",
            family="binomial", maxIter=100)
        meta_pipeline = Pipeline(stages=[assembler, scaler, meta_lr])

        evaluator = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderPR")
        tvs = TrainValidationSplit(
            estimator=meta_pipeline,
            estimatorParamMaps=get_meta_param_grid(meta_lr),
            evaluator=evaluator, trainRatio=TUNING_TRAIN_RATIO, seed=self.seed, parallelism=1,
        )
        tvs_model = tvs.fit(oof_df)
        self.meta_model = tvs_model.bestModel

        best_meta_lr = self.meta_model.stages[-1]
        coefficients = best_meta_lr.coefficients.toArray()
        logger.info("\n▶ Meta-learner coefficients:")
        for name, coef in zip(meta_features, coefficients):
            logger.info(f"    {name:>12}: {coef:>8.4f}")
        logger.info(f"  Best: regParam={best_meta_lr.getRegParam():.4f}, "
                    f"elasticNetParam={best_meta_lr.getElasticNetParam():.4f}")

        self.execution_times["meta_training"] = time.time() - start
        del tvs_model, tvs, meta_pipeline
        oof_df.unpersist()
        self._cleanup_cached_dfs()
        force_jvm_gc(self.spark)
        logger.info(f"\n✓ Meta-learner done in {self.execution_times['meta_training']:.1f}s")
        return self.meta_model

    def optimize_threshold(self, n_thresholds: int = 21):
        start = time.time()
        logger.info("\n" + "=" * 60)
        logger.info("OPTIMIZING PER-MODEL THRESHOLDS")
        logger.info("=" * 60)

        prob_udf = probability_udf()
        for model_type in BASE_MODELS:
            model = self.base_models[model_type]
            preds = (model.transform(self.val_df)
                     .withColumn("prob_pos", prob_udf(F.col("probability")))
                     .select("label", "prob_pos"))
            rows = preds.collect()
            t, bacc = best_threshold_from_lists(
                [r["label"] for r in rows], [r["prob_pos"] for r in rows], n_thresholds)
            self.optimal_thresholds[model_type] = t
            logger.info(f"  {MODEL_LABELS[model_type]:<24} threshold={t:.4f}  bacc={bacc:.4f}")

        stacked_preds = self._persist_df(self.predict_stacked(self.val_df), "stacked_val_preds")
        rows = stacked_preds.select("label", F.col("prob_stack").alias("prob")).collect()
        t, bacc = best_threshold_from_lists(
            [r["label"] for r in rows], [r["prob"] for r in rows], n_thresholds)
        self.optimal_thresholds["stacking_ensemble"] = t
        self.optimal_threshold = t
        logger.info(f"  {'STACKING ENSEMBLE':<24} threshold={t:.4f}  bacc={bacc:.4f}")
        stacked_preds.unpersist()

        self.execution_times["threshold_optimization"] = time.time() - start
        return self.optimal_thresholds

    def _make_meta_features(self, df):
        prob_udf = probability_udf()
        model_alias = {"logistic_regression": "pred_lr", "random_forest": "pred_rf",
                       "gradient_boosting": "pred_gbt"}
        result = df.select("SampleID", "label")
        for model_type, base_model in self.base_models.items():
            prob_col = base_model.transform(df).select(
                "SampleID", prob_udf(F.col("probability")).alias(model_alias[model_type]))
            result = result.join(prob_col, on="SampleID", how="left")
        return result

    def predict_stacked(self, df):
        meta_df = self._make_meta_features(df)
        meta_predictions = self.meta_model.transform(meta_df)
        return meta_predictions.withColumn("prob_stack", probability_udf()(F.col("probability")))

    def evaluate(self):
        logger.info("\n" + "=" * 60)
        logger.info("FINAL EVALUATION ON TEST SET")
        logger.info("=" * 60)
        prob_udf = probability_udf()
        for model_type in BASE_MODELS:
            self._evaluate_base_model(model_type, prob_udf)
        self._evaluate_ensemble(prob_udf)
        return self.metrics

    def _evaluate_base_model(self, model_type, prob_udf):
        threshold = self.optimal_thresholds.get(model_type, 0.5)
        predictions = self.base_models[model_type].transform(self.test_df)
        preds_with_probs = (predictions
            .withColumn("prob_pos", prob_udf(F.col("probability")))
            .withColumn("pred_opt", F.when(F.col("prob_pos") >= threshold, 1.0).otherwise(0.0))
        ).select("SampleID", "label", "prob_pos", "pred_opt").persist(StorageLevel.MEMORY_AND_DISK)

        rows = preds_with_probs.collect()
        y_true = [r["label"] for r in rows]
        y_prob = [r["prob_pos"] for r in rows]
        y_pred = [r["pred_opt"] for r in rows]
        metrics = calculate_metrics(y_true, y_prob, y_pred, threshold)
        self.metrics[model_type] = metrics
        self.predictions[model_type] = preds_with_probs.withColumnRenamed("pred_opt", "pred")
        logger.info(f"  {MODEL_LABELS[model_type]}: ROC-AUC={metrics['ROC-AUC']:.4f} "
                    f"(thr={threshold:.3f}, F1={metrics['F1-score']:.4f})")

    def _evaluate_ensemble(self, prob_udf):
        threshold = self.optimal_thresholds.get("stacking_ensemble", 0.5)
        meta_predictions = self.meta_model.transform(self._make_meta_features(self.test_df))
        ensemble_preds = (meta_predictions
            .withColumn("prob_pos", prob_udf(F.col("probability")))
            .withColumn("pred", F.when(F.col("prob_pos") >= threshold, 1.0).otherwise(0.0))
        ).select("SampleID", "label", "prob_pos", "pred").persist(StorageLevel.MEMORY_AND_DISK)

        rows = ensemble_preds.collect()
        y_true = [r["label"] for r in rows]
        y_prob = [r["prob_pos"] for r in rows]
        y_pred = [r["pred"] for r in rows]
        metrics = calculate_metrics(y_true, y_prob, y_pred, threshold)
        self.metrics["stacking_ensemble"] = metrics
        self.predictions["stacking_ensemble"] = ensemble_preds
        logger.info(f"  STACKING: ROC-AUC={metrics['ROC-AUC']:.4f}  PR-AUC={metrics['PR-AUC']:.4f}  "
                    f"F1={metrics['F1-score']:.4f}")

    def collect_resource_metrics(self, split_meta: Dict):
        train_t = sum(v for k, v in self.execution_times.items()
                      if isinstance(v, (int, float)) and k not in DIAGNOSTIC_STEPS)
        diag_t = sum(v for k, v in self.execution_times.items()
                     if isinstance(v, (int, float)) and k in DIAGNOSTIC_STEPS)

        jvm_used_mb = None
        try:
            rt = self.spark._jvm.java.lang.Runtime.getRuntime()
            jvm_used_mb = float((rt.totalMemory() - rt.freeMemory()) / (1024 * 1024))
        except Exception:
            pass

        n_exec = 0
        try:
            n_exec = self.spark.sparkContext._jsc.sc().getExecutorMemoryStatus().size() - 1
        except Exception:
            pass

        exec_gb = parse_mem_gb(SPARK_EXECUTOR_MEMORY)
        driver_gb = parse_mem_gb(SPARK_DRIVER_MEMORY)
        cluster_gb = exec_gb * max(n_exec, 1) + driver_gb

        self.resource_metrics = {
            "engine": "spark",
            "seed": self.seed,
            "feature_method": self.feature_method,
            "num_selected_genes_K": self.num_genes,
            "total_training_time_sec": train_t,
            "total_diagnostic_time_sec": diag_t,
            "total_wall_time_sec": train_t + diag_t,
            "peak_python_driver_memory_mb": get_peak_memory_mb(),
            "spark_driver_jvm_used_mb": jvm_used_mb,
            "spark_driver_memory_requested_gb": driver_gb,
            "spark_executor_memory_requested_gb": exec_gb,
            "spark_num_executors": n_exec,
            "spark_master": SPARK_MASTER,
            "spark_deployment": ("single-node standalone Spark"
                                 if "127.0.0.1" in SPARK_MASTER or SPARK_MASTER.startswith("local")
                                 else "multi-node Spark"),
            "spark_cluster_memory_provisioned_gb": cluster_gb,
            "cpu_cores_available": os.cpu_count(),
            "spark_default_parallelism": self.spark.sparkContext.defaultParallelism,
            "dataset_train_rows": split_meta.get("train_rows"),
            "dataset_val_rows": split_meta.get("val_rows"),
            "dataset_test_rows": split_meta.get("test_rows"),
            "dataset_total_genes": split_meta.get("total_genes"),
            "dataset_selected_genes": self.num_genes,
            "dataset_size_bytes": split_meta.get("source_dataset_size_bytes"),
            "step_times_sec": self.execution_times,
        }
        return self.resource_metrics

    # ---------------- learning curves (kept identical to your version) ------------

    def compute_learning_curves_spark(self, train_sizes: List[float] = None, n_folds=None):
        if train_sizes is None:
            train_sizes = LEARNING_CURVE_TRAIN_SIZES
        start = time.time()
        logger.info("\n" + "=" * 60)
        logger.info("COMPUTING LEARNING CURVES (Spark)")
        logger.info("=" * 60)

        self._ensure_checkpoint_dir()
        learning_curves = {}

        for model_type in BASE_MODELS + ["stacking_ensemble"]:
            train_scores, val_scores, n_samples_list, sizes_used = [], [], [], []
            for frac in train_sizes:
                frac = float(frac)
                sample_df = self._stratified_sample_deterministic(
                    self.train_df, frac, seed_salt=f"lc_{model_type}_{frac:.3f}")
                sample_df = self._persist_df(sample_df, f"lc_sample_{model_type}_{frac:.2f}")
                actual_n = sample_df.count()
                if actual_n < 10:
                    sample_df.unpersist()
                    continue
                try:
                    if model_type == "stacking_ensemble":
                        train_auc, val_auc = self._learning_curve_point_ensemble(sample_df)
                    else:
                        train_auc, val_auc = self._learning_curve_point_base(model_type, sample_df)
                except Exception as e:
                    logger.warning(f"  size={frac:.0%} failed: {e}")
                    sample_df.unpersist()
                    self._cleanup_cached_dfs()
                    continue
                sample_df.unpersist()
                self._cleanup_cached_dfs()
                force_jvm_gc(self.spark)
                train_scores.append(train_auc)
                val_scores.append(val_auc)
                n_samples_list.append(actual_n)
                sizes_used.append(frac)
                logger.info(f"  {model_type} size={frac:.0%} n={actual_n} "
                            f"train={train_auc:.4f} val={val_auc:.4f}")
            learning_curves[model_type] = {
                "train_size_fractions": sizes_used,
                "n_samples": n_samples_list,
                "train_scores": train_scores,
                "val_scores": val_scores,
            }
        self.learning_curves = learning_curves
        self.execution_times["learning_curves"] = time.time() - start
        logger.info(f"✓ Learning curves done in {self.execution_times['learning_curves']:.1f}s")
        return learning_curves

    def _stratified_sample_deterministic(self, df, frac: float, seed_salt: str):
        salted = (df
            .withColumn("lc_hash", F.md5(F.concat(F.col("SampleID").cast(StringType()), F.lit(seed_salt))))
            .withColumn("lc_hash_value",
                       (F.conv(F.substring(F.col("lc_hash"), 1, 8), 16, 10) % 100).cast(FloatType()) / 100))
        window = Window.partitionBy("label").orderBy(F.col("lc_hash_value").asc(), F.col("SampleID").asc())
        ranked = (salted
            .withColumn("lc_rank", F.row_number().over(window))
            .withColumn("lc_total", F.count("*").over(Window.partitionBy("label"))))
        return (ranked
            .filter(F.col("lc_rank") / F.col("lc_total") <= frac)
            .drop("lc_hash", "lc_hash_value", "lc_rank", "lc_total"))

    def _learning_curve_point_base(self, model_type, sample_df):
        pipeline, _ = build_model_pipeline(
            model_type, self.selected_genes, self.best_params.get(model_type, {}),
            precomputed_col=self.precomputed_col)
        model = pipeline.fit(sample_df)
        evaluator = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderROC")
        train_auc = evaluator.evaluate(model.transform(sample_df))
        val_auc = evaluator.evaluate(model.transform(self.val_df))
        del model, pipeline
        return float(train_auc), float(val_auc)

    def _learning_curve_point_ensemble(self, sample_df):
        prob_udf = probability_udf()
        model_alias = {"logistic_regression": "pred_lr", "random_forest": "pred_rf",
                       "gradient_boosting": "pred_gbt"}
        base_train = self._stratified_sample_deterministic(sample_df, 0.7, seed_salt="lc_inner_split")
        meta_train = sample_df.join(base_train.select("SampleID"), on="SampleID", how="left_anti")
        base_train = self._persist_df(base_train, "lc_base_train")
        meta_train = self._persist_df(meta_train, "lc_meta_train")

        base_models_cv = {}
        for mt in BASE_MODELS:
            pipeline, _ = build_model_pipeline(
                mt, self.selected_genes, self.best_params.get(mt, {}),
                precomputed_col=self.precomputed_col)
            base_models_cv[mt] = pipeline.fit(base_train)

        def make_meta_features(df):
            result = df.select("SampleID", "label")
            for mt, model in base_models_cv.items():
                prob_col = model.transform(df).select(
                    "SampleID", prob_udf(F.col("probability")).alias(model_alias[mt]))
                result = result.join(prob_col, on="SampleID", how="left")
            return result

        meta_features_train = make_meta_features(meta_train).join(
            meta_train.select("SampleID", "class_weight"), on="SampleID", how="left")
        meta_features_train = self._persist_df(meta_features_train, "lc_meta_features_train")

        assembler = VectorAssembler(inputCols=["pred_lr", "pred_rf", "pred_gbt"],
                                    outputCol="meta_features", handleInvalid="error")
        scaler = StandardScaler(inputCol="meta_features", outputCol="meta_scaled",
                                withMean=True, withStd=True)
        meta_lr = LogisticRegression(
            featuresCol="meta_scaled", labelCol="label", weightCol="class_weight",
            family="binomial", maxIter=100, regParam=0.01, elasticNetParam=0.0)
        meta_model = Pipeline(stages=[assembler, scaler, meta_lr]).fit(meta_features_train)

        evaluator = BinaryClassificationEvaluator(labelCol="label", metricName="areaUnderROC")
        train_auc = evaluator.evaluate(meta_model.transform(meta_features_train))
        val_auc = evaluator.evaluate(meta_model.transform(make_meta_features(self.val_df)))

        base_train.unpersist()
        meta_train.unpersist()
        meta_features_train.unpersist()
        del meta_model
        return float(train_auc), float(val_auc)


# =============================================================================
# SKLEARN HELPERS
# =============================================================================

def _sk_stratified_split(df: pd.DataFrame, train_ratio: float, val_ratio: float, seed: int):
    salt = f"::seed{seed}"
    df = df.assign(hash_value=df["SampleID"].astype(str).apply(lambda s: hash_fraction(s, salt)).values)
    df = df.sort_values(["label", "hash_value", "SampleID"]).reset_index(drop=True)
    df["rank"] = df.groupby("label")["hash_value"].rank(method="first")
    df["total"] = df.groupby("label")["label"].transform("count")
    frac = df["rank"] / df["total"]
    split = np.where(frac <= train_ratio, "train",
             np.where(frac <= train_ratio + val_ratio, "val", "test"))
    df = df.drop(columns=["hash_value", "rank", "total"])
    return (df[split == "train"].reset_index(drop=True),
            df[split == "val"].reset_index(drop=True),
            df[split == "test"].reset_index(drop=True))


def _sk_assign_folds(df: pd.DataFrame, n_folds: int):
    df = df.assign(hash_value=df["SampleID"].astype(str).apply(lambda s: hash_fraction(s, "")).values)
    df = df.sort_values(["label", "hash_value", "SampleID"]).reset_index(drop=True)
    df["rank"] = df.groupby("label")["hash_value"].rank(method="first")
    df["total"] = df.groupby("label")["label"].transform("count")
    df["fold"] = (((df["rank"] - 1) * n_folds) / df["total"]).astype(int)
    return df.drop(columns=["hash_value", "rank", "total"])


def _sk_class_weights(train_df: pd.DataFrame) -> Dict[float, float]:
    counts = train_df["label"].value_counts()
    total = counts.sum()
    return {float(lbl): total / (2.0 * cnt) for lbl, cnt in counts.items()}


def _sk_effective_C(n_train: int, reg_param: float) -> float:
    return 1.0 / (max(n_train, 1) * max(reg_param, 1e-12))


def _sk_build_base_model(model_type: str, seed: int, params: Dict = None, n_train: int = None):
    params = params or {}
    if model_type == "logistic_regression":
        reg_param = float(params.get("regParam", 0.01))
        elastic_net = float(params.get("elasticNetParam", 0.0))
        if n_train is None:
            raise ValueError("logistic_regression requires n_train")
        C = _sk_effective_C(n_train, reg_param)
        # lbfgs converges quickly; saga needs more iterations for L1 / elastic-net.
        if elastic_net <= 0.0:
            return SkLogisticRegression(max_iter=500, C=C, penalty="l2", solver="lbfgs")
        elif elastic_net >= 1.0:
            return SkLogisticRegression(max_iter=5000, C=C, penalty="l1",
                                        solver="saga", tol=1e-4)
        else:
            return SkLogisticRegression(max_iter=5000, C=C, penalty="elasticnet",
                                        solver="saga", l1_ratio=elastic_net, tol=1e-4)
    elif model_type == "random_forest":
        return SkRandomForestClassifier(
            n_estimators=int(params.get("numTrees", 50)),
            max_depth=int(params.get("maxDepth", 8)),
            min_samples_leaf=5, random_state=seed, n_jobs=-1)
    elif model_type == "gradient_boosting":
        return SkGradientBoostingClassifier(
            n_estimators=int(params.get("maxIter", 30)),
            max_depth=int(params.get("maxDepth", 3)),
            learning_rate=float(params.get("stepSize", 0.1)),
            random_state=seed)
    raise ValueError(f"Unknown model_type: {model_type}")


def _sk_build_meta_model(params: Dict, n_train: int):
    params = params or {}
    reg_param = float(params.get("regParam", 0.01))
    elastic_net = float(params.get("elasticNetParam", 0.0))
    C = _sk_effective_C(n_train, reg_param)
    if elastic_net <= 0.0:
        return SkLogisticRegression(max_iter=500, C=C, penalty="l2", solver="lbfgs")
    elif elastic_net >= 1.0:
        return SkLogisticRegression(max_iter=5000, C=C, penalty="l1",
                                    solver="saga", tol=1e-4)
    else:
        return SkLogisticRegression(max_iter=5000, C=C, penalty="elasticnet",
                                    solver="saga", l1_ratio=elastic_net, tol=1e-4)


def _sk_select_features_hybrid(train_df, gene_cols, num_select, seed):
    X_train = train_df[gene_cols].to_numpy(dtype=np.float64)
    y_train = train_df["label"].to_numpy()
    w_train = train_df["class_weight"].to_numpy()

    anova_keep_count = int(num_select * ANOVA_FILTER_FACTOR)
    f_vals, _ = f_classif(X_train, y_train)
    f_vals = np.nan_to_num(f_vals, nan=-np.inf)
    anova_order = np.argsort(f_vals)[::-1]
    anova_filtered_genes = [gene_cols[i] for i in anova_order[:anova_keep_count]]

    rf = SkRandomForestClassifier(
        n_estimators=RF_SELECTOR_NUM_TREES,
        max_depth=RF_SELECTOR_MAX_DEPTH,
        min_samples_leaf=RF_SELECTOR_MIN_SAMPLES_LEAF,
        random_state=seed, n_jobs=-1)
    rf.fit(train_df[anova_filtered_genes].to_numpy(dtype=np.float64),
           y_train, sample_weight=w_train)
    importance_order = np.argsort(rf.feature_importances_)[::-1]
    return [anova_filtered_genes[i] for i in importance_order[:num_select]]


class SklearnStackingPipeline:
    def __init__(self, feature_method: str, num_genes: int, seed: int, resource_log_path: str):
        self.feature_method = feature_method
        self.num_genes = num_genes
        self.seed = seed
        self.resource_log_path = resource_log_path

        self.selected_genes = None
        self.scaler_for_lr = None
        self.pca_model = None
        self.variance_filtered_genes = None
        self.anova_filtered_genes = None
        self.base_models = {}
        self.best_params = {}
        self.tuning_val_scores = {}
        self.meta_model = None
        self.meta_scaler = None
        self.optimal_thresholds: Dict[str, float] = {}
        self.optimal_threshold = DEFAULT_THRESHOLD

        self.metrics = {}
        self.predictions = {}
        self.execution_times = {}
        self.learning_curves = {}

        # NEW: feature importance scores for figures
        self.feature_importances = {}
        self.anova_f_scores = None
        self.pca_explained_variance = None

        self._t0 = time.time()

    def _log_step(self, step_name):
        self.execution_times[step_name] = time.time() - self._t0
        self._t0 = time.time()
        partial = {
            "engine": "sklearn",
            "seed": self.seed,
            "feature_method": self.feature_method,
            "num_selected_genes_K": self.num_genes,
            "last_completed_step": step_name,
            "peak_python_driver_memory_mb": get_peak_memory_mb(),
            "step_times_sec": dict(self.execution_times),
        }
        os.makedirs(os.path.dirname(self.resource_log_path), exist_ok=True)
        with open(self.resource_log_path, "w") as f:
            json.dump(partial, f, indent=2, default=str)

    def load_and_split(self, data_path):
        df = pd.read_parquet(data_path)
        if "SampleID" not in df.columns:
            df = df.reset_index().rename(columns={"index": "SampleID"})
            df["SampleID"] = df["SampleID"].astype(str)
        self.gene_cols = get_gene_columns(df)
        self.total_genes = len(self.gene_cols)
        train_df, val_df, test_df = _sk_stratified_split(df, TRAIN_RATIO, VAL_RATIO, self.seed)
        self.class_weights = _sk_class_weights(train_df)
        train_df = train_df.assign(class_weight=train_df["label"].map(self.class_weights).astype(float))
        self.train_df, self.val_df, self.test_df = train_df, val_df, test_df
        self._log_step("load_and_split")
        return self

    def select_features(self):
        gene_cols = self.gene_cols
        X_train = self.train_df[gene_cols].to_numpy(dtype=np.float64)
        y_train = self.train_df["label"].to_numpy()

        if self.feature_method == "rf":
            rf = SkRandomForestClassifier(
                n_estimators=RF_SELECTOR_NUM_TREES,
                max_depth=RF_SELECTOR_MAX_DEPTH,
                min_samples_leaf=RF_SELECTOR_MIN_SAMPLES_LEAF,
                random_state=self.seed, n_jobs=-1)
            rf.fit(X_train, y_train, sample_weight=self.train_df["class_weight"].to_numpy())
            order = np.argsort(rf.feature_importances_)[::-1]
            self.selected_genes = [gene_cols[i] for i in order[:self.num_genes]]
            self.feature_importances = {gene_cols[i]: float(rf.feature_importances_[i])
                                        for i in order[:self.num_genes]}
        elif self.feature_method == "anova":
            f_vals, _ = f_classif(X_train, y_train)
            f_vals = np.nan_to_num(f_vals, nan=-np.inf)
            order = np.argsort(f_vals)[::-1]
            self.selected_genes = [gene_cols[i] for i in order[:self.num_genes]]
            self.anova_f_scores = {gene_cols[i]: float(f_vals[i])
                                   for i in order[:self.num_genes]}
        elif self.feature_method == "hybrid":
            self.selected_genes = _sk_select_features_hybrid(
                self.train_df, gene_cols, self.num_genes, self.seed)
            anova_keep_count = int(self.num_genes * ANOVA_FILTER_FACTOR)
            f_vals, _ = f_classif(X_train, y_train)
            f_vals = np.nan_to_num(f_vals, nan=-np.inf)
            anova_order = np.argsort(f_vals)[::-1]
            self.anova_filtered_genes = [gene_cols[i] for i in anova_order[:anova_keep_count]]
        elif self.feature_method == "pca":
            variances = np.nanvar(X_train, axis=0)
            order = np.argsort(variances)[::-1]
            self.variance_filtered_genes = [gene_cols[i] for i in order[:2000]]
            X_filtered = self.train_df[self.variance_filtered_genes].to_numpy(dtype=np.float64)
            self.pca_model = SkPCA(n_components=PCA_COMPONENTS, random_state=self.seed)
            self.pca_model.fit(X_filtered)
            self.selected_genes = [f"PC{i+1}" for i in range(PCA_COMPONENTS)]
            self.pca_explained_variance = self.pca_model.explained_variance_ratio_.tolist()
        else:
            raise ValueError(f"Unknown feature method: {self.feature_method}")
        self._log_step("feature_selection")
        return self

    def _featurize(self, df):
        if self.feature_method == "pca":
            X = df[self.variance_filtered_genes].to_numpy(dtype=np.float64)
            return self.pca_model.transform(X)
        return df[self.selected_genes].to_numpy(dtype=np.float64)

    def _sk_inner_train_val_split(self, df, train_ratio=TUNING_TRAIN_RATIO):
        hv = df["SampleID"].astype(str).apply(lambda s: hash_fraction(s, "::tune"))
        tmp = df.assign(_tune_hash=hv.values)
        mask = tmp["_tune_hash"] <= train_ratio
        return (tmp[mask].drop(columns=["_tune_hash"]).reset_index(drop=True),
                tmp[~mask].drop(columns=["_tune_hash"]).reset_index(drop=True))

    def train_base_models(self):
        start = time.time()
        logger.info("=" * 60)
        logger.info("TUNING AND TRAINING BASE MODELS (sklearn)")
        logger.info("=" * 60)

        inner_train, inner_val = self._sk_inner_train_val_split(self.train_df)
        X_it = self._featurize(inner_train)
        y_it = inner_train["label"].to_numpy()
        w_it = inner_train["class_weight"].to_numpy()
        X_iv = self._featurize(inner_val)
        y_iv = inner_val["label"].to_numpy()
        n_it = len(y_it)

        for model_type in BASE_MODELS:
            logger.info(f"\n▶ {model_type.upper()}")
            grid = sk_param_grid(model_type)
            best_score, best_params = -1.0, grid[0]
            for params in grid:
                try:
                    if model_type == "logistic_regression":
                        scaler = SkStandardScaler().fit(X_it)
                        model = _sk_build_base_model(model_type, self.seed, params, n_train=n_it)
                        model.fit(scaler.transform(X_it), y_it, sample_weight=w_it)
                        val_prob = model.predict_proba(scaler.transform(X_iv))[:, 1]
                    else:
                        model = _sk_build_base_model(model_type, self.seed, params, n_train=n_it)
                        model.fit(X_it, y_it, sample_weight=w_it)
                        val_prob = model.predict_proba(X_iv)[:, 1]
                    score = roc_auc_score(y_iv, val_prob)
                    if score > best_score:
                        best_score, best_params = score, params
                except Exception as e:
                    logger.warning(f"    params={params} failed: {e}")
                    continue
            self.best_params[model_type] = best_params
            self.tuning_val_scores[model_type] = best_score
            logger.info(f"  ✓ {best_params} (val ROC-AUC={best_score:.4f})")

        logger.info("\n  Refitting on full training set...")
        X_train = self._featurize(self.train_df)
        y_train = self.train_df["label"].to_numpy()
        w_train = self.train_df["class_weight"].to_numpy()
        n_train = len(y_train)

        for model_type in BASE_MODELS:
            params = self.best_params.get(model_type, {})
            if model_type == "logistic_regression":
                self.scaler_for_lr = SkStandardScaler().fit(X_train)
                model = _sk_build_base_model(model_type, self.seed, params, n_train=n_train)
                model.fit(self.scaler_for_lr.transform(X_train), y_train, sample_weight=w_train)
            else:
                model = _sk_build_base_model(model_type, self.seed, params, n_train=n_train)
                model.fit(X_train, y_train, sample_weight=w_train)
            self.base_models[model_type] = model

        self.execution_times["base_models"] = time.time() - start
        self._log_step("base_models")
        return self

    def _base_model_proba(self, model_type, X):
        model = self.base_models[model_type]
        if model_type == "logistic_regression":
            X = self.scaler_for_lr.transform(X)
        return model.predict_proba(X)[:, 1]

    def generate_oof_predictions(self, n_folds=5):
        folded = _sk_assign_folds(self.train_df, n_folds)
        oof_rows = []
        for fold_idx in range(n_folds):
            train_fold = folded[folded["fold"] != fold_idx]
            val_fold = folded[folded["fold"] == fold_idx]
            X_tr = self._featurize(train_fold)
            y_tr = train_fold["label"].to_numpy()
            w_tr = train_fold["class_weight"].to_numpy()
            X_val = self._featurize(val_fold)
            n_tr = len(y_tr)

            fold_preds = {"SampleID": val_fold["SampleID"].values,
                          "label": val_fold["label"].values}
            for model_type in BASE_MODELS:
                params = self.best_params.get(model_type, {})
                if model_type == "logistic_regression":
                    scaler = SkStandardScaler().fit(X_tr)
                    model = _sk_build_base_model(model_type, self.seed, params, n_train=n_tr)
                    model.fit(scaler.transform(X_tr), y_tr, sample_weight=w_tr)
                    proba = model.predict_proba(scaler.transform(X_val))[:, 1]
                else:
                    model = _sk_build_base_model(model_type, self.seed, params, n_train=n_tr)
                    model.fit(X_tr, y_tr, sample_weight=w_tr)
                    proba = model.predict_proba(X_val)[:, 1]
                fold_preds[{"logistic_regression": "pred_lr", "random_forest": "pred_rf",
                            "gradient_boosting": "pred_gbt"}[model_type]] = proba
            oof_rows.append(pd.DataFrame(fold_preds))
        oof_df = pd.concat(oof_rows, ignore_index=True)
        self._log_step("oof_generation")
        return oof_df

    def train_meta_learner(self, oof_df):
        meta_features = ["pred_lr", "pred_rf", "pred_gbt"]
        X_meta = oof_df[meta_features].to_numpy(dtype=np.float64)
        y_meta = oof_df["label"].to_numpy()
        w_meta = oof_df["label"].map(self.class_weights).astype(float).to_numpy()
        n_meta = len(y_meta)

        rng = np.random.RandomState(self.seed)
        idx = rng.permutation(n_meta)
        n_fit = int(round(TUNING_TRAIN_RATIO * n_meta))
        fit_idx, val_idx = idx[:n_fit], idx[n_fit:]
        X_fit, y_fit, w_fit = X_meta[fit_idx], y_meta[fit_idx], w_meta[fit_idx]
        X_val, y_val = X_meta[val_idx], y_meta[val_idx]

        grid = sk_meta_param_grid()
        scaler = SkStandardScaler().fit(X_fit)
        X_fit_s, X_val_s = scaler.transform(X_fit), scaler.transform(X_val)

        best_score, best_params = -1.0, grid[0]
        for params in grid:
            try:
                model = _sk_build_meta_model(params, n_train=len(y_fit))
                model.fit(X_fit_s, y_fit, sample_weight=w_fit)
                p = model.predict_proba(X_val_s)[:, 1]
                score = average_precision_score(y_val, p)
                if score > best_score:
                    best_score, best_params = score, params
            except Exception as e:
                logger.warning(f"    meta params={params} failed: {e}")
                continue
        logger.info(f"  ✓ Meta {best_params} (val PR-AUC={best_score:.4f})")

        self.meta_scaler = SkStandardScaler().fit(X_meta)
        X_all = self.meta_scaler.transform(X_meta)
        self.meta_model = _sk_build_meta_model(best_params, n_train=n_meta)
        self.meta_model.fit(X_all, y_meta, sample_weight=w_meta)
        self.best_params["meta_learner"] = best_params
        self.tuning_val_scores["meta_learner"] = best_score

        self._log_step("meta_training")
        return self.meta_model

    def _predict_stacked(self, df):
        X = self._featurize(df)
        preds = np.column_stack([
            self._base_model_proba("logistic_regression", X),
            self._base_model_proba("random_forest", X),
            self._base_model_proba("gradient_boosting", X),
        ])
        return self.meta_model.predict_proba(self.meta_scaler.transform(preds))[:, 1]

    def optimize_threshold(self, n_thresholds=21):
        logger.info("\n" + "=" * 60)
        logger.info("OPTIMIZING PER-MODEL THRESHOLDS (sklearn)")
        logger.info("=" * 60)
        X_val = self._featurize(self.val_df)
        y_val = self.val_df["label"].to_numpy()

        for model_type in BASE_MODELS:
            prob = self._base_model_proba(model_type, X_val)
            t, bacc = best_threshold_from_lists(y_val, prob, n_thresholds)
            self.optimal_thresholds[model_type] = t
            logger.info(f"  {MODEL_LABELS[model_type]:<24} threshold={t:.4f} bacc={bacc:.4f}")

        prob_stack = self._predict_stacked(self.val_df)
        t, bacc = best_threshold_from_lists(y_val, prob_stack, n_thresholds)
        self.optimal_thresholds["stacking_ensemble"] = t
        self.optimal_threshold = t
        logger.info(f"  {'STACKING ENSEMBLE':<24} threshold={t:.4f} bacc={bacc:.4f}")
        self._log_step("threshold_optimization")
        return self.optimal_thresholds

    def evaluate(self):
        X_test = self._featurize(self.test_df)
        y_true = self.test_df["label"].to_numpy()

        for model_type in BASE_MODELS:
            threshold = self.optimal_thresholds.get(model_type, 0.5)
            prob = self._base_model_proba(model_type, X_test)
            pred_opt = (prob >= threshold).astype(float)
            self.metrics[model_type] = calculate_metrics(y_true, prob, pred_opt, threshold)
            self.predictions[model_type] = pd.DataFrame(
                {"label": y_true, "prob_pos": prob, "pred": pred_opt})

        threshold = self.optimal_thresholds.get("stacking_ensemble", 0.5)
        prob_stack = self._predict_stacked(self.test_df)
        pred_stack = (prob_stack >= threshold).astype(float)
        self.metrics["stacking_ensemble"] = calculate_metrics(y_true, prob_stack, pred_stack, threshold)
        self.predictions["stacking_ensemble"] = pd.DataFrame(
            {"label": y_true, "prob_pos": prob_stack, "pred": pred_stack})

        self._log_step("evaluation")
        return self.metrics

    # ---------------- learning curves (kept identical) ------------------------

    def compute_learning_curves_sklearn(self, train_sizes=None, n_folds=None):
        if train_sizes is None:
            train_sizes = LEARNING_CURVE_TRAIN_SIZES
        start = time.time()
        logger.info("\n" + "=" * 60)
        logger.info("COMPUTING LEARNING CURVES (sklearn)")
        logger.info("=" * 60)

        learning_curves = {}
        for model_type in BASE_MODELS + ["stacking_ensemble"]:
            train_scores, val_scores, n_samples_list, sizes_used = [], [], [], []
            for frac in train_sizes:
                frac = float(frac)
                sample_df = self._stratified_sample_pandas(
                    self.train_df, frac, salt=f"lc_{model_type}_{frac:.3f}")
                actual_n = len(sample_df)
                if actual_n < 10:
                    continue
                try:
                    if model_type == "stacking_ensemble":
                        train_auc, val_auc = self._learning_curve_point_ensemble_sklearn(sample_df)
                    else:
                        train_auc, val_auc = self._learning_curve_point_base_sklearn(model_type, sample_df)
                except Exception as e:
                    logger.warning(f"  {model_type} size={frac:.0%} failed: {e}")
                    continue
                train_scores.append(train_auc)
                val_scores.append(val_auc)
                n_samples_list.append(actual_n)
                sizes_used.append(frac)
                logger.info(f"  {model_type} size={frac:.0%} n={actual_n} "
                            f"train={train_auc:.4f} val={val_auc:.4f}")
            learning_curves[model_type] = {
                "train_size_fractions": sizes_used,
                "n_samples": n_samples_list,
                "train_scores": train_scores,
                "val_scores": val_scores,
            }
        self.learning_curves = learning_curves
        self.execution_times["learning_curves"] = time.time() - start
        logger.info(f"✓ Learning curves done in {self.execution_times['learning_curves']:.1f}s")
        return learning_curves

    def _stratified_sample_pandas(self, df, frac, salt):
        hv = df["SampleID"].astype(str).apply(lambda s: hash_fraction(s, salt))
        tmp = df.assign(_lc_hash=hv.values)
        tmp = tmp.sort_values(["label", "_lc_hash", "SampleID"]).reset_index(drop=True)
        tmp["_lc_rank"] = tmp.groupby("label")["_lc_hash"].rank(method="first")
        tmp["_lc_total"] = tmp.groupby("label")["label"].transform("count")
        keep = tmp["_lc_rank"] / tmp["_lc_total"] <= frac
        return tmp[keep].drop(columns=["_lc_hash", "_lc_rank", "_lc_total"]).reset_index(drop=True)

    def _learning_curve_point_base_sklearn(self, model_type, sample_df):
        X_train = self._featurize(sample_df)
        y_train = sample_df["label"].to_numpy()
        w_train = sample_df["class_weight"].to_numpy()
        n_train = len(y_train)
        X_val = self._featurize(self.val_df)
        y_val = self.val_df["label"].to_numpy()

        if model_type == "logistic_regression":
            scaler = SkStandardScaler().fit(X_train)
            model = _sk_build_base_model(model_type, self.seed,
                                         self.best_params.get(model_type, {}), n_train=n_train)
            model.fit(scaler.transform(X_train), y_train, sample_weight=w_train)
            train_prob = model.predict_proba(scaler.transform(X_train))[:, 1]
            val_prob = model.predict_proba(scaler.transform(X_val))[:, 1]
        else:
            model = _sk_build_base_model(model_type, self.seed,
                                         self.best_params.get(model_type, {}), n_train=n_train)
            model.fit(X_train, y_train, sample_weight=w_train)
            train_prob = model.predict_proba(X_train)[:, 1]
            val_prob = model.predict_proba(X_val)[:, 1]
        return float(roc_auc_score(y_train, train_prob)), float(roc_auc_score(y_val, val_prob))

    def _learning_curve_point_ensemble_sklearn(self, sample_df):
        base_train = self._stratified_sample_pandas(sample_df, 0.7, salt="lc_inner_split")
        meta_train = sample_df[~sample_df["SampleID"].isin(base_train["SampleID"])].reset_index(drop=True)

        X_base_train = self._featurize(base_train)
        y_base_train = base_train["label"].to_numpy()
        w_base_train = base_train["class_weight"].to_numpy()
        n_base_train = len(y_base_train)

        base_models_cv, scalers_cv = {}, {}
        for model_type in BASE_MODELS:
            params = self.best_params.get(model_type, {})
            if model_type == "logistic_regression":
                scaler = SkStandardScaler().fit(X_base_train)
                model = _sk_build_base_model(model_type, self.seed, params, n_train=n_base_train)
                model.fit(scaler.transform(X_base_train), y_base_train, sample_weight=w_base_train)
                scalers_cv[model_type] = scaler
            else:
                model = _sk_build_base_model(model_type, self.seed, params, n_train=n_base_train)
                model.fit(X_base_train, y_base_train, sample_weight=w_base_train)
            base_models_cv[model_type] = model

        def base_proba(model_type, X):
            model = base_models_cv[model_type]
            if model_type == "logistic_regression":
                X = scalers_cv[model_type].transform(X)
            return model.predict_proba(X)[:, 1]

        X_meta_train = self._featurize(meta_train)
        meta_feat_train = np.column_stack([
            base_proba("logistic_regression", X_meta_train),
            base_proba("random_forest", X_meta_train),
            base_proba("gradient_boosting", X_meta_train),
        ])
        y_meta_train = meta_train["label"].to_numpy()
        w_meta_train = meta_train["label"].map(self.class_weights).astype(float).to_numpy()

        meta_params = self.best_params.get("meta_learner", {"regParam": 0.01, "elasticNetParam": 0.0})
        meta_scaler = SkStandardScaler().fit(meta_feat_train)
        meta_model = _sk_build_meta_model(meta_params, n_train=len(y_meta_train))
        meta_model.fit(meta_scaler.transform(meta_feat_train), y_meta_train,
                       sample_weight=w_meta_train)

        train_prob = meta_model.predict_proba(meta_scaler.transform(meta_feat_train))[:, 1]
        train_auc = roc_auc_score(y_meta_train, train_prob)

        X_val = self._featurize(self.val_df)
        meta_feat_val = np.column_stack([
            base_proba("logistic_regression", X_val),
            base_proba("random_forest", X_val),
            base_proba("gradient_boosting", X_val),
        ])
        y_val = self.val_df["label"].to_numpy()
        val_prob = meta_model.predict_proba(meta_scaler.transform(meta_feat_val))[:, 1]
        return float(train_auc), float(roc_auc_score(y_val, val_prob))

    def collect_resource_metrics(self):
        train_t = sum(v for k, v in self.execution_times.items()
                      if isinstance(v, (int, float)) and k not in DIAGNOSTIC_STEPS)
        diag_t = sum(v for k, v in self.execution_times.items()
                     if isinstance(v, (int, float)) and k in DIAGNOSTIC_STEPS)
        return {
            "engine": "sklearn",
            "seed": self.seed,
            "feature_method": self.feature_method,
            "num_selected_genes_K": self.num_genes,
            "total_training_time_sec": train_t,
            "total_diagnostic_time_sec": diag_t,
            "total_wall_time_sec": train_t + diag_t,
            "peak_python_driver_memory_mb": get_peak_memory_mb(),
            "peak_process_memory_mb": get_peak_memory_mb(),
            "cpu_cores_available": os.cpu_count(),
            "dataset_train_rows": len(self.train_df),
            "dataset_val_rows": len(self.val_df),
            "dataset_test_rows": len(self.test_df),
            "dataset_total_genes": self.total_genes,
            "dataset_selected_genes": self.num_genes,
            "dataset_size_bytes": get_dir_size_bytes(DATA_PATH),
            "step_times_sec": self.execution_times,
        }


# =============================================================================
# WORKERS
# =============================================================================

def run_sklearn_seed_worker(method, seed, data_path, output_dir):
    t0 = time.time()
    seed_output_dir = os.path.join(output_dir, method, f"seed_{seed}", "engine_sklearn")
    os.makedirs(seed_output_dir, exist_ok=True)
    resource_log_path = os.path.join(seed_output_dir, "resource_metrics_partial.json")
    num_genes = PCA_COMPONENTS if method == "pca" else NUM_SELECTED_GENES

    success = False
    try:
        pipeline = SklearnStackingPipeline(method, num_genes, seed, resource_log_path)
        pipeline.load_and_split(data_path)
        pipeline.select_features()
        pipeline.train_base_models()
        oof_df = pipeline.generate_oof_predictions(n_folds=N_FOLDS)
        pipeline.train_meta_learner(oof_df)
        pipeline.optimize_threshold(n_thresholds=21)
        pipeline.evaluate()
        if not SKIP_LEARNING_CURVES:
            pipeline.compute_learning_curves_sklearn(train_sizes=LEARNING_CURVE_TRAIN_SIZES)

        resource_metrics = pipeline.collect_resource_metrics()
        resource_metrics["end_to_end_wall_sec"] = time.time() - t0

        with open(os.path.join(seed_output_dir, "metrics.json"), "w") as f:
            json.dump(pipeline.metrics, f, indent=2, default=str)
        with open(os.path.join(seed_output_dir, "resource_metrics.json"), "w") as f:
            json.dump(resource_metrics, f, indent=2, default=str)
        with open(os.path.join(seed_output_dir, "learning_curves.json"), "w") as f:
            json.dump(pipeline.learning_curves, f, indent=2, default=str)
        with open(os.path.join(seed_output_dir, "run_config.json"), "w") as f:
            json.dump(run_config_snapshot(), f, indent=2, default=str)
        with open(os.path.join(seed_output_dir, "selected_genes.json"), "w") as f:
            json.dump(pipeline.selected_genes, f, indent=2)
        with open(os.path.join(seed_output_dir, "config.json"), "w") as f:
            json.dump({
                "feature_method": pipeline.feature_method,
                "optimal_threshold": pipeline.optimal_threshold,
                "optimal_thresholds": pipeline.optimal_thresholds,
                "num_selected_genes": pipeline.num_genes,
                "seed": pipeline.seed,
                "execution_times": pipeline.execution_times,
                "best_params": pipeline.best_params,
                "tuning_val_scores": pipeline.tuning_val_scores,
                "timestamp": datetime.now().isoformat(),
            }, f, indent=2, default=str)

        # NEW: save feature importance scores alongside the selected-gene list
        if pipeline.feature_importances:
            with open(os.path.join(seed_output_dir, "feature_importances.json"), "w") as f:
                json.dump(pipeline.feature_importances, f, indent=2)
        if pipeline.anova_f_scores is not None:
            with open(os.path.join(seed_output_dir, "anova_f_scores.json"), "w") as f:
                json.dump(pipeline.anova_f_scores, f, indent=2)
        if pipeline.pca_explained_variance is not None:
            with open(os.path.join(seed_output_dir, "pca_explained_variance.json"), "w") as f:
                json.dump(pipeline.pca_explained_variance, f, indent=2)

        # Save test predictions for bootstrapping analysis.
        test_preds = pd.DataFrame({
            "SampleID": pipeline.test_df["SampleID"].values,
            "label": pipeline.test_df["label"].values,
        })
        for model_name, pred_df in pipeline.predictions.items():
            test_preds[f"{model_name}_prob"] = pred_df["prob_pos"].values
        test_preds.to_parquet(os.path.join(seed_output_dir, "predictions_test.parquet"))

        plot_learning_curves_sklearn(pipeline.learning_curves, seed_output_dir, method)
        success = True
        for marker in ["FAILED", "resource_metrics_partial.json"]:
            p = os.path.join(seed_output_dir, marker)
            if os.path.exists(p):
                os.remove(p)
    except MemoryError as e:
        logger.error(f"✗ sklearn OOM for method={method} seed={seed}: {e}")
        with open(os.path.join(seed_output_dir, "FAILED"), "w") as f:
            f.write(f"MemoryError: {e}")
    except Exception as e:
        logger.error(f"✗ sklearn failed for method={method} seed={seed}: {e}", exc_info=True)
        with open(os.path.join(seed_output_dir, "FAILED"), "w") as f:
            f.write(str(e))
    finally:
        gc.collect()
    return success


def run_single_seed_worker(method, seed, data_path, output_dir):
    t0 = time.time()
    method_output_dir = os.path.join(output_dir, method)
    seed_checkpoint = os.path.join(CHECKPOINT_DIR, method, f"seed_{seed}")
    os.makedirs(seed_checkpoint, exist_ok=True)
    seed_output_dir = os.path.join(method_output_dir, f"seed_{seed}")
    os.makedirs(seed_output_dir, exist_ok=True)

    split_meta = precompute_split_for_seed(data_path, seed)
    feature_meta = precompute_feature_selection(method, seed)
    num_genes = PCA_COMPONENTS if method == "pca" else NUM_SELECTED_GENES

    spark = None
    success = False
    try:
        spark = create_spark_session(f"{method}_seed{seed}")
        spark.sparkContext.setCheckpointDir(seed_checkpoint)

        pipeline = GenomicStackingPipeline(spark, feature_method=method,
                                           num_genes=num_genes, seed=seed)
        pipeline.load_cached_split(split_meta)
        pipeline.select_features(feature_meta)
        pipeline.tune_and_train_base_models()
        oof_df = pipeline.generate_oof_predictions(n_folds=N_FOLDS)
        pipeline.train_meta_learner(oof_df)
        pipeline.optimize_threshold(n_thresholds=21)
        pipeline.evaluate()
        if not SKIP_LEARNING_CURVES:
            pipeline.compute_learning_curves_spark(train_sizes=LEARNING_CURVE_TRAIN_SIZES)

        pipeline.collect_resource_metrics(split_meta)
        pipeline.resource_metrics["end_to_end_wall_sec"] = time.time() - t0

        save_results(pipeline, seed_output_dir)
        save_spark_test_predictions(pipeline, seed_output_dir)
        with open(os.path.join(seed_output_dir, "run_config.json"), "w") as f:
            json.dump(run_config_snapshot(), f, indent=2, default=str)
        with open(os.path.join(seed_output_dir, "resource_metrics.json"), "w") as f:
            json.dump(pipeline.resource_metrics, f, indent=2, default=str)
        with open(os.path.join(seed_output_dir, "learning_curves.json"), "w") as f:
            json.dump(pipeline.learning_curves, f, indent=2, default=str)

        create_visualizations(pipeline, seed_output_dir)
        plot_learning_curves_spark(pipeline.learning_curves, seed_output_dir, method)
        print_summary(pipeline)

        pipeline._cleanup_cached_dfs()
        success = True
        failed_marker = os.path.join(seed_output_dir, "FAILED")
        if os.path.exists(failed_marker):
            os.remove(failed_marker)
    except Exception as e:
        logger.error(f"✗ Pipeline failed: {e}", exc_info=True)
        with open(os.path.join(seed_output_dir, "FAILED"), "w") as f:
            f.write(str(e))
    finally:
        safe_stop_spark(spark)
        gc.collect()
    return success


# =============================================================================
# PRE-COMPUTATION FOR SPARK (split + feature selection)
# =============================================================================

def precompute_feature_selection(method: str, seed: int) -> Dict[str, Any]:
    if method == "rf":
        return {"method": "rf"}

    method_cache_dir = feature_cache_dir_for(method, seed)
    split_cache_dir = split_cache_dir_for_seed(seed)

    if method == "anova":
        genes_path = os.path.join(method_cache_dir, "selected_genes.json")
        if os.path.exists(genes_path):
            with open(genes_path) as f:
                selected_genes = json.load(f)
            logger.info(f"✓ Reusing cached ANOVA selection for seed={seed}")
            return {"method": "anova", "selected_genes": selected_genes}

        os.makedirs(method_cache_dir, exist_ok=True)
        spark = create_spark_session(f"prep_anova_seed{seed}")
        try:
            spark.sparkContext.setCheckpointDir(os.path.join(CHECKPOINT_DIR, f"prep_anova_seed{seed}"))
            train_df = spark.read.parquet(os.path.join(split_cache_dir, "train.parquet"))
            gene_cols = get_gene_columns(train_df)
            selected_genes = select_top_features_anova(train_df, gene_cols, NUM_SELECTED_GENES)
            with open(genes_path, "w") as f:
                json.dump(selected_genes, f, indent=2)
            return {"method": "anova", "selected_genes": selected_genes}
        finally:
            safe_stop_spark(spark)
            gc.collect()
            time.sleep(2)

    elif method == "hybrid":
        genes_path = os.path.join(method_cache_dir, "selected_genes.json")
        anova_filtered_path = os.path.join(method_cache_dir, "anova_filtered_genes.json")
        if os.path.exists(genes_path):
            with open(genes_path) as f:
                selected_genes = json.load(f)
            logger.info(f"✓ Reusing cached hybrid selection for seed={seed}")
            return {"method": "hybrid", "selected_genes": selected_genes}

        os.makedirs(method_cache_dir, exist_ok=True)
        spark = create_spark_session(f"prep_hybrid_seed{seed}")
        try:
            spark.sparkContext.setCheckpointDir(os.path.join(CHECKPOINT_DIR, f"prep_hybrid_seed{seed}"))
            train_df = spark.read.parquet(os.path.join(split_cache_dir, "train.parquet"))
            gene_cols = get_gene_columns(train_df)
            anova_keep_count = int(NUM_SELECTED_GENES * ANOVA_FILTER_FACTOR)
            anova_filtered_genes = select_top_features_anova(train_df, gene_cols, anova_keep_count)
            with open(anova_filtered_path, "w") as f:
                json.dump(anova_filtered_genes, f, indent=2)
            selected_genes = select_top_features_hybrid(train_df, gene_cols, NUM_SELECTED_GENES, seed)
            with open(genes_path, "w") as f:
                json.dump(selected_genes, f, indent=2)
            return {
                "method": "hybrid",
                "selected_genes": selected_genes,
                "anova_filtered_genes": anova_filtered_genes,
            }
        finally:
            safe_stop_spark(spark)
            gc.collect()
            time.sleep(2)

    elif method == "pca":
        model_path = os.path.join(method_cache_dir, "pca_model")
        gene_order_path = os.path.join(method_cache_dir, "gene_order.json")
        variance_filtered_path = os.path.join(method_cache_dir, "variance_filtered_genes.json")

        if os.path.exists(model_path) and os.path.exists(gene_order_path):
            with open(gene_order_path) as f:
                gene_order = json.load(f)
            filtered_genes = None
            if os.path.exists(variance_filtered_path):
                with open(variance_filtered_path) as f:
                    filtered_genes = json.load(f)
            logger.info(f"✓ Reusing cached PCA model for seed={seed}")
            return {"method": "pca", "gene_order": gene_order,
                    "pca_model_path": model_path,
                    "variance_filtered_genes": filtered_genes}

        os.makedirs(method_cache_dir, exist_ok=True)
        spark = create_spark_session(f"prep_pca_seed{seed}")
        try:
            spark.sparkContext.setCheckpointDir(os.path.join(CHECKPOINT_DIR, f"prep_pca_seed{seed}"))
            train_df = spark.read.parquet(os.path.join(split_cache_dir, "train.parquet"))
            gene_cols = get_gene_columns(train_df)
            max_features_for_pca = 2000
            pca_model = fit_pca_model(train_df, gene_cols, PCA_COMPONENTS, max_features_for_pca)
            pca_model.write().overwrite().save(model_path)
            with open(gene_order_path, "w") as f:
                json.dump(gene_cols, f, indent=2)

            var_exprs = [F.variance(F.col(c)).alias(c) for c in gene_cols]
            var_df = train_df.select(var_exprs).collect()[0]
            gene_var = {c: var_df[c] for c in gene_cols if var_df[c] is not None}
            sorted_genes = sorted(gene_var.items(), key=lambda x: x[1], reverse=True)
            filtered_genes = [g for g, _ in sorted_genes[:max_features_for_pca]]
            with open(variance_filtered_path, "w") as f:
                json.dump(filtered_genes, f, indent=2)
            return {"method": "pca", "gene_order": gene_cols,
                    "pca_model_path": model_path,
                    "variance_filtered_genes": filtered_genes}
        finally:
            safe_stop_spark(spark)
            gc.collect()
            time.sleep(2)
    else:
        raise ValueError(f"Unknown feature method: {method}")


# =============================================================================
# LEARNING CURVE PLOTS
# =============================================================================

def plot_learning_curves_spark(lc, out, method):
    _plot_lc_generic(lc, out, method, "Spark", "learning_curves_spark.png")


def plot_learning_curves_sklearn(lc, out, method):
    _plot_lc_generic(lc, out, method, "sklearn", "learning_curves_sklearn.png")


def _plot_lc_generic(lc, out, method, engine, filename):
    if not lc:
        return
    types = [m for m, d in lc.items() if d.get("n_samples")]
    if not types:
        return
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()
    for i, mt in enumerate(types[:4]):
        ax = axes[i]
        d = lc[mt]
        ax.plot(d["n_samples"], d["train_scores"], 'o-', color='#2E86AB', label='Train', linewidth=2)
        ax.plot(d["n_samples"], d["val_scores"], 'o-', color='#F18F01', label='Val', linewidth=2)
        ax.set_title(MODEL_LABELS.get(mt, mt).upper(), fontsize=12, fontweight='bold')
        ax.set_xlabel("Training Samples")
        ax.set_ylabel("ROC-AUC")
        ax.legend(loc='lower right')
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0, 1.05])
    for i in range(len(types), 4):
        axes[i].set_visible(False)
    plt.suptitle(f"Learning Curves - {FEATURE_METHOD_LABELS.get(method, method)} ({engine})",
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(out, filename), dpi=300, bbox_inches='tight')
    plt.close(fig)


def plot_aggregated_learning_curves(all_lc, out, method, engine):
    if not all_lc:
        return
    types = [m for m in all_lc if all_lc[m].get("train_scores")]
    if not types:
        return
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()
    for i, mt in enumerate(types[:4]):
        ax = axes[i]
        d = all_lc[mt]
        tr_lists = [s for s in d["train_scores"] if s]
        va_lists = [s for s in d["val_scores"] if s]
        if not tr_lists or not va_lists:
            continue
        ml = min(len(s) for s in tr_lists)
        tr = np.array([s[:ml] for s in tr_lists])
        va = np.array([s[:ml] for s in va_lists])
        x = d["n_samples"][:ml] if d.get("n_samples") else list(range(ml))
        ax.plot(x, tr.mean(0), 'o-', color='#2E86AB', label='Train')
        ax.fill_between(x, tr.mean(0)-tr.std(0), tr.mean(0)+tr.std(0), alpha=0.2, color='#2E86AB')
        ax.plot(x, va.mean(0), 'o-', color='#F18F01', label='Val')
        ax.fill_between(x, va.mean(0)-va.std(0), va.mean(0)+va.std(0), alpha=0.2, color='#F18F01')
        ax.set_title(MODEL_LABELS.get(mt, mt).upper(), fontsize=11, fontweight='bold')
        ax.set_xlabel("Training Samples")
        ax.set_ylabel("ROC-AUC")
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0, 1.05])
    for i in range(len(types), 4):
        axes[i].set_visible(False)
    plt.suptitle(f"Learning Curves - {FEATURE_METHOD_LABELS.get(method, method)} ({engine})",
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(out, 'learning_curves_aggregated.png'),
                dpi=300, bbox_inches='tight')
    plt.close(fig)


# =============================================================================
# ORCHESTRATOR
# =============================================================================

def run_all_seeds_for_method(method, seeds, data_path, output_dir, engines=("spark",)):
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    if "spark" in engines:
        for seed in seeds:
            precompute_split_for_seed(data_path, seed)
            precompute_feature_selection(method, seed)

    method_output_dir = os.path.join(output_dir, method)
    os.makedirs(method_output_dir, exist_ok=True)

    seed_wall_times = {"spark": {}, "sklearn": {}}
    for seed in seeds:
        for engine in engines:
            logger.info("\n" + "=" * 80)
            logger.info(f"LAUNCHING: engine={engine} method={method} seed={seed}")
            logger.info("=" * 80)

            t0 = time.time()
            cmd = [sys.executable, os.path.abspath(__file__),
                   "--feature-method", method, "--seed", str(seed), "--engine", engine,
                   "--data-path", data_path, "--output-dir", output_dir]
            result = subprocess.run(cmd)
            wall = time.time() - t0
            seed_wall_times[engine][seed] = wall

            if result.returncode != 0:
                logger.error(f"✗ {engine}/{method}/{seed} exited {result.returncode} ({wall:.1f}s)")
            else:
                logger.info(f"✓ {engine}/{method}/{seed} OK ({wall:.1f}s)")

    if "spark" in engines:
        compile_final_report(seeds, method_output_dir, seed_wall_times["spark"])

    if "sklearn" in engines:
        sm, sr, sl, failed = {}, {}, {}, []
        for seed in seeds:
            sd = os.path.join(method_output_dir, f"seed_{seed}", "engine_sklearn")
            mp = os.path.join(sd, "metrics.json")
            rp = os.path.join(sd, "resource_metrics.json")
            lp = os.path.join(sd, "learning_curves.json")
            if os.path.exists(os.path.join(sd, "FAILED")) or not os.path.exists(mp):
                failed.append(seed)
                continue
            with open(mp) as f: sm[seed] = json.load(f)
            if os.path.exists(rp):
                with open(rp) as f: sr[seed] = json.load(f)
            if os.path.exists(lp):
                with open(lp) as f: sl[seed] = json.load(f)
        if sm:
            compile_sklearn_final_report(seeds, method_output_dir, sm, sr, sl, failed,
                                          seed_wall_times["sklearn"])

    if "spark" in engines and "sklearn" in engines:
        compile_engine_comparison(method_output_dir, seeds, seed_wall_times)


# =============================================================================
# AGGREGATION (per-method)
# =============================================================================

def compile_sklearn_final_report(seeds, method_output_dir, sklearn_metrics, sklearn_resource,
                                  sklearn_lc, failed_seeds, seed_wall_times):
    all_metrics = defaultdict(list)
    all_resource = defaultdict(list)
    per_seed = {}
    all_lc_data = {}

    for seed in seeds:
        if seed in failed_seeds:
            continue
        m = sklearn_metrics.get(seed, {})
        r = sklearn_resource.get(seed, {})
        l = sklearn_lc.get(seed, {})
        per_seed[f"seed_{seed}"] = {
            "metrics": m, "resource": r, "learning_curves": l,
            "subprocess_wall_time_sec": seed_wall_times.get(seed),
        }
        for mn, mm in m.items():
            for k, v in mm.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    all_metrics[f"{mn}_{k}"].append(v)
        for k in ["total_training_time_sec", "total_diagnostic_time_sec", "total_wall_time_sec",
                  "end_to_end_wall_sec", "peak_python_driver_memory_mb", "peak_process_memory_mb",
                  "cpu_cores_available", "dataset_train_rows", "dataset_val_rows",
                  "dataset_test_rows", "dataset_total_genes", "dataset_selected_genes",
                  "dataset_size_bytes"]:
            if k in r and isinstance(r[k], (int, float)):
                all_resource[k].append(r[k])
        if seed in seed_wall_times:
            all_resource["subprocess_wall_time_sec"].append(seed_wall_times[seed])
        for mn, lc in l.items():
            if mn not in all_lc_data:
                all_lc_data[mn] = {"n_samples": lc.get("n_samples", []),
                                    "train_scores": [], "val_scores": []}
            if lc.get("train_scores"):
                all_lc_data[mn]["train_scores"].append(lc["train_scores"])
            if lc.get("val_scores"):
                all_lc_data[mn]["val_scores"].append(lc["val_scores"])

    if not per_seed:
        logger.error("No successful sklearn seeds.")
        return

    metric_df = pd.DataFrame([
        {"Metric": k, "Mean": np.mean(v), "Std": np.std(v),
         "Min": min(v), "Max": max(v), "N": len(v)} for k, v in all_metrics.items()
    ]).sort_values("Metric")
    resource_df = pd.DataFrame([
        {"Resource": k, "Mean": np.mean(v), "Std": np.std(v),
         "Min": min(v), "Max": max(v), "N": len(v)} for k, v in all_resource.items()
    ]).sort_values("Resource")

    agg_dir = os.path.join(method_output_dir, "aggregated_sklearn")
    os.makedirs(agg_dir, exist_ok=True)
    metric_df.to_csv(os.path.join(agg_dir, "aggregated_results_sklearn.csv"), index=False)
    resource_df.to_csv(os.path.join(agg_dir, "resource_summary_sklearn.csv"), index=False)

    method_name = os.path.basename(method_output_dir.rstrip("/"))
    final_report = {
        "engine": "sklearn", "feature_method": method_name,
        "n_seeds_requested": len(seeds), "n_seeds_succeeded": len(per_seed),
        "failed_seeds": failed_seeds, "per_seed": per_seed,
        "metric_summary": metric_df.to_dict(orient="records"),
        "resource_summary": resource_df.to_dict(orient="records"),
        "learning_curves_aggregated": all_lc_data,
        "generated_at": datetime.now().isoformat(),
    }
    with open(os.path.join(agg_dir, "final_report_sklearn.json"), "w") as f:
        json.dump(final_report, f, indent=2, default=str)

    plot_aggregated_learning_curves(all_lc_data, agg_dir, method_name, "sklearn")
    plot_aggregated_results(metric_df, agg_dir, method_name + " (sklearn)")

    # NEW: aggregated figures/tables per method (sklearn)
    _write_per_method_figures(method_output_dir, seeds, method_name, engine="sklearn",
                              agg_dir=agg_dir)


def compile_final_report(seeds, method_output_dir, seed_wall_times):
    all_metrics = defaultdict(list)
    all_resource = defaultdict(list)
    all_lc_data = {}
    per_seed = {}
    failed = []

    for seed in seeds:
        sd = os.path.join(method_output_dir, f"seed_{seed}")
        mp = os.path.join(sd, "metrics.json")
        rp = os.path.join(sd, "resource_metrics.json")
        cp = os.path.join(sd, "config.json")
        lp = os.path.join(sd, "learning_curves.json")

        if os.path.exists(os.path.join(sd, "FAILED")) or not os.path.exists(mp):
            failed.append(seed)
            continue
        with open(mp) as f: m = json.load(f)
        c = {}
        if os.path.exists(cp):
            with open(cp) as f: c = json.load(f)
        r = {}
        if os.path.exists(rp):
            with open(rp) as f: r = json.load(f)
        l = {}
        if os.path.exists(lp):
            with open(lp) as f: l = json.load(f)

        per_seed[f"seed_{seed}"] = {
            "metrics": m, "config": c, "resource": r, "learning_curves": l,
            "subprocess_wall_time_sec": seed_wall_times.get(seed),
        }
        for mn, mm in m.items():
            for k, v in mm.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    all_metrics[f"{mn}_{k}"].append(v)
        for k in ["total_training_time_sec", "total_diagnostic_time_sec", "total_wall_time_sec",
                  "end_to_end_wall_sec", "peak_python_driver_memory_mb",
                  "spark_cluster_memory_provisioned_gb", "spark_num_executors",
                  "cpu_cores_available", "spark_default_parallelism",
                  "dataset_train_rows", "dataset_val_rows", "dataset_test_rows",
                  "dataset_total_genes", "dataset_selected_genes", "dataset_size_bytes"]:
            if k in r and isinstance(r[k], (int, float)):
                all_resource[k].append(r[k])
        if seed in seed_wall_times:
            all_resource["subprocess_wall_time_sec"].append(seed_wall_times[seed])
        for mn, lc in l.items():
            if mn not in all_lc_data:
                all_lc_data[mn] = {"n_samples": lc.get("n_samples", []),
                                    "train_scores": [], "val_scores": []}
            if lc.get("train_scores"):
                all_lc_data[mn]["train_scores"].append(lc["train_scores"])
            if lc.get("val_scores"):
                all_lc_data[mn]["val_scores"].append(lc["val_scores"])

    if not per_seed:
        logger.error("No successful Spark seeds.")
        return

    metric_df = pd.DataFrame([
        {"Metric": k, "Mean": np.mean(v), "Std": np.std(v),
         "Min": min(v), "Max": max(v), "N": len(v)} for k, v in all_metrics.items()
    ]).sort_values("Metric")
    resource_df = pd.DataFrame([
        {"Resource": k, "Mean": np.mean(v), "Std": np.std(v),
         "Min": min(v), "Max": max(v), "N": len(v)} for k, v in all_resource.items()
    ]).sort_values("Resource")

    agg_dir = os.path.join(method_output_dir, "aggregated")
    os.makedirs(agg_dir, exist_ok=True)
    metric_df.to_csv(os.path.join(agg_dir, "aggregated_results.csv"), index=False)
    resource_df.to_csv(os.path.join(agg_dir, "resource_summary.csv"), index=False)

    method_name = os.path.basename(method_output_dir.rstrip("/"))
    final_report = {
        "feature_method": method_name,
        "n_seeds_requested": len(seeds), "n_seeds_succeeded": len(per_seed),
        "failed_seeds": failed, "per_seed": per_seed,
        "metric_summary": metric_df.to_dict(orient="records"),
        "resource_summary": resource_df.to_dict(orient="records"),
        "learning_curves_aggregated": all_lc_data,
        "generated_at": datetime.now().isoformat(),
    }
    with open(os.path.join(agg_dir, "final_report.json"), "w") as f:
        json.dump(final_report, f, indent=2, default=str)
    plot_aggregated_learning_curves(all_lc_data, agg_dir, method_name, "spark")
    plot_aggregated_results(metric_df, agg_dir, method_name)

    # Aggregated figures/tables per method (Spark)
    _write_per_method_figures(method_output_dir, seeds, method_name, engine="spark",
                              agg_dir=agg_dir)


def plot_aggregated_results(summary_df, output_dir, method_name=""):
    key_metrics = ['stacking_ensemble_ROC-AUC', 'stacking_ensemble_PR-AUC',
                   'stacking_ensemble_F1-score', 'stacking_ensemble_Accuracy']
    plot_df = summary_df[summary_df['Metric'].isin(key_metrics)]
    if len(plot_df) == 0:
        return
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(plot_df))
    bars = ax.bar(x, plot_df['Mean'], 0.6, yerr=plot_df['Std'], capsize=5,
                  color='#2E86AB', edgecolor='black')
    for bar, m, s in zip(bars, plot_df['Mean'], plot_df['Std']):
        ax.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 0.02,
                f'{m:.3f}±{s:.3f}', ha='center', va='bottom', fontsize=9)
    title = "Stacking Ensemble Performance (Mean ± SD)"
    if method_name:
        title += f" — {FEATURE_METHOD_LABELS.get(method_name, method_name)}"
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace('stacking_ensemble_', '') for m in plot_df['Metric']])
    ax.set_ylim([0, 1.1])
    ax.set_title(title, fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'aggregated_performance.png'),
                dpi=300, bbox_inches='tight')
    plt.close(fig)


# =============================================================================
# ENGINE COMPARISON
# =============================================================================

def _load_json_if_exists(path):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


def compile_engine_comparison(method_output_dir, seeds, seed_wall_times):
    rows = []
    for seed in seeds:
        seed_dir = os.path.join(method_output_dir, f"seed_{seed}")
        spark_res = _load_json_if_exists(os.path.join(seed_dir, "resource_metrics.json"))

        sk_dir = os.path.join(seed_dir, "engine_sklearn")
        sk_res = _load_json_if_exists(os.path.join(sk_dir, "resource_metrics.json"))
        sk_status = "completed"
        if sk_res is None:
            sk_res = _load_json_if_exists(os.path.join(sk_dir, "resource_metrics_partial.json"))
            sk_status = "OOM_or_crashed_partial" if sk_res else "failed_no_data"

        spark_ran = "spark" in seed_wall_times and seed in seed_wall_times["spark"]
        sk_ran = "sklearn" in seed_wall_times and seed in seed_wall_times["sklearn"]

        spark_wall = seed_wall_times["spark"].get(seed) if spark_ran else None
        if spark_wall is None and spark_res is not None:
            spark_wall = spark_res.get("end_to_end_wall_sec")

        sk_wall = seed_wall_times["sklearn"].get(seed) if sk_ran else None
        if sk_wall is None and sk_res is not None:
            sk_wall = sk_res.get("end_to_end_wall_sec")

        def _g(d, k):
            if d is None:
                return None
            v = d.get(k)
            return v if isinstance(v, (int, float)) else None

        rows.append({
            "seed": seed,
            "spark_status": "completed" if spark_res else ("not_run" if not spark_ran else "failed_no_data"),
            "spark_wall_sec": spark_wall,
            "spark_train_sec": _g(spark_res, "total_training_time_sec"),
            "spark_diag_sec": _g(spark_res, "total_diagnostic_time_sec"),
            "spark_python_rss_mb": _g(spark_res, "peak_python_driver_memory_mb"),
            "spark_jvm_used_mb": _g(spark_res, "spark_driver_jvm_used_mb"),
            "spark_cluster_gb": _g(spark_res, "spark_cluster_memory_provisioned_gb"),
            "spark_num_executors": _g(spark_res, "spark_num_executors"),
            "sklearn_status": sk_status if sk_ran else "not_run",
            "sklearn_wall_sec": sk_wall,
            "sklearn_train_sec": _g(sk_res, "total_training_time_sec"),
            "sklearn_diag_sec": _g(sk_res, "total_diagnostic_time_sec"),
            "sklearn_rss_mb": _g(sk_res, "peak_process_memory_mb") or _g(sk_res, "peak_python_driver_memory_mb"),
        })

    df = pd.DataFrame(rows)
    agg_dir = os.path.join(method_output_dir, "aggregated")
    os.makedirs(agg_dir, exist_ok=True)
    df.to_csv(os.path.join(agg_dir, "engine_comparison.csv"), index=False)

    print("\n" + "=" * 140)
    print(" " * 35 + "ENGINE COMPARISON — SPARK vs. SKLEARN")
    print("=" * 140)

    def _f(v, fmt="{:.1f}"):
        return fmt.format(v) if v is not None and not (isinstance(v, float) and np.isnan(v)) else "n/a"

    print(f"{'Seed':<6}"
          f"{'Spark wall':>12}{'Spark train':>12}{'Spark diag':>12}"
          f"{'Spark RSS':>12}{'Cluster(GB)':>14}"
          f"{'sk wall':>10}{'sk train':>10}{'sk diag':>10}{'sk RSS':>10}"
          f"{'sk status':>12}")
    print("-" * 140)
    for _, r in df.iterrows():
        cluster = f"{r['spark_cluster_gb']:.2f}" if pd.notna(r['spark_cluster_gb']) else "n/a"
        print(f"{int(r['seed']):<6}"
              f"{_f(r['spark_wall_sec']):>12}"
              f"{_f(r['spark_train_sec']):>12}"
              f"{_f(r['spark_diag_sec']):>12}"
              f"{_f(r['spark_python_rss_mb'], '{:.0f}'):>12}"
              f"{cluster:>14}"
              f"{_f(r['sklearn_wall_sec']):>10}"
              f"{_f(r['sklearn_train_sec']):>10}"
              f"{_f(r['sklearn_diag_sec']):>10}"
              f"{_f(r['sklearn_rss_mb'], '{:.0f}'):>10}"
              f"{r['sklearn_status']:>12}")
    print("-" * 140)
    both = df.dropna(subset=["spark_wall_sec", "sklearn_wall_sec"])
    if len(both) > 0:
        def _m(col, int_fmt=False):
            v = both[col].dropna()
            if len(v) == 0:
                return "n/a"
            return f"{v.mean():.0f} ± {v.std():.0f}" if int_fmt else f"{v.mean():.1f} ± {v.std():.1f}"
        cluster_vals = both["spark_cluster_gb"].dropna()
        cluster_str = f"{cluster_vals.mean():.2f}" if len(cluster_vals) else "n/a"
        print(f"{'MEAN':<6}"
              f"{_m('spark_wall_sec'):>12}"
              f"{_m('spark_train_sec'):>12}"
              f"{_m('spark_diag_sec'):>12}"
              f"{_m('spark_python_rss_mb', True):>12}"
              f"{cluster_str:>14}"
              f"{_m('sklearn_wall_sec'):>10}"
              f"{_m('sklearn_train_sec'):>10}"
              f"{_m('sklearn_diag_sec'):>10}"
              f"{_m('sklearn_rss_mb', True):>10}")
    print("=" * 140)

    plot_engine_comparison(df, agg_dir)
    logger.info(f"✓ Engine comparison saved to {agg_dir}")


def plot_engine_comparison(df, output_dir):
    plot_df = df.dropna(subset=["spark_wall_sec", "sklearn_wall_sec"]).copy()
    if len(plot_df) == 0:
        logger.warning("No complete data for engine comparison plots")
        return

    seeds = plot_df["seed"].astype(int).astype(str).tolist()
    x = np.arange(len(seeds))
    width = 0.38

    fig, ax = plt.subplots(figsize=(11, 6))
    spark_train = plot_df["spark_train_sec"].fillna(0).to_numpy()
    spark_diag = plot_df["spark_diag_sec"].fillna(0).to_numpy()
    sk_train = plot_df["sklearn_train_sec"].fillna(0).to_numpy()
    sk_diag = plot_df["sklearn_diag_sec"].fillna(0).to_numpy()

    ax.bar(x - width/2, spark_train, width, label="Spark — training", color="#2E86AB")
    ax.bar(x - width/2, spark_diag, width, bottom=spark_train,
           label="Spark — diagnostics", color="#2E86AB", alpha=0.55)
    ax.bar(x + width/2, sk_train, width, label="sklearn — training", color="#F18F01")
    ax.bar(x + width/2, sk_diag, width, bottom=sk_train,
           label="sklearn — diagnostics", color="#F18F01", alpha=0.55)

    for i, row in enumerate(plot_df.itertuples()):
        sp_tot = (row.spark_train_sec or 0) + (row.spark_diag_sec or 0)
        sk_tot = (row.sklearn_train_sec or 0) + (row.sklearn_diag_sec or 0)
        if row.spark_wall_sec is not None:
            ax.text(x[i] - width/2, sp_tot, f"{row.spark_wall_sec:.0f}s\n(wall)",
                    ha="center", va="bottom", fontsize=8, color="#2E86AB")
        if row.sklearn_wall_sec is not None:
            ax.text(x[i] + width/2, sk_tot, f"{row.sklearn_wall_sec:.0f}s\n(wall)",
                    ha="center", va="bottom", fontsize=8, color="#F18F01")

    ax.set_xticks(x)
    ax.set_xticklabels(seeds)
    ax.set_xlabel("Seed")
    ax.set_ylabel("Time (seconds)")
    ax.set_title("Figure 1 — Wall-Clock Execution Time: Spark vs. sklearn",
                 fontsize=13, fontweight="bold")
    ax.grid(True, alpha=0.3, axis="y")
    ax.legend(loc="upper right", fontsize=9, ncol=2)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig1_engine_wall_time.png"),
                dpi=300, bbox_inches="tight")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 6))
    spark_rss = plot_df["spark_python_rss_mb"].to_numpy(dtype=float)
    sk_rss = plot_df["sklearn_rss_mb"].to_numpy(dtype=float)

    ax.bar(x - width/2, spark_rss, width,
           label="Spark — Python driver RSS (measured)", color="#2E86AB")
    ax.bar(x + width/2, sk_rss, width,
           label="sklearn — whole process RSS (measured)", color="#F18F01")

    cluster_vals = (plot_df["spark_cluster_gb"].to_numpy(dtype=float)
                    if "spark_cluster_gb" in plot_df.columns else np.array([]))
    for i in range(len(seeds)):
        if i < len(cluster_vals) and not np.isnan(cluster_vals[i]) and cluster_vals[i] > 0:
            cm_mb = cluster_vals[i] * 1024
            ax.hlines(cm_mb, x[i] - width/2 - 0.18, x[i] - width/2 + 0.18,
                      colors="black", linestyles="--", linewidth=1.4)
            ax.text(x[i] - width/2 + 0.18, cm_mb,
                    f" {cluster_vals[i]:.0f} GB\n (provisioned)",
                    ha="left", va="center", fontsize=7, color="black")

    for i in range(len(seeds)):
        if not np.isnan(spark_rss[i]):
            ax.text(x[i] - width/2, spark_rss[i], f"{spark_rss[i]:.0f}",
                    ha="center", va="bottom", fontsize=8, color="#2E86AB")
        if not np.isnan(sk_rss[i]):
            ax.text(x[i] + width/2, sk_rss[i], f"{sk_rss[i]:.0f}",
                    ha="center", va="bottom", fontsize=8, color="#F18F01")

    ax.set_xticks(x)
    ax.set_xticklabels(seeds)
    ax.set_xlabel("Seed")
    ax.set_ylabel("Memory (MB)")
    ax.set_title("Figure 2 — Memory: measured Python RSS vs. Spark provisioned cluster memory",
                 fontsize=13, fontweight="bold")
    ax.grid(True, alpha=0.3, axis="y")
    ax.legend(loc="upper right", fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "fig2_engine_memory.png"),
                dpi=300, bbox_inches="tight")
    plt.close(fig)


# =============================================================================
# CROSS-METHOD COMPARISON + NEW AGGREGATED FIGURES/TABLES
# =============================================================================

def discover_seed_dirs(method_output_dir):
    """Return sorted seed integers under a method directory.

    Accepts both the Spark layout (seed_<N>/metrics.json) and the sklearn layout
    (seed_<N>/engine_sklearn/metrics.json)."""
    if not os.path.isdir(method_output_dir):
        return []
    seeds = []
    for name in os.listdir(method_output_dir):
        if not name.startswith("seed_"):
            continue
        suffix = name[len("seed_"):]
        if not suffix.lstrip("-").isdigit():
            continue
        sd = os.path.join(method_output_dir, name)
        has_spark = (os.path.exists(os.path.join(sd, "metrics.json"))
                     or os.path.exists(os.path.join(sd, "FAILED")))
        has_sklearn = (os.path.exists(os.path.join(sd, "engine_sklearn", "metrics.json"))
                       or os.path.exists(os.path.join(sd, "engine_sklearn", "FAILED")))
        if has_spark or has_sklearn:
            seeds.append(int(suffix))
    return sorted(seeds)


def discover_methods(output_dir):
    return [m for m in FEATURE_METHODS if discover_seed_dirs(os.path.join(output_dir, m))]


def _per_seed_metric_array(report, model_name, metric_name, seeds):
    vals = []
    for seed in seeds:
        e = report.get("per_seed", {}).get(f"seed_{seed}")
        if e is None:
            vals.append(np.nan)
            continue
        v = e.get("metrics", {}).get(model_name, {}).get(metric_name)
        vals.append(v if v is not None else np.nan)
    return vals


def _paired_significance(a, b):
    a = np.array(a, dtype=float); b = np.array(b, dtype=float)
    m = ~(np.isnan(a) | np.isnan(b))
    a, b = a[m], b[m]
    r = {"n_paired": int(len(a)), "mean_diff": None, "ttest_p": None,
         "wilcoxon_p": None, "cohens_d": None, "note": None}
    if len(a) < 2:
        r["note"] = "<2 paired seeds"
        return r
    r["mean_diff"] = float(np.mean(a - b))
    try:
        diff = a - b
        sd = np.std(diff, ddof=1) if len(diff) > 1 else 0.0
        r["cohens_d"] = float(np.mean(diff) / sd) if sd > 0 else None
    except Exception:
        pass
    try:
        _, tp = scipy_stats.ttest_rel(a, b)
        r["ttest_p"] = float(tp)
    except Exception as e:
        r["note"] = f"t-test failed: {e}"
    if len(a) >= 5 and not np.all(a == b):
        try:
            _, wp = scipy_stats.wilcoxon(a, b)
            r["wilcoxon_p"] = float(wp)
        except Exception as e:
            r["note"] = ((r["note"] or "") + f" wilcoxon failed: {e}").strip()
    return r


def _holm_correct(pvals_by_key):
    """Holm-Bonferroni correction across a dict {key: p_value}."""
    items = [(k, v) for k, v in pvals_by_key.items() if v is not None]
    items.sort(key=lambda kv: kv[1])
    m = len(items)
    corrected = {}
    prev = 0.0
    for i, (k, p) in enumerate(items):
        adj = min(1.0, max(prev, (m - i) * p))
        corrected[k] = adj
        prev = adj
    return corrected


def _friedman_test(reports_by_method, metric, seeds):
    """Friedman test across all methods on the given metric."""
    arrays = []
    for method, rep in reports_by_method.items():
        arrays.append(_per_seed_metric_array(rep, "stacking_ensemble", metric, seeds))
    a = np.array(arrays, dtype=float)  # shape: (methods, seeds)
    a = a[:, ~np.isnan(a).any(axis=0)]
    if a.shape[1] < 3 or a.shape[0] < 2:
        return None
    try:
        stat, p = scipy_stats.friedmanchisquare(*[row for row in a])
        return {"statistic": float(stat), "p_value": float(p), "n_seeds": int(a.shape[1])}
    except Exception as e:
        return {"error": str(e)}


def compile_method_comparison(output_dir, methods, seeds=None):
    seeds = seeds or RANDOM_SEEDS
    rows, reports = [], {}
    for m in methods:
        method_dir = os.path.join(output_dir, m)
        # Try every plausible location for an aggregated report.
        candidates = [
            os.path.join(method_dir, "aggregated", "final_report.json"),           # spark
            os.path.join(method_dir, "aggregated", "final_report_sklearn.json"),   # spark+sk
            os.path.join(method_dir, "aggregated_sklearn", "final_report_sklearn.json"),  # sklearn
        ]
        rp = next((p for p in candidates if os.path.exists(p)), None)
        if rp is None:
            logger.warning(f"[{m}] no aggregated report found in any of: "
                           f"{[os.path.relpath(p, output_dir) for p in candidates]} — skipping")
            continue
        with open(rp) as f:
            rep = json.load(f)
        reports[m] = rep
        ms = {r["Metric"]: r for r in rep["metric_summary"]}
        row = {"Method": FEATURE_METHOD_LABELS.get(m, m), "method_key": m,
               "n_seeds": rep["n_seeds_succeeded"]}
        for metric in ["ROC-AUC", "PR-AUC", "F1-score", "Accuracy",
                       "Sensitivity", "Specificity", "Precision"]:
            k = f"stacking_ensemble_{metric}"
            if k in ms:
                row[f"{metric}_mean"] = ms[k]["Mean"]
                row[f"{metric}_std"] = ms[k]["Std"]
        rows.append(row)

    if not rows:
        logger.error("No per-method reports.")
        return

    df = pd.DataFrame(rows)

    # ---- Pairwise significance tests (RF reference) + Holm correction ----
    sig = {}
    pvals_to_correct = {}
    if "rf" in reports:
        for other in ["anova", "pca", "hybrid"]:
            if other not in reports:
                continue
            key = f"rf_vs_{other}"
            sig[key] = {}
            for metric in ["ROC-AUC", "F1-score", "PR-AUC"]:
                a = _per_seed_metric_array(reports["rf"], "stacking_ensemble", metric, seeds)
                b = _per_seed_metric_array(reports[other], "stacking_ensemble", metric, seeds)
                res = _paired_significance(a, b)
                sig[key][metric] = res
                if res["ttest_p"] is not None:
                    pvals_to_correct[f"{key}::{metric}::t"] = res["ttest_p"]
                if res["wilcoxon_p"] is not None:
                    pvals_to_correct[f"{key}::{metric}::w"] = res["wilcoxon_p"]

    holm = _holm_correct(pvals_to_correct)
    for key, md in sig.items():
        for metric, res in md.items():
            res["ttest_p_holm"] = holm.get(f"{key}::{metric}::t")
            res["wilcoxon_p_holm"] = holm.get(f"{key}::{metric}::w")

    # ---- Friedman test across all methods ----
    friedman = {}
    for metric in ["ROC-AUC", "F1-score", "PR-AUC", "Accuracy"]:
        friedman[metric] = _friedman_test(reports, metric, seeds)

    agg = os.path.join(output_dir, "aggregated")
    os.makedirs(agg, exist_ok=True)
    df.to_csv(os.path.join(agg, "method_comparison.csv"), index=False)
    with open(os.path.join(agg, "method_comparison.json"), "w") as f:
        json.dump({"methods_compared": methods,
                   "comparison_table": df.to_dict(orient="records"),
                   "significance_tests": sig,
                   "holm_corrected": holm,
                   "friedman_tests": friedman,
                   "per_method_reports": reports,
                   "generated_at": datetime.now().isoformat()},
                  f, indent=2, default=str)

    # stdout
    print("\n" + "=" * 100)
    print(" " * 30 + "CROSS-METHOD COMPARISON")
    print("=" * 100)
    print(f"{'Method':<28} {'n':>3} {'ROC-AUC':>16} {'PR-AUC':>16} {'F1':>16} {'Accuracy':>16}")
    print("-" * 100)
    for _, r in df.iterrows():
        print(f"{r['Method']:<28} {int(r['n_seeds']):>3} "
              f"{r.get('ROC-AUC_mean', np.nan):>8.4f}±{r.get('ROC-AUC_std', np.nan):<6.4f} "
              f"{r.get('PR-AUC_mean', np.nan):>8.4f}±{r.get('PR-AUC_std', np.nan):<6.4f} "
              f"{r.get('F1-score_mean', np.nan):>8.4f}±{r.get('F1-score_std', np.nan):<6.4f} "
              f"{r.get('Accuracy_mean', np.nan):>8.4f}±{r.get('Accuracy_std', np.nan):<6.4f}")
    print("=" * 100)

    if sig:
        print("\n▶ SIGNIFICANCE (paired by seed; RF reference)")
        print("-" * 100)
        for k, md in sig.items():
            print(f"  {k}:")
            for metric, r in md.items():
                tp = f"{r['ttest_p']:.4f}" if r["ttest_p"] is not None else "n/a"
                tph = f"{r['ttest_p_holm']:.4f}" if r["ttest_p_holm"] is not None else "n/a"
                wp = f"{r['wilcoxon_p']:.4f}" if r["wilcoxon_p"] is not None else "n/a"
                d = f"{r['cohens_d']:+.3f}" if r["cohens_d"] is not None else "n/a"
                md_ = f"{r['mean_diff']:+.4f}" if r["mean_diff"] is not None else "n/a"
                print(f"    {metric:<10} diff={md_:>10}  d={d:>7}  t_p={tp:>8}  "
                      f"t_p(holm)={tph:>8}  w_p={wp:>8}  (n={r['n_paired']})")

    print("\n▶ FRIEDMAN TEST (across all methods)")
    print("-" * 100)
    for metric, res in friedman.items():
        if res is None:
            print(f"  {metric:<10}: not enough data")
        elif "error" in res:
            print(f"  {metric:<10}: {res['error']}")
        else:
            print(f"  {metric:<10}: chi2={res['statistic']:.4f}  p={res['p_value']:.4f}  "
                  f"(n_seeds={res['n_seeds']})")

    plot_method_comparison(df, agg)
    plot_significance_figure(sig, agg)


def plot_method_comparison(df, output_dir):
    metrics = ["ROC-AUC", "PR-AUC", "F1-score", "Accuracy"]
    avail = [m for m in metrics if f"{m}_mean" in df.columns]
    if not avail:
        return
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(df))
    w = 0.8 / len(avail)
    for i, metric in enumerate(avail):
        off = (i - len(avail)/2 + 0.5) * w
        ax.bar(x + off, df[f"{metric}_mean"], w, yerr=df[f"{metric}_std"],
               capsize=3, label=metric)
    ax.set_xticks(x)
    ax.set_xticklabels(df['Method'], rotation=15, ha='right')
    ax.legend()
    ax.set_ylim([0, 1.1])
    ax.set_title("Stacking Ensemble Performance by Feature Selection Method (Mean ± SD)",
                 fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'method_comparison.png'),
                dpi=300, bbox_inches='tight')
    plt.close(fig)


def plot_significance_figure(sig, output_dir):
    """Bar chart of mean_diff for RF vs. {anova, pca, hybrid} with sig annotations."""
    if not sig:
        return
    metrics = ["ROC-AUC", "F1-score", "PR-AUC"]
    comparisons = list(sig.keys())
    fig, axes = plt.subplots(1, len(metrics), figsize=(5*len(metrics), 5))
    axes = np.atleast_1d(axes)
    for ax, metric in zip(axes, metrics):
        diffs, labels, stars = [], [], []
        for cmp_key in comparisons:
            r = sig[cmp_key].get(metric, {})
            if r.get("mean_diff") is None:
                continue
            diffs.append(r["mean_diff"])
            labels.append(cmp_key.replace("rf_vs_", ""))
            p = r.get("ttest_p_holm") or r.get("ttest_p")
            if p is None:
                stars.append("")
            elif p < 0.001:
                stars.append("***")
            elif p < 0.01:
                stars.append("**")
            elif p < 0.05:
                stars.append("*")
            else:
                stars.append("n.s.")
        if not diffs:
            ax.set_visible(False)
            continue
        bars = ax.bar(labels, diffs, color=["#2E86AB" if d > 0 else "#C73E1D" for d in diffs])
        for bar, st, d in zip(bars, stars, diffs):
            ax.text(bar.get_x() + bar.get_width()/2., bar.get_height(),
                    f"{d:+.4f}\n{st}", ha="center",
                    va="bottom" if d >= 0 else "top", fontsize=9)
        ax.axhline(0, color="black", linewidth=1)
        ax.set_ylabel("Mean difference (RF − other)")
        ax.set_title(metric, fontweight="bold")
        ax.grid(True, alpha=0.3, axis="y")
    plt.suptitle("RF vs. other methods — paired-difference with Holm-corrected significance",
                 fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "significance.png"),
                dpi=300, bbox_inches="tight")
    plt.close(fig)

# =============================================================================
# UNIFIED "value ± sd" TABLES + PAIRWISE TESTS (for paper)
# =============================================================================

ALL_REPORT_METRICS = [
    "ROC-AUC", "PR-AUC", "Accuracy", "Balanced Accuracy",
    "F1-score", "Sensitivity", "Specificity",
]


def _fmt_mean_sd(vals, digits=4):
    """Format a list of numeric values as 'mean ± sd'. NaN-safe."""
    v = np.asarray([x for x in vals if x is not None and not (isinstance(x, float) and np.isnan(x))],
                   dtype=float)
    if len(v) == 0:
        return "n/a"
    if len(v) == 1:
        return f"{v[0]:.{digits}f} ± 0.0000"
    return f"{v.mean():.{digits}f} ± {v.std(ddof=1):.{digits}f}"


def _metric_array_from_report(rep, model_name, metric_name, seeds):
    """Per-seed metric values pulled from a final_report{,_sklearn}.json."""
    out = []
    for s in seeds:
        e = rep.get("per_seed", {}).get(f"seed_{s}")
        if e is None:
            out.append(None)
            continue
        v = e.get("metrics", {}).get(model_name, {}).get(metric_name)
        out.append(v)
    return out


# -----------------------------------------------------------------------------
# TABLE 1: Cross-method comparison (one row per feature-selection method)
# -----------------------------------------------------------------------------

def build_method_comparison_table(output_dir, methods, seeds):
    """Return (df_mean_sd, df_per_seed, df_raw) for the cross-method table."""
    # Discover each method's aggregated report (same path logic as compile_method_comparison)
    reports = {}
    for m in methods:
        method_dir = os.path.join(output_dir, m)
        candidates = [
            os.path.join(method_dir, "aggregated", "final_report.json"),
            os.path.join(method_dir, "aggregated", "final_report_sklearn.json"),
            os.path.join(method_dir, "aggregated_sklearn", "final_report_sklearn.json"),
        ]
        rp = next((p for p in candidates if os.path.exists(p)), None)
        if rp is None:
            logger.warning(f"[{m}] no aggregated report found for method table")
            continue
        with open(rp) as f:
            reports[m] = json.load(f)
    if not reports:
        return None, None, None

    # Per-seed raw values: {method: {metric: [per-seed...]}}
    per_seed_vals = {}
    for m, rep in reports.items():
        per_seed_vals[m] = {}
        for metric in ALL_REPORT_METRICS:
            per_seed_vals[m][metric] = _metric_array_from_report(
                rep, "stacking_ensemble", metric, seeds)

    # Mean ± SD table
    rows_ms = []
    for m in reports:
        row = {"Method": FEATURE_METHOD_LABELS.get(m, m),
               "method_key": m,
               "n_seeds": reports[m]["n_seeds_succeeded"]}
        for metric in ALL_REPORT_METRICS:
            row[metric] = _fmt_mean_sd(per_seed_vals[m][metric])
        rows_ms.append(row)
    df_ms = pd.DataFrame(rows_ms)

    # Per-seed table (wide format: one row per seed, one column per method×metric)
    per_seed_rows = []
    for s in seeds:
        row = {"seed": s}
        for m, rep in reports.items():
            entry = rep.get("per_seed", {}).get(f"seed_{s}")
            if entry is None:
                continue
            for metric in ALL_REPORT_METRICS:
                v = entry.get("metrics", {}).get("stacking_ensemble", {}).get(metric)
                row[f"{m}::{metric}"] = v
        per_seed_rows.append(row)
    df_per_seed = pd.DataFrame(per_seed_rows)

    # Raw long table for downstream processing
    raw_rows = []
    for m in reports:
        for i, s in enumerate(seeds):
            for metric in ALL_REPORT_METRICS:
                v = per_seed_vals[m][metric][i] if i < len(per_seed_vals[m][metric]) else None
                raw_rows.append({"method": m, "seed": s, "metric": metric, "value": v})
    df_raw = pd.DataFrame(raw_rows)
    return df_ms, df_per_seed, df_raw


# -----------------------------------------------------------------------------
# TABLE 2: Stacking vs. baselines — per method (one row per model, per method)
# -----------------------------------------------------------------------------

def build_model_comparison_table(output_dir, method, seeds):
    """Return (df_mean_sd, df_per_seed, df_raw) for one method, one row per model."""
    method_dir = os.path.join(output_dir, method)
    candidates = [
        os.path.join(method_dir, "aggregated", "final_report.json"),
        os.path.join(method_dir, "aggregated", "final_report_sklearn.json"),
        os.path.join(method_dir, "aggregated_sklearn", "final_report_sklearn.json"),
    ]
    rp = next((p for p in candidates if os.path.exists(p)), None)
    if rp is None:
        logger.warning(f"[{method}] no aggregated report for model table")
        return None, None, None
    with open(rp) as f:
        rep = json.load(f)

    model_names = ["logistic_regression", "random_forest",
                   "gradient_boosting", "stacking_ensemble"]
    per_seed_vals = {mn: {} for mn in model_names}
    for mn in model_names:
        for metric in ALL_REPORT_METRICS:
            per_seed_vals[mn][metric] = _metric_array_from_report(rep, mn, metric, seeds)

    rows_ms = []
    for mn in model_names:
        row = {"Model": MODEL_LABELS.get(mn, mn), "model_key": mn,
               "feature_method": method}
        for metric in ALL_REPORT_METRICS:
            row[metric] = _fmt_mean_sd(per_seed_vals[mn][metric])
        rows_ms.append(row)
    df_ms = pd.DataFrame(rows_ms)

    per_seed_rows = []
    for s in seeds:
        row = {"seed": s}
        entry = rep.get("per_seed", {}).get(f"seed_{s}")
        if entry is None:
            continue
        for mn in model_names:
            for metric in ALL_REPORT_METRICS:
                row[f"{mn}::{metric}"] = entry.get("metrics", {}).get(mn, {}).get(metric)
        per_seed_rows.append(row)
    df_per_seed = pd.DataFrame(per_seed_rows)

    raw_rows = []
    for mn in model_names:
        for i, s in enumerate(seeds):
            for metric in ALL_REPORT_METRICS:
                v = per_seed_vals[mn][metric][i] if i < len(per_seed_vals[mn][metric]) else None
                raw_rows.append({"model": mn, "seed": s, "metric": metric, "value": v})
    df_raw = pd.DataFrame(raw_rows)
    return df_ms, df_per_seed, df_raw


# -----------------------------------------------------------------------------
# Pairwise significance tests (generic: works for any two dicts of per-seed arrays)
# -----------------------------------------------------------------------------

def _pairwise_tests_matrix(per_seed_arrays_by_label, seeds, metrics=ALL_REPORT_METRICS):
    """Return dict: {metric: {(label_a,label_b): test_result_dict}}.

    per_seed_arrays_by_label: {label: {metric: [per-seed values]}}
    """
    labels = list(per_seed_arrays_by_label.keys())
    out = {}
    for metric in metrics:
        out[metric] = {}
        # Build raw-p-value table for Holm correction across all pairs
        raw_pvals = {}
        for i in range(len(labels)):
            for j in range(i + 1, len(labels)):
                a_label, b_label = labels[i], labels[j]
                a = np.array(per_seed_arrays_by_label[a_label][metric], dtype=float)
                b = np.array(per_seed_arrays_by_label[b_label][metric], dtype=float)
                m = ~(np.isnan(a) | np.isnan(b))
                a, b = a[m], b[m]
                key = (a_label, b_label)
                res = {"n_paired": int(len(a)), "mean_a": None, "mean_b": None,
                       "mean_diff": None, "std_diff": None,
                       "ttest_t": None, "ttest_p": None,
                       "wilcoxon_w": None, "wilcoxon_p": None,
                       "cohens_d": None,
                       "ci95_low": None, "ci95_high": None,
                       "note": None}
                if len(a) < 2:
                    res["note"] = "<2 paired seeds"
                    out[metric][key] = res
                    continue
                diff = a - b
                res["mean_a"] = float(np.mean(a))
                res["mean_b"] = float(np.mean(b))
                res["mean_diff"] = float(np.mean(diff))
                sd_diff = float(np.std(diff, ddof=1))
                res["std_diff"] = sd_diff
                # 95% CI for the mean difference
                n = len(diff)
                try:
                    se = sd_diff / np.sqrt(n)
                    tcrit = scipy_stats.t.ppf(0.975, df=n - 1)
                    res["ci95_low"] = float(np.mean(diff) - tcrit * se)
                    res["ci95_high"] = float(np.mean(diff) + tcrit * se)
                except Exception:
                    pass
                if sd_diff > 0:
                    res["cohens_d"] = float(np.mean(diff) / sd_diff)
                try:
                    tstat, tp = scipy_stats.ttest_rel(a, b)
                    res["ttest_t"] = float(tstat)
                    res["ttest_p"] = float(tp)
                    raw_pvals[(key, "t")] = float(tp)
                except Exception as e:
                    res["note"] = f"t-test failed: {e}"
                if len(a) >= 5 and not np.all(a == b):
                    try:
                        wstat, wp = scipy_stats.wilcoxon(a, b)
                        res["wilcoxon_w"] = float(wstat)
                        res["wilcoxon_p"] = float(wp)
                        raw_pvals[(key, "w")] = float(wp)
                    except Exception as e:
                        res["note"] = ((res["note"] or "") + f"; wilcoxon failed: {e}").strip()
                out[metric][key] = res

        # Holm correction across all pairs (same metric)
        holm_t = _holm_correct({f"{k[0][0]}__{k[0][1]}__t": v
                                for k, v in [(k2, v2) for (k2, kind), v2 in raw_pvals.items()
                                            if kind == "t"]})
        holm_w = _holm_correct({f"{k[0][0]}__{k[0][1]}__w": v
                                for k, v in [(k2, v2) for (k2, kind), v2 in raw_pvals.items()
                                            if kind == "w"]})
        for (pair, res) in out[metric].items():
            a, b = pair
            res["ttest_p_holm"] = holm_t.get(f"{a}__{b}__t")
            res["wilcoxon_p_holm"] = holm_w.get(f"{a}__{b}__w")
    return out


def _significance_stars(p):
    if p is None:
        return "n/a"
    if p < 0.001: return "***"
    if p < 0.01:  return "**"
    if p < 0.05:  return "*"
    return "n.s."


# -----------------------------------------------------------------------------
# Writers: produce CSV / markdown / LaTeX / JSON for the tables
# -----------------------------------------------------------------------------

def _df_to_markdown(df, path):
    try:
        with open(path, "w") as f:
            f.write(df.to_markdown(index=False))
    except Exception:
        # Fallback: pipe-separated
        with open(path, "w") as f:
            f.write("| " + " | ".join(df.columns) + " |\n")
            f.write("|" + "|".join(["---"] * len(df.columns)) + "|\n")
            for _, r in df.iterrows():
                f.write("| " + " | ".join(str(x) for x in r.tolist()) + " |\n")


def _df_to_latex(df, path, caption="", label=""):
    cols = list(df.columns)
    lines = [r"\begin{table}[htbp]", r"\centering", r"\small",
             r"\begin{tabular}{l" + "c" * (len(cols) - 1) + "}", r"\hline",
             " & ".join(cols) + r" \\", r"\hline"]
    for _, r in df.iterrows():
        lines.append(" & ".join(str(x) for x in r.tolist()) + r" \\")
    lines += [r"\hline", r"\end{tabular}"]
    if caption:
        lines.append(r"\caption{" + caption + "}")
    if label:
        lines.append(r"\label{" + label + "}")
    lines.append(r"\end{table}")
    with open(path, "w") as f:
        f.write("\n".join(lines))


def write_method_comparison_paper_tables(output_dir, methods, seeds):
    """Cross-method table: one row per method, all 7 metrics, mean ± SD."""
    df_ms, df_per_seed, df_raw = build_method_comparison_table(output_dir, methods, seeds)
    if df_ms is None:
        logger.warning("method_comparison_paper: no data")
        return None

    agg = os.path.join(output_dir, "aggregated")
    os.makedirs(agg, exist_ok=True)
    df_ms.to_csv(os.path.join(agg, "table_method_comparison_mean_sd.csv"), index=False)
    df_per_seed.to_csv(os.path.join(agg, "table_method_comparison_per_seed.csv"), index=False)
    df_raw.to_csv(os.path.join(agg, "table_method_comparison_raw.csv"), index=False)
    _df_to_markdown(df_ms, os.path.join(agg, "table_method_comparison.md"))
    _df_to_latex(df_ms, os.path.join(agg, "table_method_comparison.tex"),
                 caption="Cross-method comparison of the stacking ensemble "
                         "(mean $\\pm$ SD across seeds).",
                 label="tab:method_comparison")

    # Pairwise tests across methods for every metric
    per_seed_by_label = {}
    for m in methods:
        rp = None
        for c in [os.path.join(output_dir, m, "aggregated", "final_report.json"),
                  os.path.join(output_dir, m, "aggregated", "final_report_sklearn.json"),
                  os.path.join(output_dir, m, "aggregated_sklearn", "final_report_sklearn.json")]:
            if os.path.exists(c):
                rp = c
                break
        if rp is None:
            continue
        with open(rp) as f:
            rep = json.load(f)
        per_seed_by_label[m] = {
            metric: _metric_array_from_report(rep, "stacking_ensemble", metric, seeds)
            for metric in ALL_REPORT_METRICS
        }
    pairwise = _pairwise_tests_matrix(per_seed_by_label, seeds)

    # Flatten pairwise to a long CSV
    flat_rows = []
    for metric, d in pairwise.items():
        for (a, b), res in d.items():
            flat_rows.append({
                "metric": metric, "group_a": a, "group_b": b,
                "n_paired": res.get("n_paired"),
                "mean_a": res.get("mean_a"), "mean_b": res.get("mean_b"),
                "mean_diff": res.get("mean_diff"), "std_diff": res.get("std_diff"),
                "ci95_low": res.get("ci95_low"), "ci95_high": res.get("ci95_high"),
                "cohens_d": res.get("cohens_d"),
                "ttest_t": res.get("ttest_t"), "ttest_p": res.get("ttest_p"),
                "ttest_p_holm": res.get("ttest_p_holm"),
                "wilcoxon_w": res.get("wilcoxon_w"), "wilcoxon_p": res.get("wilcoxon_p"),
                "wilcoxon_p_holm": res.get("wilcoxon_p_holm"),
                "significance": _significance_stars(res.get("ttest_p_holm")),
            })
    df_pairs = pd.DataFrame(flat_rows)
    df_pairs.to_csv(os.path.join(agg, "table_method_pairwise_tests.csv"), index=False)
    with open(os.path.join(agg, "table_method_pairwise_tests.json"), "w") as f:
        json.dump({metric: {f"{a} vs {b}": res for (a, b), res in d.items()}
                   for metric, d in pairwise.items()}, f, indent=2, default=str)

    # Human-readable summary table
    print("\n" + "=" * 130)
    print("TABLE 1 — CROSS-METHOD COMPARISON (STACKING ENSEMBLE) — mean ± SD across seeds")
    print("=" * 130)
    print(f"{'Method':<28} {'n':>3}", end="")
    for m in ALL_REPORT_METRICS:
        print(f" {m:>20}", end="")
    print()
    print("-" * 130)
    for _, r in df_ms.iterrows():
        print(f"{r['Method']:<28} {int(r['n_seeds']):>3}", end="")
        for m in ALL_REPORT_METRICS:
            print(f" {r[m]:>20}", end="")
        print()
    print("=" * 130)

    print("\nTABLE 1b — PAIRWISE TESTS (method vs method, Holm-corrected; * p<.05, ** p<.01, *** p<.001)")
    print("-" * 130)
    for metric in ALL_REPORT_METRICS:
        any_printed = False
        for (a, b), res in pairwise[metric].items():
            if res.get("ttest_p") is None:
                continue
            if not any_printed:
                print(f"\n  [{metric}]")
                any_printed = True
            print(f"    {a:<8} vs {b:<8}  Δ={res['mean_diff']:+.4f}  "
                  f"95%CI=[{res.get('ci95_low', 0):+.4f},{res.get('ci95_high', 0):+.4f}]  "
                  f"d={res.get('cohens_d', 0) or 0:+.2f}  "
                  f"t_p={res.get('ttest_p') or 0:.4f}  "
                  f"t_p(holm)={res.get('ttest_p_holm') or 0:.4f} {_significance_stars(res.get('ttest_p_holm'))}  "
                  f"w_p={res.get('wilcoxon_p') or 0:.4f}  "
                  f"(n={res['n_paired']})")
    print("=" * 130)

    return df_ms, pairwise


def write_model_comparison_paper_tables(output_dir, methods, seeds):
    """Stacking vs. baselines — one table per method; also writes a combined CSV."""
    agg = os.path.join(output_dir, "aggregated")
    os.makedirs(agg, exist_ok=True)
    combined = []
    for m in methods:
        df_ms, df_per_seed, df_raw = build_model_comparison_table(output_dir, m, seeds)
        if df_ms is None:
            continue
        method_dir = os.path.join(output_dir, m, "aggregated_sklearn")
        if not os.path.isdir(method_dir):
            method_dir = os.path.join(output_dir, m, "aggregated")
        os.makedirs(method_dir, exist_ok=True)
        df_ms.to_csv(os.path.join(method_dir, "table_stacking_vs_baselines_mean_sd.csv"),
                     index=False)
        df_per_seed.to_csv(os.path.join(method_dir, "table_stacking_vs_baselines_per_seed.csv"),
                           index=False)
        df_raw.to_csv(os.path.join(method_dir, "table_stacking_vs_baselines_raw.csv"),
                      index=False)
        _df_to_markdown(df_ms, os.path.join(method_dir, "table_stacking_vs_baselines.md"))
        _df_to_latex(df_ms, os.path.join(method_dir, "table_stacking_vs_baselines.tex"),
                     caption=f"Stacking ensemble vs. base models — "
                             f"{FEATURE_METHOD_LABELS.get(m, m)} "
                             f"(mean $\\pm$ SD across seeds).",
                     label=f"tab:stacking_vs_baselines_{m}")
        combined.append(df_ms)

        # Pairwise tests within this method: stacking vs each base + base-base
        per_seed_by_label = {}
        for mn in ["logistic_regression", "random_forest",
                   "gradient_boosting", "stacking_ensemble"]:
            # Prefer the full per-seed metrics if available, else the report's per_seed
            rp = None
            for c in [os.path.join(output_dir, m, "aggregated", "final_report.json"),
                      os.path.join(output_dir, m, "aggregated", "final_report_sklearn.json"),
                      os.path.join(output_dir, m, "aggregated_sklearn", "final_report_sklearn.json")]:
                if os.path.exists(c):
                    rp = c
                    break
            if rp is None:
                continue
            with open(rp) as f:
                rep = json.load(f)
            per_seed_by_label[mn] = {
                metric: _metric_array_from_report(rep, mn, metric, seeds)
                for metric in ALL_REPORT_METRICS
            }
        pairwise = _pairwise_tests_matrix(per_seed_by_label, seeds)

        flat_rows = []
        for metric, d in pairwise.items():
            for (a, b), res in d.items():
                flat_rows.append({
                    "metric": metric, "group_a": a, "group_b": b,
                    "n_paired": res.get("n_paired"),
                    "mean_a": res.get("mean_a"), "mean_b": res.get("mean_b"),
                    "mean_diff": res.get("mean_diff"), "std_diff": res.get("std_diff"),
                    "ci95_low": res.get("ci95_low"), "ci95_high": res.get("ci95_high"),
                    "cohens_d": res.get("cohens_d"),
                    "ttest_t": res.get("ttest_t"), "ttest_p": res.get("ttest_p"),
                    "ttest_p_holm": res.get("ttest_p_holm"),
                    "wilcoxon_w": res.get("wilcoxon_w"),
                    "wilcoxon_p": res.get("wilcoxon_p"),
                    "wilcoxon_p_holm": res.get("wilcoxon_p_holm"),
                    "significance": _significance_stars(res.get("ttest_p_holm")),
                })
        df_pairs = pd.DataFrame(flat_rows)
        df_pairs.to_csv(os.path.join(method_dir, "table_stacking_pairwise_tests.csv"),
                        index=False)

        print("\n" + "=" * 130)
        print(f"TABLE 2 [{m}] — STACKING vs. BASELINES — mean ± SD across seeds")
        print("=" * 130)
        print(f"{'Model':<28}", end="")
        for met in ALL_REPORT_METRICS:
            print(f" {met:>20}", end="")
        print()
        print("-" * 130)
        for _, r in df_ms.iterrows():
            print(f"{r['Model']:<28}", end="")
            for met in ALL_REPORT_METRICS:
                print(f" {r[met]:>20}", end="")
            print()
        print("=" * 130)

        print(f"\nTABLE 2b [{m}] — PAIRWISE TESTS (* p<.05, ** p<.01, *** p<.001, Holm-corrected)")
        print("-" * 130)
        for met in ALL_REPORT_METRICS:
            any_printed = False
            for (a, b), res in pairwise[met].items():
                if res.get("ttest_p") is None:
                    continue
                if not any_printed:
                    print(f"\n  [{met}]")
                    any_printed = True
                print(f"    {a:<20} vs {b:<20}  Δ={res['mean_diff']:+.4f}  "
                      f"d={res.get('cohens_d', 0) or 0:+.2f}  "
                      f"t_p(holm)={res.get('ttest_p_holm') or 0:.4f} "
                      f"{_significance_stars(res.get('ttest_p_holm'))}  "
                      f"w_p={res.get('wilcoxon_p') or 0:.4f}  (n={res['n_paired']})")
        print("=" * 130)

    if combined:
        df_all = pd.concat(combined, ignore_index=True)
        df_all.to_csv(os.path.join(agg, "table_stacking_vs_baselines_all_methods.csv"),
                      index=False)
# =============================================================================
# NEW AGGREGATED FIGURES (per-method) — item #1, #2, #3, #7
# =============================================================================

def _load_test_predictions(seed_dir, engine=None):
    """predictions_test.parquet: Spark at seed_dir/, scikit-learn at seed_dir/engine_sklearn/.
    engine=None keeps the legacy behaviour (Spark file first)."""
    spark_p = os.path.join(seed_dir, "predictions_test.parquet")
    sk_p = os.path.join(seed_dir, "engine_sklearn", "predictions_test.parquet")
    candidates = {"spark": [spark_p], "sklearn": [sk_p]}.get(engine, [spark_p, sk_p])
    for p in candidates:
        if os.path.exists(p):
            try:
                return pd.read_parquet(p)
            except Exception:
                continue
    return None


def _thresholds_by_seed(method_output_dir, seeds, engine):
    """seed -> {model: validation-chosen threshold}, read from metrics.json."""
    out = {}
    for s in seeds:
        sd = os.path.join(method_output_dir, f"seed_{s}")
        if engine == "sklearn":
            sd = os.path.join(sd, "engine_sklearn")
        p = os.path.join(sd, "metrics.json")
        if os.path.exists(p):
            try:
                with open(p) as f:
                    m = json.load(f)
                out[s] = {k: v.get("Threshold", 0.5) for k, v in m.items() if isinstance(v, dict)}
            except Exception:
                pass
    return out


def _write_per_method_figures(method_output_dir, seeds, method_name, engine, agg_dir):
    """Aggregated confusion matrices, metrics tables, ROC/PR curves for one method."""
    # Load all test prediction files for this method
    preds_by_seed = {}
    for s in seeds:
        sd = os.path.join(method_output_dir, f"seed_{s}")
        df = _load_test_predictions(sd, engine)
        if df is not None:
            preds_by_seed[s] = df
    if not preds_by_seed:
        return
    thr_by_seed = _thresholds_by_seed(method_output_dir, seeds, engine)

    model_names = ["logistic_regression", "random_forest",
                   "gradient_boosting", "stacking_ensemble"]

    # --- #1 aggregated confusion matrices per model (using 0.5 threshold since we
    # don't have per-seed optimal thresholds in predictions_test.parquet) ---
    plot_aggregated_confusion_matrices(preds_by_seed, agg_dir, method_name, engine, thr_by_seed)

    # --- #2 formatted metrics table stacking vs. baselines ---
    write_aggregated_metrics_table(preds_by_seed, agg_dir, method_name, engine, thr_by_seed)

    # --- #3 aggregated ROC / PR curves per model within this method ---
    plot_aggregated_roc_curves(preds_by_seed, agg_dir, method_name, engine)
    plot_aggregated_pr_curves(preds_by_seed, agg_dir, method_name, engine)

    # --- #7 feature importance / stability ---
    plot_feature_stability(method_output_dir, seeds, agg_dir, method_name, engine)
    plot_feature_importance_top(method_output_dir, seeds, agg_dir, method_name, engine)


def plot_aggregated_confusion_matrices(preds_by_seed, out_dir, method_name, engine, thr_by_seed=None):
    """Stacking ensemble confusion matrix, mean counts across seeds."""
    model_names = ["logistic_regression", "random_forest", "gradient_boosting", "stacking_ensemble"]
    cm_means, cm_stds = {}, {}
    for mname in model_names:
        key = f"{mname}_prob"
        cms = []
        for s, df in preds_by_seed.items():
            if key not in df.columns or "label" not in df.columns:
                continue
            y_true = df["label"].to_numpy()
            y_prob = df[key].to_numpy()
            thr = (thr_by_seed or {}).get(s, {}).get(mname, 0.5)
            y_pred = (y_prob >= thr).astype(int)
            cms.append(confusion_matrix(y_true, y_pred, labels=[0, 1]))
        if cms:
            cm_means[mname] = np.mean(cms, axis=0)
            cm_stds[mname] = np.std(cms, axis=0)

    if not cm_means:
        return

    n = len(cm_means)
    cols = min(2, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(6*cols, 5*rows))
    axes = np.atleast_1d(axes).flatten()
    for i, mname in enumerate(cm_means):
        mean_cm = cm_means[mname]
        std_cm = cm_stds[mname]
        annot = np.array([[f"{mean_cm[r, c]:.1f}\n±{std_cm[r, c]:.1f}"
                          for c in range(2)] for r in range(2)])
        sns.heatmap(mean_cm, annot=annot, fmt="", cmap="Blues", ax=axes[i],
                    cbar=False, xticklabels=[0, 1], yticklabels=[0, 1])
        axes[i].set_title(MODEL_LABELS.get(mname, mname), fontweight="bold")
        axes[i].set_xlabel("Predicted")
        axes[i].set_ylabel("Actual")
    for i in range(n, len(axes)):
        axes[i].set_visible(False)
    plt.suptitle(f"Aggregated confusion matrices (mean ± SD counts across seeds) — "
                 f"{FEATURE_METHOD_LABELS.get(method_name, method_name)} ({engine})",
                 fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "confusion_matrices_aggregated.png"),
                dpi=300, bbox_inches="tight")
    plt.close(fig)


def write_aggregated_metrics_table(preds_by_seed, out_dir, method_name, engine, thr_by_seed=None):
    """Compute per-seed metrics from predictions and write a mean ± SD table."""
    model_names = ["logistic_regression", "random_forest", "gradient_boosting", "stacking_ensemble"]
    metrics = ["ROC-AUC", "PR-AUC", "Sensitivity", "Specificity",
               "Precision", "F1-score", "Accuracy"]
    rows = []
    for mname in model_names:
        key = f"{mname}_prob"
        per_seed_vals = {m: [] for m in metrics}
        for s, df in preds_by_seed.items():
            if key not in df.columns or "label" not in df.columns:
                continue
            y_true = df["label"].to_numpy()
            y_prob = df[key].to_numpy()
            thr = (thr_by_seed or {}).get(s, {}).get(mname, 0.5)
            y_pred = (y_prob >= thr).astype(int)
            mm = calculate_metrics(y_true, y_prob, y_pred, threshold=thr)
            for m in metrics:
                per_seed_vals[m].append(mm[m])
        row = {"Model": MODEL_LABELS.get(mname, mname), "engine": engine}
        for m in metrics:
            vals = per_seed_vals[m]
            row[f"{m}_mean"] = float(np.mean(vals)) if vals else np.nan
            row[f"{m}_std"] = float(np.std(vals)) if vals else np.nan
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "metrics_table_aggregated.csv"), index=False)

    # Render as a PNG table too
    display_cols = ["Model"] + [f"{m}_mean" for m in metrics]
    header = ["Model"] + metrics
    cell_text = []
    for _, r in df.iterrows():
        cells = [r["Model"]]
        for m in metrics:
            mn = r[f"{m}_mean"]; sd = r[f"{m}_std"]
            cells.append(f"{mn:.4f} ± {sd:.4f}" if not np.isnan(mn) else "n/a")
        cell_text.append(cells)
    fig, ax = plt.subplots(figsize=(15, 3 + 0.4 * len(cell_text)))
    ax.axis("tight"); ax.axis("off")
    t = ax.table(cellText=cell_text, colLabels=header, loc="center", cellLoc="center")
    t.auto_set_font_size(False); t.set_fontsize(9); t.scale(1.1, 1.6)
    for (i, j), c in t.get_celld().items():
        if i == 0:
            c.set_facecolor("#40466e")
            c.set_text_props(color="white", fontweight="bold")
        elif j == 0 and i > 0:
            c.set_text_props(fontweight="bold")
    plt.title(f"Stacking vs. baselines — mean ± SD across seeds "
              f"({FEATURE_METHOD_LABELS.get(method_name, method_name)}, {engine})",
              fontweight="bold", pad=15)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "metrics_table_aggregated.png"),
                dpi=300, bbox_inches="tight")
    plt.close(fig)


def _common_grid_roc(per_seed):
    """Interpolate each seed's ROC onto a common FPR grid, return mean/std."""
    grids = np.linspace(0, 1, 101)
    curves = []
    aucs = []
    for y_true, y_prob in per_seed:
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        interp = np.interp(grids, fpr, tpr)
        interp[0] = 0.0
        curves.append(interp)
        aucs.append(auc(fpr, tpr))
    curves = np.array(curves)
    return grids, curves.mean(0), curves.std(0), float(np.mean(aucs)), float(np.std(aucs))


def _common_grid_pr(per_seed):
    grids = np.linspace(0, 1, 101)
    curves = []
    aps = []
    for y_true, y_prob in per_seed:
        p, r, _ = precision_recall_curve(y_true, y_prob)
        # precision as function of recall (recall grid ascending)
        idx = np.argsort(r)
        r_sorted = r[idx]; p_sorted = p[idx]
        interp = np.interp(grids, r_sorted, p_sorted, left=p_sorted[0])
        curves.append(interp)
        aps.append(average_precision_score(y_true, y_prob))
    curves = np.array(curves)
    return grids, curves.mean(0), curves.std(0), float(np.mean(aps)), float(np.std(aps))


def plot_aggregated_roc_curves(preds_by_seed, out_dir, method_name, engine):
    model_names = ["logistic_regression", "random_forest", "gradient_boosting", "stacking_ensemble"]
    fig, ax = plt.subplots(figsize=(10, 8))
    for mname in model_names:
        key = f"{mname}_prob"
        per_seed = []
        for s, df in preds_by_seed.items():
            if key in df.columns and "label" in df.columns:
                per_seed.append((df["label"].to_numpy(), df[key].to_numpy()))
        if not per_seed:
            continue
        grid, mean_tpr, std_tpr, mean_auc, std_auc = _common_grid_roc(per_seed)
        lw = 3 if mname == "stacking_ensemble" else 2
        ls = '-' if mname == "stacking_ensemble" else '--'
        ax.plot(grid, mean_tpr, lw, ls=ls, color=COLORS.get(mname),
                label=f"{MODEL_LABELS.get(mname, mname)} (AUC={mean_auc:.3f}±{std_auc:.3f})")
        ax.fill_between(grid, mean_tpr - std_tpr, mean_tpr + std_tpr,
                        color=COLORS.get(mname), alpha=0.15)
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.4)
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
    ax.set_title(f"Aggregated ROC (mean ± SD across seeds) — "
                 f"{FEATURE_METHOD_LABELS.get(method_name, method_name)} ({engine})",
                 fontweight="bold")
    ax.legend(loc="lower right"); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "roc_curves_aggregated.png"),
                dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_aggregated_pr_curves(preds_by_seed, out_dir, method_name, engine):
    model_names = ["logistic_regression", "random_forest", "gradient_boosting", "stacking_ensemble"]
    fig, ax = plt.subplots(figsize=(10, 8))
    for mname in model_names:
        key = f"{mname}_prob"
        per_seed = []
        for s, df in preds_by_seed.items():
            if key in df.columns and "label" in df.columns:
                per_seed.append((df["label"].to_numpy(), df[key].to_numpy()))
        if not per_seed:
            continue
        grid, mean_p, std_p, mean_ap, std_ap = _common_grid_pr(per_seed)
        lw = 3 if mname == "stacking_ensemble" else 2
        ls = '-' if mname == "stacking_ensemble" else '--'
        ax.plot(grid, mean_p, lw, ls=ls, color=COLORS.get(mname),
                label=f"{MODEL_LABELS.get(mname, mname)} (AP={mean_ap:.3f}±{std_ap:.3f})")
        ax.fill_between(grid, np.clip(mean_p - std_p, 0, 1),
                        np.clip(mean_p + std_p, 0, 1),
                        color=COLORS.get(mname), alpha=0.15)
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title(f"Aggregated Precision-Recall (mean ± SD across seeds) — "
                 f"{FEATURE_METHOD_LABELS.get(method_name, method_name)} ({engine})",
                 fontweight="bold")
    ax.legend(loc="lower left"); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "pr_curves_aggregated.png"),
                dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_feature_stability(method_output_dir, seeds, out_dir, method_name, engine):
    """How often is each gene selected across seeds? Only for rf / anova / hybrid."""
    if method_name == "pca":
        return
    selection_sets = []
    for s in seeds:
        _sk = os.path.join(method_output_dir, f"seed_{s}", "engine_sklearn", "selected_genes.json")
        _sp = os.path.join(method_output_dir, f"seed_{s}", "selected_genes.json")
        candidates = [_sk] if engine == "sklearn" else [_sp]
        for p in candidates:
            if os.path.exists(p):
                try:
                    with open(p) as f:
                        genes = json.load(f)
                    selection_sets.append(set(genes))
                    break
                except Exception:
                    pass
    if len(selection_sets) < 2:
        return
    # Count how many seeds each gene was in
    counts = defaultdict(int)
    for s_set in selection_sets:
        for g in s_set:
            counts[g] += 1
    df = pd.DataFrame(sorted(counts.items(), key=lambda kv: -kv[1]),
                      columns=["gene", "n_seeds_selected"])
    df.to_csv(os.path.join(out_dir, "feature_stability.csv"), index=False)

    # Histogram of selection counts
    fig, ax = plt.subplots(figsize=(8, 5))
    dist = df["n_seeds_selected"].value_counts().sort_index()
    ax.bar(dist.index.astype(str), dist.values, color="#2E86AB")
    for i, (k, v) in enumerate(dist.items()):
        ax.text(i, v, str(v), ha="center", va="bottom")
    ax.set_xlabel("Number of seeds a gene was selected in")
    ax.set_ylabel("Number of genes")
    ax.set_title(f"Feature-selection stability — "
                 f"{FEATURE_METHOD_LABELS.get(method_name, method_name)} ({engine})",
                 fontweight="bold")
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "feature_stability_histogram.png"),
                dpi=300, bbox_inches="tight")
    plt.close(fig)

    # Top-K genes selected in ALL seeds
    always = sorted([g for g, c in counts.items() if c == len(selection_sets)])
    with open(os.path.join(out_dir, "feature_stability_always_selected.json"), "w") as f:
        json.dump(always, f, indent=2)


def plot_feature_importance_top(method_output_dir, seeds, out_dir, method_name, engine):
    """Bar chart of top-K importances for rf (and hybrid / anova where available)."""
    if method_name not in ("rf", "anova", "hybrid"):
        return
    importances_by_seed = {}
    for s in seeds:
        for fname, key in [("feature_importances.json", "rf"),
                           ("anova_f_scores.json", "anova")]:
            p = (os.path.join(method_output_dir, f"seed_{s}", "engine_sklearn", fname)
                 if engine == "sklearn"
                 else os.path.join(method_output_dir, f"seed_{s}", fname))
            if os.path.exists(p):
                try:
                    with open(p) as f:
                        importances_by_seed.setdefault(key, {})[s] = json.load(f)
                except Exception:
                    pass

    for key, per_seed in importances_by_seed.items():
        if not per_seed:
            continue
        # Aggregate importance per gene (mean across seeds that selected it)
        agg = defaultdict(list)
        for s, d in per_seed.items():
            for g, v in d.items():
                agg[g].append(v)
        rows = [(g, float(np.mean(v)), float(np.std(v)), len(v)) for g, v in agg.items()]
        rows.sort(key=lambda r: -r[1])
        top = rows[:30]
        df = pd.DataFrame(top, columns=["gene", "importance_mean",
                                         "importance_std", "n_seeds"])
        df.to_csv(os.path.join(out_dir, f"top30_importance_{key}.csv"), index=False)
        if not top:
            continue
        fig, ax = plt.subplots(figsize=(12, 8))
        genes = [r[0] for r in top][::-1]
        means = [r[1] for r in top][::-1]
        stds = [r[2] for r in top][::-1]
        y = np.arange(len(genes))
        ax.barh(y, means, xerr=stds, capsize=2, color="#2E86AB")
        ax.set_yticks(y)
        ax.set_yticklabels(genes, fontsize=8)
        ax.set_xlabel("Mean importance across seeds (± SD)")
        ax.set_title(f"Top 30 features — {key.upper()} selector "
                     f"({FEATURE_METHOD_LABELS.get(method_name, method_name)}, {engine})",
                     fontweight="bold")
        ax.grid(True, alpha=0.3, axis="x")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"top30_importance_{key}.png"),
                    dpi=300, bbox_inches="tight")
        plt.close(fig)


# Cross-method aggregated ROC / PR (item #3)
def plot_cross_method_roc_pr(output_dir, methods, seeds):
    """One figure: stacking ensemble ROC/PR for each method, mean ± SD across seeds."""
    if not methods:
        return
    agg = os.path.join(output_dir, "aggregated")
    os.makedirs(agg, exist_ok=True)

    method_data = {}
    for m in methods:
        preds_by_seed = {}
        for s in seeds:
            sd = os.path.join(output_dir, m, f"seed_{s}")
            df = _load_test_predictions(sd, "spark")
            if df is None:
                df = _load_test_predictions(sd, "sklearn")
            if df is not None:
                preds_by_seed[s] = df
        if preds_by_seed:
            method_data[m] = preds_by_seed

    if not method_data:
        return

    # ROC
    fig, ax = plt.subplots(figsize=(10, 8))
    cmap = plt.get_cmap("tab10")
    for i, (m, preds_by_seed) in enumerate(method_data.items()):
        per_seed = []
        key = "stacking_ensemble_prob"
        for s, df in preds_by_seed.items():
            if key in df.columns and "label" in df.columns:
                per_seed.append((df["label"].to_numpy(), df[key].to_numpy()))
        if not per_seed:
            continue
        grid, mean_tpr, std_tpr, mean_auc, std_auc = _common_grid_roc(per_seed)
        color = cmap(i % 10)
        ax.plot(grid, mean_tpr, lw=2.5, color=color,
                label=f"{FEATURE_METHOD_LABELS.get(m, m)} (AUC={mean_auc:.3f}±{std_auc:.3f})")
        ax.fill_between(grid, mean_tpr - std_tpr, mean_tpr + std_tpr,
                        color=color, alpha=0.15)
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.4)
    ax.set_xlabel("FPR"); ax.set_ylabel("TPR")
    ax.set_title("Stacking ensemble — ROC by feature-selection method (mean ± SD across seeds)",
                 fontweight="bold")
    ax.legend(loc="lower right"); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(agg, "cross_method_roc.png"),
                dpi=300, bbox_inches="tight")
    plt.close(fig)

    # PR
    fig, ax = plt.subplots(figsize=(10, 8))
    for i, (m, preds_by_seed) in enumerate(method_data.items()):
        per_seed = []
        key = "stacking_ensemble_prob"
        for s, df in preds_by_seed.items():
            if key in df.columns and "label" in df.columns:
                per_seed.append((df["label"].to_numpy(), df[key].to_numpy()))
        if not per_seed:
            continue
        grid, mean_p, std_p, mean_ap, std_ap = _common_grid_pr(per_seed)
        color = cmap(i % 10)
        ax.plot(grid, mean_p, lw=2.5, color=color,
                label=f"{FEATURE_METHOD_LABELS.get(m, m)} (AP={mean_ap:.3f}±{std_ap:.3f})")
        ax.fill_between(grid, np.clip(mean_p - std_p, 0, 1),
                        np.clip(mean_p + std_p, 0, 1), color=color, alpha=0.15)
    ax.set_xlabel("Recall"); ax.set_ylabel("Precision")
    ax.set_title("Stacking ensemble — PR by feature-selection method (mean ± SD across seeds)",
                 fontweight="bold")
    ax.legend(loc="lower left"); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(agg, "cross_method_pr.png"),
                dpi=300, bbox_inches="tight")
    plt.close(fig)


# Dataset statistics (item #6)
def plot_dataset_stats(data_path, output_dir):
    if not os.path.exists(data_path):
        logger.warning(f"Cannot plot dataset stats — {data_path} missing")
        return
    try:
        df = pd.read_parquet(data_path)
    except Exception as e:
        logger.warning(f"Could not read dataset for stats: {e}")
        return

    os.makedirs(output_dir, exist_ok=True)
    gene_cols = get_gene_columns(df)

    # --- Class distribution ---
    label_counts = df["label"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.bar([str(int(x)) for x in label_counts.index], label_counts.values,
           color=["#2E86AB", "#C73E1D"])
    for i, v in enumerate(label_counts.values):
        ax.text(i, v, f"{v}\n({v/len(df):.1%})", ha="center", va="bottom")
    ax.set_xlabel("Label"); ax.set_ylabel("Number of samples")
    ax.set_title("Dataset class distribution", fontweight="bold")
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "dataset_class_distribution.png"),
                dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- Per-gene variance distribution ---
    X = df[gene_cols].to_numpy(dtype=np.float64)
    variances = np.nanvar(X, axis=0)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(np.log10(np.clip(variances, 1e-12, None)), bins=60, color="#2E86AB")
    ax.set_xlabel("log10(variance)")
    ax.set_ylabel("Number of genes")
    ax.set_title("Gene-expression variance distribution", fontweight="bold")
    ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "dataset_gene_variance.png"),
                dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- Per-class mean expression histogram (top-2000 variable genes) ---
    top_idx = np.argsort(variances)[::-1][:2000]
    X_top = X[:, top_idx]
    fig, ax = plt.subplots(figsize=(8, 5))
    for lbl in sorted(df["label"].unique()):
        mask = df["label"].to_numpy() == lbl
        means = X_top[mask].mean(axis=0)
        ax.hist(means, bins=60, alpha=0.5, label=f"class {int(lbl)}")
    ax.set_xlabel("Mean expression (top-2000 variable genes)")
    ax.set_ylabel("Number of genes")
    ax.set_title("Per-class mean expression", fontweight="bold")
    ax.legend(); ax.grid(True, alpha=0.3, axis="y")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "dataset_class_expression.png"),
                dpi=300, bbox_inches="tight")
    plt.close(fig)

    # --- Split sizes (if caches exist) ---
    rows = []
    for s in RANDOM_SEEDS:
        meta_path = os.path.join(split_cache_dir_for_seed(s), "metadata.json")
        if os.path.exists(meta_path):
            try:
                with open(meta_path) as f:
                    meta = json.load(f)
                rows.append({"seed": s,
                             "train": meta.get("train_rows"),
                             "val": meta.get("val_rows"),
                             "test": meta.get("test_rows")})
            except Exception:
                pass
    if rows:
        df_split = pd.DataFrame(rows)
        df_split.to_csv(os.path.join(output_dir, "dataset_split_sizes.csv"), index=False)
        fig, ax = plt.subplots(figsize=(9, 5))
        x = np.arange(len(df_split))
        w = 0.25
        ax.bar(x - w, df_split["train"], w, label="train")
        ax.bar(x, df_split["val"], w, label="val")
        ax.bar(x + w, df_split["test"], w, label="test")
        ax.set_xticks(x); ax.set_xticklabels(df_split["seed"].astype(str))
        ax.set_xlabel("Seed"); ax.set_ylabel("Samples")
        ax.set_title("Train/val/test split sizes per seed", fontweight="bold")
        ax.legend(); ax.grid(True, alpha=0.3, axis="y")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, "dataset_split_sizes.png"),
                    dpi=300, bbox_inches="tight")
        plt.close(fig)


# =============================================================================
# SAVE / PRINT (Spark per-seed)
# =============================================================================

def save_results(pipeline, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    config = {
        "feature_method": pipeline.feature_method,
        "optimal_threshold": pipeline.optimal_threshold,
        "optimal_thresholds": getattr(pipeline, "optimal_thresholds", {}),
        "num_selected_genes": pipeline.num_genes,
        "seed": pipeline.seed,
        "execution_times": pipeline.execution_times,
        "best_params": getattr(pipeline, "best_params", {}),
        "timestamp": datetime.now().isoformat(),
    }
    for filename, data in [("metrics.json", pipeline.metrics), ("config.json", config),
                            ("selected_genes.json", pipeline.selected_genes)]:
        if data:
            with open(os.path.join(output_dir, filename), "w") as f:
                json.dump(data, f, indent=2, default=str)


def save_spark_test_predictions(pipeline, out_dir):
    merged = None
    for name, sdf in pipeline.predictions.items():
        pdf = sdf.select("SampleID", "label", F.col("prob_pos").alias(f"{name}_prob")).toPandas()
        pdf["SampleID"] = pdf["SampleID"].astype(str)
        if merged is None:
            merged = pdf
        else:
            merged = merged.merge(pdf.drop(columns=["label"]), on="SampleID",
                                  how="outer", validate="one_to_one")
    if merged is not None:
        merged.to_parquet(os.path.join(out_dir, "predictions_test.parquet"))


def print_summary(pipeline):
    print("\n" + "=" * 100)
    print(" " * 25 + f"STACKING ENSEMBLE - "
          f"{FEATURE_METHOD_LABELS.get(pipeline.feature_method, pipeline.feature_method).upper()}")
    print("=" * 100)
    cols = ['ROC-AUC', 'PR-AUC', 'Precision', 'Sensitivity', 'Specificity',
            'F1-score', 'Accuracy']
    print(f"{'Model':<30}" + "".join(f" {c:>12}" for c in cols))
    print("-" * 100)
    for mt, label in [("stacking_ensemble", "STACKING ENSEMBLE")] + \
                      [(m, MODEL_LABELS[m].upper()) for m in BASE_MODELS]:
        if mt in pipeline.metrics:
            m = pipeline.metrics[mt]
            print(f"{label:<30}" + "".join(f" {m.get(c, 0):>12.4f}" for c in cols))
    print("=" * 100)
    if "stacking_ensemble" in pipeline.metrics:
        print(f"Per-model thresholds: {getattr(pipeline, 'optimal_thresholds', {})}")
        total = sum(v for v in pipeline.execution_times.values() if isinstance(v, (int, float)))
        print(f"Total Execution Time: {total:.1f}s ({total/60:.1f} min)")
    print("=" * 100)


# =============================================================================
# SEED-LEVEL VISUALIZATIONS (Spark)
# =============================================================================

def create_visualizations(pipeline, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    plot_combined_roc(pipeline, output_dir)
    plot_combined_pr(pipeline, output_dir)
    plot_confusion_matrices(pipeline, output_dir)
    plot_performance_comparison(pipeline, output_dir)
    plot_metrics_table(pipeline, output_dir)


def _collect_label_prob(preds_df, cols):
    if isinstance(preds_df, pd.DataFrame):
        return {c: preds_df[c].to_numpy() for c in cols}
    rows = preds_df.select(*cols).collect()
    return {c: np.array([row[c] for row in rows]) for c in cols}


def plot_combined_roc(pipeline, output_dir):
    fig, ax = plt.subplots(figsize=(10, 8))
    for mn, pf in pipeline.predictions.items():
        d = _collect_label_prob(pf, ["label", "prob_pos"])
        fpr, tpr, _ = roc_curve(d["label"], d["prob_pos"])
        lw = 3 if mn == 'stacking_ensemble' else 2
        ls = '-' if mn == 'stacking_ensemble' else '--'
        ax.plot(fpr, tpr, label=f'{MODEL_LABELS.get(mn, mn)} (AUC = {auc(fpr, tpr):.3f})',
                color=COLORS.get(mn), linewidth=lw, linestyle=ls)
    ax.plot([0, 1], [0, 1], 'k--', alpha=0.5)
    ax.set_xlabel('FPR'); ax.set_ylabel('TPR')
    ax.set_title('ROC Curves', fontweight='bold')
    ax.legend(loc='lower right'); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'roc_curves.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)


def plot_combined_pr(pipeline, output_dir):
    fig, ax = plt.subplots(figsize=(10, 8))
    for mn, pf in pipeline.predictions.items():
        d = _collect_label_prob(pf, ["label", "prob_pos"])
        p, r, _ = precision_recall_curve(d["label"], d["prob_pos"])
        lw = 3 if mn == 'stacking_ensemble' else 2
        ls = '-' if mn == 'stacking_ensemble' else '--'
        ax.plot(r, p, label=f'{MODEL_LABELS.get(mn, mn)} (AUC = {auc(r, p):.3f})',
                color=COLORS.get(mn), linewidth=lw, linestyle=ls)
    ax.set_xlabel('Recall'); ax.set_ylabel('Precision')
    ax.set_title('Precision-Recall Curves', fontweight='bold')
    ax.legend(loc='lower left'); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'pr_curves.png'), dpi=300, bbox_inches='tight')
    plt.close(fig)


def plot_confusion_matrices(pipeline, output_dir):
    n = len(pipeline.predictions)
    cols = min(3, n)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5*cols, 4*rows))
    axes = np.atleast_1d(axes).flatten()
    for i, (mn, pf) in enumerate(pipeline.predictions.items()):
        if i >= len(axes):
            break
        d = _collect_label_prob(pf, ["label", "pred"])
        cm = confusion_matrix(d["label"], d["pred"])
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[i], cbar=False)
        axes[i].set_title(MODEL_LABELS.get(mn, mn))
        axes[i].set_xlabel('Predicted'); axes[i].set_ylabel('Actual')
    for i in range(len(pipeline.predictions), len(axes)):
        axes[i].set_visible(False)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'confusion_matrices.png'),
                dpi=300, bbox_inches='tight')
    plt.close(fig)


def plot_performance_comparison(pipeline, output_dir):
    metrics = ['ROC-AUC', 'PR-AUC', 'F1-score', 'Accuracy']
    data = [{'Model': MODEL_LABELS.get(mn, mn), **{m: ms.get(m, 0) for m in metrics}}
            for mn, ms in pipeline.metrics.items()]
    df = pd.DataFrame(data)
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(df))
    w = 0.2
    for i, m in enumerate(metrics):
        off = (i - 1.5) * w
        bars = ax.bar(x + off, df[m], w, label=m)
        for b in bars:
            ax.text(b.get_x() + b.get_width()/2., b.get_height() + 0.01,
                    f'{b.get_height():.3f}', ha='center', va='bottom', fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(df['Model'], rotation=45, ha='right')
    ax.legend(); ax.set_ylim([0, 1.1])
    ax.set_title('Model Performance Comparison', fontweight='bold')
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'performance_comparison.png'),
                dpi=300, bbox_inches='tight')
    plt.close(fig)


def plot_metrics_table(pipeline, output_dir):
    fig, ax = plt.subplots(figsize=(14, 8))
    ax.axis('tight'); ax.axis('off')
    headers = ['Model', 'ROC-AUC', 'PR-AUC', 'Sensitivity', 'Specificity',
               'Precision', 'F1-score', 'Accuracy']
    rows = []
    if 'stacking_ensemble' in pipeline.metrics:
        m = pipeline.metrics['stacking_ensemble']
        rows.append(['STACKING ENSEMBLE'] + [f"{m.get(h, 0):.4f}" for h in headers[1:]])
    for mt in BASE_MODELS:
        m = pipeline.metrics.get(mt, {})
        rows.append([MODEL_LABELS[mt].upper()] + [f"{m.get(h, 0):.4f}" for h in headers[1:]])
    t = ax.table(cellText=rows, colLabels=headers, loc='center', cellLoc='center')
    t.auto_set_font_size(False); t.set_fontsize(10); t.scale(1.2, 1.5)
    for (i, j), c in t.get_celld().items():
        if i == 0:
            c.set_facecolor('#40466e'); c.set_text_props(color='white', fontweight='bold')
        elif i % 2 == 1:
            c.set_facecolor('#f5f5f5')
        if j == 0 and i > 0:
            c.set_text_props(fontweight='bold')
    plt.title(f"Model Performance Summary ({pipeline.feature_method})",
              fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'metrics_summary.png'),
                dpi=300, bbox_inches='tight')
    plt.close(fig)


# =============================================================================
# MAIN
# =============================================================================

def _run_aggregate(args):
    """Route aggregation depending on what exists on disk."""
    out = args.output_dir
    os.makedirs(out, exist_ok=True)

    # Dataset stats first (independent of any run)
    plot_dataset_stats(args.data_path, os.path.join(out, "aggregated"))

    if args.feature_method:
        methods = [args.feature_method]
    else:
        methods = discover_methods(out)
        if not methods:
            logger.error(f"No methods found under {out}")
            sys.exit(1)

    all_seeds = set()
    for m in methods:
        md = os.path.join(out, m)
        s = discover_seed_dirs(md)
        all_seeds.update(s)
        has_spark = any(os.path.exists(os.path.join(md, f"seed_{x}", "metrics.json")) for x in s)
        has_sklearn = any(os.path.exists(os.path.join(md, f"seed_{x}", "engine_sklearn", "metrics.json"))
                          for x in s)
        if has_spark:
            compile_final_report(s, md, {})
        if has_sklearn:
            sm, sr, sl, failed = {}, {}, {}, []
            for x in s:
                sd = os.path.join(md, f"seed_{x}", "engine_sklearn")
                mp = os.path.join(sd, "metrics.json")
                rp = os.path.join(sd, "resource_metrics.json")
                lp = os.path.join(sd, "learning_curves.json")
                if os.path.exists(os.path.join(sd, "FAILED")) or not os.path.exists(mp):
                    failed.append(x)
                    continue
                with open(mp) as f: sm[x] = json.load(f)
                if os.path.exists(rp):
                    with open(rp) as f: sr[x] = json.load(f)
                if os.path.exists(lp):
                    with open(lp) as f: sl[x] = json.load(f)
            if sm:
                compile_sklearn_final_report(s, md, sm, sr, sl, failed, {})

    sorted_seeds = sorted(all_seeds)
    if len(methods) > 1:
        compile_method_comparison(out, methods, sorted_seeds)

        # NEW: unified paper tables + pairwise tests
        try:
            write_method_comparison_paper_tables(out, methods, sorted_seeds)
        except Exception as e:
            logger.error(f"method paper tables failed: {e}", exc_info=True)

        try:
            write_model_comparison_paper_tables(out, methods, sorted_seeds)
        except Exception as e:
            logger.error(f"model paper tables failed: {e}", exc_info=True)

    if sorted_seeds:
        plot_cross_method_roc_pr(out, methods, sorted_seeds)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--feature-method", choices=FEATURE_METHODS, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--engine", choices=["spark", "sklearn"], default="spark")
    parser.add_argument("--with-sklearn-baseline", action="store_true")
    parser.add_argument("--aggregate", action="store_true")
    parser.add_argument("--data-path", default=DATA_PATH)
    parser.add_argument("--output-dir", default=RESULTS_DIR)
    args = parser.parse_args()

    if args.aggregate:
        _run_aggregate(args)
        return

    if args.seed is not None:
        if not args.feature_method:
            parser.error("--seed requires --feature-method")
        ok = (run_sklearn_seed_worker(args.feature_method, args.seed,
                                       args.data_path, args.output_dir)
              if args.engine == "sklearn"
              else run_single_seed_worker(args.feature_method, args.seed,
                                            args.data_path, args.output_dir))
        sys.exit(0 if ok else 1)

    if not args.feature_method:
        parser.error("--feature-method required")

    if args.engine == "spark" and not args.with_sklearn_baseline:
        engines = ("spark",)
    elif args.engine == "sklearn":
        engines = ("sklearn",)
    else:
        engines = ("spark", "sklearn")

    run_all_seeds_for_method(args.feature_method, RANDOM_SEEDS, args.data_path,
                              args.output_dir, engines=engines)


if __name__ == "__main__":
    main()
