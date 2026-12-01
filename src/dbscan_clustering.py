import os
import sys
import csv

import numpy as np

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

INPUT_FILE = os.path.join(
    BASE_DIR,
    "data",
    "processed",
    "student_activity.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_DIR,
    "data",
    "processed"
)

SUMMARY_FILE = os.path.join(
    OUTPUT_DIR,
    "dbscan_summary.csv"
)

PROFILE_FILE = os.path.join(
    OUTPUT_DIR,
    "dbscan_cluster_profiles.csv"
)

ASSIGNMENTS_FILE = os.path.join(
    OUTPUT_DIR,
    "dbscan_student_clusters.csv"
)

PARAMETER_FILE = os.path.join(
    OUTPUT_DIR,
    "dbscan_parameter_search.csv"
)


# ============================================================
# SPARK SETUP
# ============================================================

python_path = sys.executable

os.environ["PYSPARK_PYTHON"] = python_path
os.environ["PYSPARK_DRIVER_PYTHON"] = python_path

spark = (
    SparkSession.builder
    .appName("OULAD_DBSCAN")
    .master("local[*]")
    .config("spark.pyspark.python", python_path)
    .config("spark.pyspark.driver.python", python_path)
    .config("spark.driver.host", "127.0.0.1")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")


print("\n======================================")
print(" OULAD DBSCAN CLUSTERING")
print("======================================\n")


# ============================================================
# LOAD DATA
# ============================================================

df = (
    spark.read
    .option("header", True)
    .option("inferSchema", True)
    .csv(INPUT_FILE)
)

print("Activity rows:", df.count())


# ============================================================
# STUDENT-LEVEL FEATURES
# ============================================================

student_df = (
    df.groupBy(
        "code_module",
        "code_presentation",
        "id_student",
        "final_result"
    )
    .agg(
        F.sum("total_clicks").alias(
            "total_clicks"
        ),

        F.sum("interaction_records").alias(
            "interaction_records"
        ),

        F.sum("active_days").alias(
            "active_days"
        ),

        F.countDistinct(
            "activity_type"
        ).alias(
            "activity_types"
        ),

        F.avg("total_clicks").alias(
            "avg_clicks_per_activity"
        ),

        F.max("total_clicks").alias(
            "max_activity_clicks"
        )
    )
    .dropna()
)

print("Student records:", student_df.count())


FEATURES = [
    "total_clicks",
    "interaction_records",
    "active_days",
    "activity_types",
    "avg_clicks_per_activity",
    "max_activity_clicks"
]


# ============================================================
# COLLECT AGGREGATED DATA
# ============================================================

rows = student_df.select(
    "id_student",
    "final_result",
    *FEATURES
).collect()


student_ids = np.array(
    [row["id_student"] for row in rows]
)

final_results = np.array(
    [row["final_result"] for row in rows]
)


X_original = np.array(
    [
        [
            float(row[col])
            for col in FEATURES
        ]
        for row in rows
    ],
    dtype=float
)


# ============================================================
# LOG TRANSFORM
# ============================================================

X = np.log1p(
    X_original
)


# ============================================================
# STANDARDIZE
# ============================================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(
    X
)


# ============================================================
# PARAMETER SEARCH
#
# DBSCAN needs:
# eps = neighbourhood radius
# min_samples = minimum points required
# ============================================================

eps_values = [
    0.30,
    0.40,
    0.50,
    0.60,
    0.70,
    0.80,
    0.90
]

min_samples = 10


parameter_results = []

best_score = -1
best_eps = None
best_labels = None


print("\nTesting DBSCAN parameters:\n")


for eps in eps_values:

    model = DBSCAN(
        eps=eps,
        min_samples=min_samples,
        n_jobs=-1
    )

    labels = model.fit_predict(
        X_scaled
    )

    unique_clusters = set(labels)

    cluster_labels = (
        unique_clusters - {-1}
    )

    number_clusters = len(
        cluster_labels
    )

    noise_count = int(
        np.sum(labels == -1)
    )

    noise_percent = (
        noise_count
        / len(labels)
        * 100
    )

    score = None

    # Silhouette requires at least
    # two non-noise clusters.
    valid_mask = labels != -1

    valid_labels = labels[
        valid_mask
    ]

    if (
        number_clusters >= 2
        and len(set(valid_labels)) >= 2
    ):

        try:

            score = silhouette_score(
                X_scaled[
                    valid_mask
                ],
                valid_labels
            )

        except Exception:

            score = None

    print(
        f"Eps={eps:.2f}"
        f" | Clusters={number_clusters}"
        f" | Noise={noise_count}"
        f" ({noise_percent:.2f}%)"
        f" | Silhouette="
        f"{score if score is not None else 'N/A'}"
    )

    parameter_results.append(
        (
            eps,
            min_samples,
            number_clusters,
            noise_count,
            noise_percent,
            score
        )
    )

    # Avoid solutions where almost
    # everything becomes noise.
    if (
        score is not None
        and noise_percent < 50
        and score > best_score
    ):

        best_score = score
        best_eps = eps
        best_labels = labels.copy()


# ============================================================
# FALLBACK IF NO VALID MODEL
# ============================================================

if best_labels is None:

    best_eps = 0.60

    model = DBSCAN(
        eps=best_eps,
        min_samples=min_samples,
        n_jobs=-1
    )

    best_labels = model.fit_predict(
        X_scaled
    )

    best_score = None


# ============================================================
# FINAL SUMMARY
# ============================================================

clusters = sorted(
    set(best_labels) - {-1}
)

noise_count = int(
    np.sum(best_labels == -1)
)

noise_percent = (
    noise_count
    / len(best_labels)
    * 100
)


print("\n======================================")
print(" BEST DBSCAN MODEL")
print("======================================")

print("Best Eps:", best_eps)
print("MinPts:", min_samples)
print("Clusters:", len(clusters))
print("Noise students:", noise_count)
print(
    "Noise percentage:",
    round(noise_percent, 2),
    "%"
)

if best_score is not None:

    print(
        "Silhouette Score:",
        round(best_score, 4)
    )


# ============================================================
# CLUSTER PROFILES
# ============================================================

print("\nCluster profiles:\n")


profiles = []


for cluster in [-1] + clusters:

    mask = (
        best_labels == cluster
    )

    count = int(
        np.sum(mask)
    )

    if count == 0:
        continue

    averages = np.mean(
        X_original[mask],
        axis=0
    )

    label_name = (
        "Noise"
        if cluster == -1
        else f"Cluster {cluster}"
    )

    print(
        label_name,
        "| Students:",
        count
    )

    print(
        "  Avg clicks:",
        round(
            averages[0],
            2
        )
    )

    print(
        "  Avg interactions:",
        round(
            averages[1],
            2
        )
    )

    print(
        "  Avg active days:",
        round(
            averages[2],
            2
        )
    )

    print(
        "  Avg activity types:",
        round(
            averages[3],
            2
        )
    )

    profiles.append(
        [
            cluster,
            count,
            *averages
        ]
    )


# ============================================================
# OUTCOME DISTRIBUTION
# ============================================================

print("\nOutcome distribution:\n")


for cluster in [-1] + clusters:

    mask = (
        best_labels == cluster
    )

    if np.sum(mask) == 0:
        continue

    label_name = (
        "Noise"
        if cluster == -1
        else f"Cluster {cluster}"
    )

    print(label_name)

    values, counts = np.unique(
        final_results[mask],
        return_counts=True
    )

    total = np.sum(counts)

    for value, count in zip(
        values,
        counts
    ):

        percent = (
            count / total * 100
        )

        print(
            f"  {value}: "
            f"{count} "
            f"({percent:.2f}%)"
        )


# ============================================================
# SAVE PARAMETER SEARCH
# ============================================================

with open(
    PARAMETER_FILE,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow(
        [
            "eps",
            "min_samples",
            "clusters",
            "noise_count",
            "noise_percent",
            "silhouette"
        ]
    )

    writer.writerows(
        parameter_results
    )


# ============================================================
# SAVE SUMMARY
# ============================================================

with open(
    SUMMARY_FILE,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow(
        [
            "best_eps",
            "min_samples",
            "clusters",
            "noise_count",
            "noise_percent",
            "silhouette_score"
        ]
    )

    writer.writerow(
        [
            best_eps,
            min_samples,
            len(clusters),
            noise_count,
            noise_percent,
            best_score
        ]
    )


# ============================================================
# SAVE PROFILES
# ============================================================

with open(
    PROFILE_FILE,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow(
        [
            "cluster",
            "student_count",
            *[
                "avg_" + x
                for x in FEATURES
            ]
        ]
    )

    writer.writerows(
        profiles
    )


# ============================================================
# SAVE ASSIGNMENTS
# ============================================================

with open(
    ASSIGNMENTS_FILE,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow(
        [
            "id_student",
            "final_result",
            "dbscan_cluster"
        ]
    )

    for student_id, result, cluster in zip(
        student_ids,
        final_results,
        best_labels
    ):

        writer.writerow(
            [
                student_id,
                result,
                cluster
            ]
        )


print("\nSaved files:")
print(SUMMARY_FILE)
print(PROFILE_FILE)
print(ASSIGNMENTS_FILE)
print(PARAMETER_FILE)


spark.stop()

print(
    "\nDBSCAN CLUSTERING COMPLETED"
)