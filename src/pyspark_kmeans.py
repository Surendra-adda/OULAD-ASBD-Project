import os
import sys
import csv

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

from pyspark.ml.feature import VectorAssembler, StandardScaler
from pyspark.ml.clustering import KMeans
from pyspark.ml.evaluation import ClusteringEvaluator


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

SCORES_FILE = os.path.join(
    OUTPUT_DIR,
    "kmeans_silhouette_scores.csv"
)

PROFILE_FILE = os.path.join(
    OUTPUT_DIR,
    "kmeans_cluster_profiles.csv"
)

ASSIGNMENTS_FILE = os.path.join(
    OUTPUT_DIR,
    "kmeans_student_clusters.csv"
)

OUTCOME_FILE = os.path.join(
    OUTPUT_DIR,
    "kmeans_cluster_outcomes.csv"
)


# ============================================================
# SPARK
# ============================================================

python_path = sys.executable

os.environ["PYSPARK_PYTHON"] = python_path
os.environ["PYSPARK_DRIVER_PYTHON"] = python_path

spark = (
    SparkSession.builder
    .appName("OULAD_KMeans_Clustering")
    .master("local[*]")
    .config("spark.pyspark.python", python_path)
    .config("spark.pyspark.driver.python", python_path)
    .config("spark.driver.host", "127.0.0.1")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")


print("\n=========================================")
print(" OULAD PYSPARK K-MEANS CLUSTERING")
print("=========================================\n")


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
# CREATE ONE ROW PER STUDENT
# ============================================================

student_df = (
    df.groupBy(
        "code_module",
        "code_presentation",
        "id_student",
        "final_result"
    )
    .agg(
        F.sum("total_clicks").alias("total_clicks"),

        F.sum("interaction_records").alias(
            "interaction_records"
        ),

        F.sum("active_days").alias(
            "active_days"
        ),

        F.countDistinct("activity_type").alias(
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


# ============================================================
# FEATURE COLUMNS
# ============================================================

FEATURES = [
    "total_clicks",
    "interaction_records",
    "active_days",
    "activity_types",
    "avg_clicks_per_activity",
    "max_activity_clicks"
]


# ============================================================
# LOG TRANSFORM
# ============================================================

for feature in FEATURES:

    student_df = student_df.withColumn(
        "log_" + feature,
        F.log1p(F.col(feature))
    )


LOG_FEATURES = [
    "log_" + feature
    for feature in FEATURES
]


# ============================================================
# VECTOR ASSEMBLY
# ============================================================

assembler = VectorAssembler(
    inputCols=LOG_FEATURES,
    outputCol="raw_features"
)

vector_df = assembler.transform(
    student_df
)


# ============================================================
# STANDARDIZATION
# ============================================================

scaler = StandardScaler(
    inputCol="raw_features",
    outputCol="features",
    withStd=True,
    withMean=True
)

scaler_model = scaler.fit(vector_df)

scaled_df = (
    scaler_model
    .transform(vector_df)
    .cache()
)

scaled_df.count()


# ============================================================
# TEST K = 2 TO 6
# ============================================================

evaluator = ClusteringEvaluator(
    featuresCol="features",
    predictionCol="prediction",
    metricName="silhouette",
    distanceMeasure="squaredEuclidean"
)

scores = []

best_score = -1
best_k = None
best_model = None
best_predictions = None


print("\nTesting different numbers of clusters:\n")


for k in range(2, 7):

    kmeans = KMeans(
        k=k,
        seed=42,
        featuresCol="features",
        predictionCol="prediction",
        maxIter=50
    )

    model = kmeans.fit(
        scaled_df
    )

    predictions = model.transform(
        scaled_df
    )

    score = evaluator.evaluate(
        predictions
    )

    scores.append(
        (k, score)
    )

    print(
        f"K = {k} "
        f"| Silhouette Score = "
        f"{score:.4f}"
    )

    if score > best_score:

        best_score = score
        best_k = k
        best_model = model
        best_predictions = predictions


print("\n=========================================")
print(" BEST K-MEANS MODEL")
print("=========================================")

print("Best K:", best_k)

print(
    "Best Silhouette Score:",
    round(best_score, 4)
)


# ============================================================
# CLUSTER SIZE
# ============================================================

print("\nCluster sizes:")

cluster_sizes = (
    best_predictions
    .groupBy("prediction")
    .count()
    .orderBy("prediction")
)

cluster_sizes.show()


# ============================================================
# CLUSTER PROFILE
# ============================================================

profile_df = (
    best_predictions
    .groupBy("prediction")
    .agg(
        F.count("*").alias(
            "student_count"
        ),

        F.avg("total_clicks").alias(
            "avg_total_clicks"
        ),

        F.avg(
            "interaction_records"
        ).alias(
            "avg_interaction_records"
        ),

        F.avg("active_days").alias(
            "avg_active_days"
        ),

        F.avg("activity_types").alias(
            "avg_activity_types"
        ),

        F.avg(
            "avg_clicks_per_activity"
        ).alias(
            "avg_clicks_per_activity"
        ),

        F.avg(
            "max_activity_clicks"
        ).alias(
            "avg_max_activity_clicks"
        )
    )
    .orderBy("prediction")
)


print("\nCluster behaviour profiles:")

profile_df.show(
    truncate=False
)


# ============================================================
# OUTCOME DISTRIBUTION BY CLUSTER
#
# Outcome was NOT used to create clusters.
# We use it only afterwards for interpretation.
# ============================================================

outcome_df = (
    best_predictions
    .groupBy(
        "prediction",
        "final_result"
    )
    .count()
    .orderBy(
        "prediction",
        "final_result"
    )
)


print(
    "\nFinal-result distribution inside each cluster:"
)

outcome_df.show(
    100,
    truncate=False
)


# ============================================================
# SAVE SILHOUETTE SCORES
# ============================================================

with open(
    SCORES_FILE,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow(
        [
            "k",
            "silhouette_score"
        ]
    )

    writer.writerows(scores)


# ============================================================
# SAVE CLUSTER PROFILE
# ============================================================

profile_rows = profile_df.collect()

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
            "avg_total_clicks",
            "avg_interaction_records",
            "avg_active_days",
            "avg_activity_types",
            "avg_clicks_per_activity",
            "avg_max_activity_clicks"
        ]
    )

    for row in profile_rows:

        writer.writerow(
            [
                row["prediction"],
                row["student_count"],
                row["avg_total_clicks"],
                row[
                    "avg_interaction_records"
                ],
                row["avg_active_days"],
                row["avg_activity_types"],
                row[
                    "avg_clicks_per_activity"
                ],
                row[
                    "avg_max_activity_clicks"
                ]
            ]
        )


# ============================================================
# SAVE OUTCOMES
# ============================================================

outcome_rows = outcome_df.collect()

with open(
    OUTCOME_FILE,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow(
        [
            "cluster",
            "final_result",
            "student_count"
        ]
    )

    for row in outcome_rows:

        writer.writerow(
            [
                row["prediction"],
                row["final_result"],
                row["count"]
            ]
        )


# ============================================================
# SAVE STUDENT ASSIGNMENTS
# ============================================================

assignment_rows = (
    best_predictions
    .select(
        "id_student",
        "code_module",
        "code_presentation",
        "final_result",
        "total_clicks",
        "interaction_records",
        "active_days",
        "activity_types",
        "prediction"
    )
    .collect()
)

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
            "code_module",
            "code_presentation",
            "final_result",
            "total_clicks",
            "interaction_records",
            "active_days",
            "activity_types",
            "cluster"
        ]
    )

    for row in assignment_rows:

        writer.writerow(
            [
                row["id_student"],
                row["code_module"],
                row["code_presentation"],
                row["final_result"],
                row["total_clicks"],
                row[
                    "interaction_records"
                ],
                row["active_days"],
                row["activity_types"],
                row["prediction"]
            ]
        )


# ============================================================
# DONE
# ============================================================

print("\nSaved files:")

print(SCORES_FILE)
print(PROFILE_FILE)
print(OUTCOME_FILE)
print(ASSIGNMENTS_FILE)

scaled_df.unpersist()

spark.stop()

print(
    "\nK-MEANS CLUSTERING COMPLETED"
)