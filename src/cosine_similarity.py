import os
import sys
import csv
import math

from pyspark.sql import SparkSession
from pyspark.sql import functions as F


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

OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "cosine_similarity_top_pairs.csv"
)

SUMMARY_FILE = os.path.join(
    OUTPUT_DIR,
    "cosine_similarity_summary.csv"
)


python_path = sys.executable

os.environ["PYSPARK_PYTHON"] = python_path
os.environ["PYSPARK_DRIVER_PYTHON"] = python_path


spark = (
    SparkSession.builder
    .appName("OULAD_Cosine_Similarity")
    .master("local[*]")
    .config("spark.pyspark.python", python_path)
    .config("spark.pyspark.driver.python", python_path)
    .config("spark.driver.host", "127.0.0.1")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")


print("\n========================================")
print(" OULAD COSINE SIMILARITY ANALYSIS")
print("========================================\n")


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
# CREATE STUDENT LEVEL PROFILE
# ============================================================

student_df = (
    df.groupBy(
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
        )
    )
    .dropna()
)

print(
    "Unique student profiles:",
    student_df.count()
)


# ============================================================
# LIMIT FOR PAIRWISE COMPARISON
#
# Comparing every student against every other student would
# create hundreds of millions of pairs.
#
# We take a reproducible sample of 2000 students.
# ============================================================

sample_df = (
    student_df
    .orderBy(F.rand(seed=42))
    .limit(2000)
)

rows = sample_df.collect()

print(
    "Students used for similarity analysis:",
    len(rows)
)


# ============================================================
# PREPARE FEATURE VECTORS
# ============================================================

students = []

for row in rows:

    vector = [
        math.log1p(
            float(row["total_clicks"])
        ),
        math.log1p(
            float(row["interaction_records"])
        ),
        math.log1p(
            float(row["active_days"])
        ),
        math.log1p(
            float(row["activity_types"])
        )
    ]

    students.append(
        {
            "id_student": row["id_student"],
            "final_result": row["final_result"],
            "vector": vector
        }
    )


# ============================================================
# COSINE SIMILARITY
# ============================================================

def cosine_similarity(a, b):

    dot_product = sum(
        x * y
        for x, y in zip(a, b)
    )

    norm_a = math.sqrt(
        sum(x * x for x in a)
    )

    norm_b = math.sqrt(
        sum(x * x for x in b)
    )

    if norm_a == 0 or norm_b == 0:
        return 0.0

    return (
        dot_product /
        (norm_a * norm_b)
    )


# ============================================================
# CALCULATE PAIRS
# ============================================================

similar_pairs = []

same_outcome_similarities = []
different_outcome_similarities = []


print("\nCalculating student similarities...")


for i in range(len(students)):

    for j in range(
        i + 1,
        len(students)
    ):

        student_a = students[i]
        student_b = students[j]

        similarity = cosine_similarity(
            student_a["vector"],
            student_b["vector"]
        )

        same_outcome = (
            student_a["final_result"]
            == student_b["final_result"]
        )

        if same_outcome:

            same_outcome_similarities.append(
                similarity
            )

        else:

            different_outcome_similarities.append(
                similarity
            )

        similar_pairs.append(
            (
                similarity,
                student_a["id_student"],
                student_b["id_student"],
                student_a["final_result"],
                student_b["final_result"],
                int(same_outcome)
            )
        )


# ============================================================
# SORT MOST SIMILAR PAIRS
# ============================================================

similar_pairs.sort(
    key=lambda x: x[0],
    reverse=True
)

top_pairs = similar_pairs[:100]


# ============================================================
# SUMMARY
# ============================================================

avg_same = (
    sum(same_outcome_similarities)
    / len(same_outcome_similarities)
)

avg_different = (
    sum(different_outcome_similarities)
    / len(different_outcome_similarities)
)


top_100_same = sum(
    pair[5]
    for pair in top_pairs
)

top_100_same_percent = (
    top_100_same / 100 * 100
)


print("\n========================================")
print(" COSINE SIMILARITY RESULTS")
print("========================================")

print(
    "Total student pairs compared:",
    len(similar_pairs)
)

print(
    "Average similarity - same outcome:",
    round(avg_same, 4)
)

print(
    "Average similarity - different outcome:",
    round(avg_different, 4)
)

print(
    "Top 100 similar pairs with same outcome:",
    top_100_same
)

print(
    "Top 100 same-outcome percentage:",
    round(
        top_100_same_percent,
        2
    ),
    "%"
)


print("\nTop 10 most similar students:\n")


for pair in top_pairs[:10]:

    (
        similarity,
        student1,
        student2,
        result1,
        result2,
        same
    ) = pair

    print(
        f"{student1} ({result1})"
        f" <-> "
        f"{student2} ({result2})"
        f" | Similarity="
        f"{similarity:.4f}"
        f" | Same outcome="
        f"{bool(same)}"
    )


# ============================================================
# SAVE TOP PAIRS
# ============================================================

with open(
    OUTPUT_FILE,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow(
        [
            "similarity",
            "student_1",
            "student_2",
            "result_1",
            "result_2",
            "same_outcome"
        ]
    )

    writer.writerows(
        top_pairs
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
            "students_sampled",
            "pairs_compared",
            "avg_similarity_same_outcome",
            "avg_similarity_different_outcome",
            "top_100_same_outcome_pairs",
            "top_100_same_outcome_percent"
        ]
    )

    writer.writerow(
        [
            len(students),
            len(similar_pairs),
            avg_same,
            avg_different,
            top_100_same,
            top_100_same_percent
        ]
    )


print("\nSaved files:")
print(OUTPUT_FILE)
print(SUMMARY_FILE)


spark.stop()

print(
    "\nCOSINE SIMILARITY COMPLETED"
)