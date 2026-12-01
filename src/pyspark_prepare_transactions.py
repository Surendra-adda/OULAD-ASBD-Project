
import os
import sys
import csv

# Configure Python worker
python_path = sys.executable
os.environ["PYSPARK_PYTHON"] = python_path
os.environ["PYSPARK_DRIVER_PYTHON"] = python_path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

spark = (
    SparkSession.builder
    .appName("OULAD_DIC_Transaction_Preparation")
    .master("local[*]")
    .config("spark.pyspark.python", python_path)
    .config("spark.pyspark.driver.python", python_path)
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

# Load processed student activity
activity_path = "data/processed/student_activity.csv"

activity = spark.read.csv(
    activity_path,
    header=True,
    inferSchema=True
)

print("\nOriginal activity records:", activity.count())

# Group activity types for each student-course presentation
transactions = (
    activity
    .groupBy("code_module", "code_presentation", "id_student")
    .agg(
        F.sort_array(
            F.collect_set("activity_type")
        ).alias("activity_items"),
        F.first("final_result").alias("final_result")
    )
)

# Add the outcome as an item in each transaction
transactions = transactions.withColumn(
    "items",
    F.concat(
        F.col("activity_items"),
        F.array(F.concat(F.lit("OUTCOME_"), F.col("final_result")))
    )
)

# Select final transaction fields
transactions = transactions.select(
    "code_module",
    "code_presentation",
    "id_student",
    "items"
)

print("\nPrepared transaction count:", transactions.count())

print("\nTransaction examples:")
transactions.select("items").show(10, truncate=False)

# Count unique items across all transactions
unique_items = (
    transactions
    .select(F.explode("items").alias("item"))
    .distinct()
)

print("\nTotal unique items:", unique_items.count())

print("\nUnique items:")
unique_items.orderBy("item").show(100, truncate=False)

# Validate transaction counts
print("\nTransactions by course outcome:")
transactions.withColumn(
    "outcome",
    F.expr("filter(items, x -> startswith(x, 'OUTCOME_'))[0]")
).groupBy("outcome").count().orderBy("outcome").show()

# Save prepared transactions

output_path = "data/processed/dic_transactions.csv"

local_transactions = transactions.select("items").collect()

with open(output_path, "w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow(["transaction_id", "items"])

    for index, row in enumerate(local_transactions, start=1):
        writer.writerow([index, ",".join(row["items"])])

print("\nTransactions saved to:", output_path)
spark.stop()
