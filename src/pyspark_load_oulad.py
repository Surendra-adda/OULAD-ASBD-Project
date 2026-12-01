
import os
import sys

# Configure Python worker
python_path = sys.executable
os.environ["PYSPARK_PYTHON"] = python_path
os.environ["PYSPARK_DRIVER_PYTHON"] = python_path

from pyspark.sql import SparkSession

# Start Spark
spark = (
    SparkSession.builder
    .appName("OULAD_Data_Inspection")
    .master("local[*]")
    .config("spark.pyspark.python", python_path)
    .config("spark.pyspark.driver.python", python_path)
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

# Dataset paths
outcomes_path = "data/processed/student_outcomes.csv"
activity_path = "data/processed/student_activity.csv"
daily_path = "data/processed/daily_activity.csv"

# Load CSV files
outcomes = spark.read.csv(
    outcomes_path, header=True, inferSchema=True
)

activity = spark.read.csv(
    activity_path, header=True, inferSchema=True
)

daily = spark.read.csv(
    daily_path, header=True, inferSchema=True
)

# Inspect datasets
datasets = {
    "Student Outcomes": outcomes,
    "Student Activity": activity,
    "Daily Activity": daily
}

for name, df in datasets.items():
    print(f"\n{'=' * 60}")
    print(name)
    print("=" * 60)

    print("Rows:", df.count())
    print("Columns:", len(df.columns))
    print("Column names:", df.columns)

    df.printSchema()

    print("First 5 records:")
    df.show(5, truncate=False)

spark.stop()
