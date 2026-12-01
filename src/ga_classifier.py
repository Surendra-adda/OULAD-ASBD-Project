import os
import sys
import csv
import random
import math

import numpy as np

from pyspark.sql import SparkSession
from pyspark.sql import functions as F


# ============================================================
# CONFIGURATION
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

METRICS_FILE = os.path.join(
    OUTPUT_DIR,
    "ga_classification_metrics.csv"
)

PREDICTIONS_FILE = os.path.join(
    OUTPUT_DIR,
    "ga_predictions.csv"
)

HISTORY_FILE = os.path.join(
    OUTPUT_DIR,
    "ga_fitness_history.csv"
)

CONFUSION_FILE = os.path.join(
    OUTPUT_DIR,
    "ga_confusion_matrix.csv"
)

WEIGHTS_FILE = os.path.join(
    OUTPUT_DIR,
    "ga_best_weights.csv"
)


# ============================================================
# GA SETTINGS
# ============================================================

RANDOM_SEED = 42

POPULATION_SIZE = 50
GENERATIONS = 40

CROSSOVER_RATE = 0.85
MUTATION_RATE = 0.15
MUTATION_SCALE = 0.20

ELITE_COUNT = 4
TOURNAMENT_SIZE = 3


random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


# ============================================================
# PYSPARK SETUP
# ============================================================

python_path = sys.executable

os.environ["PYSPARK_PYTHON"] = python_path
os.environ["PYSPARK_DRIVER_PYTHON"] = python_path

spark = (
    SparkSession.builder
    .appName("OULAD_GA_Classifier")
    .master("local[*]")
    .config("spark.pyspark.python", python_path)
    .config("spark.pyspark.driver.python", python_path)
    .config("spark.driver.host", "127.0.0.1")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")


print("\n==========================================")
print(" OULAD GENETIC ALGORITHM CLASSIFIER")
print("==========================================\n")


# ============================================================
# 1. LOAD DATA USING PYSPARK
# ============================================================

df = (
    spark.read
    .option("header", True)
    .option("inferSchema", True)
    .csv(INPUT_FILE)
)

print("Original activity rows:", df.count())


# ============================================================
# 2. CREATE ONE RECORD PER STUDENT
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
# 3. FEATURES
# ============================================================

FEATURES = [
    "total_clicks",
    "interaction_records",
    "active_days",
    "activity_types",
    "avg_clicks_per_activity",
    "max_activity_clicks"
]

LABEL_COL = "final_result"


# ============================================================
# 4. COLLECT AGGREGATED FEATURES
# ============================================================

rows = student_df.select(
    "id_student",
    LABEL_COL,
    *FEATURES
).collect()


student_ids = np.array(
    [int(row["id_student"]) for row in rows]
)

labels_text = np.array(
    [row[LABEL_COL] for row in rows]
)

X = np.array(
    [
        [float(row[col]) for col in FEATURES]
        for row in rows
    ],
    dtype=float
)


# ============================================================
# 5. LOG TRANSFORM SKEWED ENGAGEMENT FEATURES
# ============================================================

X = np.log1p(X)


# ============================================================
# 6. LABEL ENCODING
# ============================================================

CLASSES = [
    "Distinction",
    "Pass",
    "Fail",
    "Withdrawn"
]

label_to_index = {
    label: index
    for index, label in enumerate(CLASSES)
}

y = np.array(
    [
        label_to_index[label]
        for label in labels_text
    ],
    dtype=int
)


print("\nOutcome distribution:")

for label in CLASSES:

    count = np.sum(labels_text == label)

    print(
        f"{label:12s}: {count}"
    )


# ============================================================
# 7. STRATIFIED TRAIN / VALIDATION / TEST SPLIT
# ============================================================

train_indices = []
validation_indices = []
test_indices = []


for class_index in range(len(CLASSES)):

    indices = np.where(y == class_index)[0]

    np.random.shuffle(indices)

    n = len(indices)

    train_end = int(n * 0.70)
    validation_end = int(n * 0.85)

    train_indices.extend(
        indices[:train_end]
    )

    validation_indices.extend(
        indices[train_end:validation_end]
    )

    test_indices.extend(
        indices[validation_end:]
    )


train_indices = np.array(train_indices)
validation_indices = np.array(validation_indices)
test_indices = np.array(test_indices)


np.random.shuffle(train_indices)
np.random.shuffle(validation_indices)
np.random.shuffle(test_indices)


X_train = X[train_indices]
y_train = y[train_indices]

X_validation = X[validation_indices]
y_validation = y[validation_indices]

X_test = X[test_indices]
y_test = y[test_indices]


test_student_ids = student_ids[test_indices]


print("\nTraining students:", len(X_train))
print(
    "Validation students:",
    len(X_validation)
)
print("Testing students:", len(X_test))


# ============================================================
# 8. STANDARDIZATION
# ============================================================

mean = X_train.mean(axis=0)

std = X_train.std(axis=0)

std[std == 0] = 1.0


X_train = (X_train - mean) / std

X_validation = (
    X_validation - mean
) / std

X_test = (
    X_test - mean
) / std


# Add bias column
X_train = np.column_stack(
    [X_train, np.ones(len(X_train))]
)

X_validation = np.column_stack(
    [
        X_validation,
        np.ones(len(X_validation))
    ]
)

X_test = np.column_stack(
    [X_test, np.ones(len(X_test))]
)


NUM_FEATURES = X_train.shape[1]

NUM_CLASSES = len(CLASSES)

CHROMOSOME_SIZE = (
    NUM_FEATURES * NUM_CLASSES
)


# ============================================================
# 9. GA CLASSIFIER
#
# Each chromosome contains weights for all four classes.
#
# Prediction:
#
# score = X * weights
#
# highest class score becomes predicted outcome.
# ============================================================

def chromosome_to_weights(chromosome):

    return chromosome.reshape(
        NUM_CLASSES,
        NUM_FEATURES
    )


def predict(chromosome, X_data):

    weights = chromosome_to_weights(
        chromosome
    )

    scores = X_data @ weights.T

    return np.argmax(scores, axis=1)


# ============================================================
# 10. EVALUATION FUNCTIONS
# ============================================================

def confusion_matrix(y_true, y_pred):

    matrix = np.zeros(
        (
            NUM_CLASSES,
            NUM_CLASSES
        ),
        dtype=int
    )

    for actual, predicted in zip(
        y_true,
        y_pred
    ):

        matrix[
            actual,
            predicted
        ] += 1

    return matrix


def classification_metrics(
    y_true,
    y_pred
):

    cm = confusion_matrix(
        y_true,
        y_pred
    )

    total_correct = np.trace(cm)

    accuracy = (
        total_correct /
        np.sum(cm)
    )

    precisions = []
    recalls = []
    f1_scores = []

    for i in range(NUM_CLASSES):

        tp = cm[i, i]

        fp = (
            cm[:, i].sum() - tp
        )

        fn = (
            cm[i, :].sum() - tp
        )

        precision = (
            tp / (tp + fp)
            if tp + fp > 0
            else 0
        )

        recall = (
            tp / (tp + fn)
            if tp + fn > 0
            else 0
        )

        f1 = (
            2 * precision * recall
            / (precision + recall)
            if precision + recall > 0
            else 0
        )

        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)

    return {
        "accuracy": accuracy,
        "macro_precision": np.mean(
            precisions
        ),
        "macro_recall": np.mean(
            recalls
        ),
        "macro_f1": np.mean(
            f1_scores
        ),
        "per_class_precision": precisions,
        "per_class_recall": recalls,
        "per_class_f1": f1_scores,
        "confusion_matrix": cm
    }


# ============================================================
# 11. FITNESS FUNCTION
# ============================================================

def fitness(chromosome):

    predictions = predict(
        chromosome,
        X_validation
    )

    metrics = classification_metrics(
        y_validation,
        predictions
    )

    # Macro F1 gives all four outcomes importance,
    # even when class sizes are different.
    return metrics["macro_f1"]


# ============================================================
# 12. INITIAL POPULATION
# ============================================================

population = np.random.normal(
    loc=0.0,
    scale=1.0,
    size=(
        POPULATION_SIZE,
        CHROMOSOME_SIZE
    )
)


# ============================================================
# 13. TOURNAMENT SELECTION
# ============================================================

def tournament_selection(
    population,
    fitness_values
):

    candidates = np.random.choice(
        len(population),
        size=TOURNAMENT_SIZE,
        replace=False
    )

    best_index = max(
        candidates,
        key=lambda i: fitness_values[i]
    )

    return population[
        best_index
    ].copy()


# ============================================================
# 14. CROSSOVER
# ============================================================

def crossover(
    parent1,
    parent2
):

    if (
        random.random()
        > CROSSOVER_RATE
    ):

        return (
            parent1.copy(),
            parent2.copy()
        )

    alpha = np.random.random(
        CHROMOSOME_SIZE
    )

    child1 = (
        alpha * parent1
        + (1 - alpha) * parent2
    )

    child2 = (
        alpha * parent2
        + (1 - alpha) * parent1
    )

    return child1, child2


# ============================================================
# 15. MUTATION
# ============================================================

def mutate(chromosome):

    mutation_mask = (
        np.random.random(
            CHROMOSOME_SIZE
        )
        < MUTATION_RATE
    )

    mutation_values = np.random.normal(
        0,
        MUTATION_SCALE,
        CHROMOSOME_SIZE
    )

    chromosome[
        mutation_mask
    ] += mutation_values[
        mutation_mask
    ]

    return chromosome


# ============================================================
# 16. RUN GENETIC ALGORITHM
# ============================================================

history = []

best_chromosome = None
best_fitness = -1


print(
    "\nStarting Genetic Algorithm..."
)


for generation in range(
    1,
    GENERATIONS + 1
):

    fitness_values = np.array(
        [
            fitness(chromosome)
            for chromosome in population
        ]
    )

    order = np.argsort(
        fitness_values
    )[::-1]

    generation_best = (
        fitness_values[order[0]]
    )

    generation_average = (
        np.mean(fitness_values)
    )

    if (
        generation_best
        > best_fitness
    ):

        best_fitness = (
            generation_best
        )

        best_chromosome = (
            population[
                order[0]
            ].copy()
        )

    history.append(
        (
            generation,
            generation_best,
            generation_average,
            best_fitness
        )
    )

    print(
        f"Generation {generation:02d}"
        f" | Best F1: "
        f"{generation_best:.4f}"
        f" | Average F1: "
        f"{generation_average:.4f}"
        f" | Overall Best: "
        f"{best_fitness:.4f}"
    )

    # ----------------------------
    # ELITISM
    # ----------------------------

    new_population = [
        population[i].copy()
        for i in order[
            :ELITE_COUNT
        ]
    ]

    # ----------------------------
    # CREATE NEXT GENERATION
    # ----------------------------

    while (
        len(new_population)
        < POPULATION_SIZE
    ):

        parent1 = tournament_selection(
            population,
            fitness_values
        )

        parent2 = tournament_selection(
            population,
            fitness_values
        )

        child1, child2 = crossover(
            parent1,
            parent2
        )

        child1 = mutate(child1)
        child2 = mutate(child2)

        new_population.append(
            child1
        )

        if (
            len(new_population)
            < POPULATION_SIZE
        ):

            new_population.append(
                child2
            )

    population = np.array(
        new_population
    )


# ============================================================
# 17. FINAL TEST EVALUATION
# ============================================================

test_predictions = predict(
    best_chromosome,
    X_test
)

metrics = classification_metrics(
    y_test,
    test_predictions
)


print(
    "\n=========================================="
)
print(" FINAL GA TEST RESULTS")
print(
    "=========================================="
)

print(
    f"Accuracy       : "
    f"{metrics['accuracy']:.4f}"
)

print(
    f"Macro Precision: "
    f"{metrics['macro_precision']:.4f}"
)

print(
    f"Macro Recall   : "
    f"{metrics['macro_recall']:.4f}"
)

print(
    f"Macro F1       : "
    f"{metrics['macro_f1']:.4f}"
)


# ============================================================
# 18. CLASS-WISE RESULTS
# ============================================================

print("\nClass-wise performance:")

for i, label in enumerate(
    CLASSES
):

    print(
        f"{label:12s} "
        f"| Precision: "
        f"{metrics['per_class_precision'][i]:.4f} "
        f"| Recall: "
        f"{metrics['per_class_recall'][i]:.4f} "
        f"| F1: "
        f"{metrics['per_class_f1'][i]:.4f}"
    )


# ============================================================
# 19. CONFUSION MATRIX
# ============================================================

cm = metrics[
    "confusion_matrix"
]

print("\nConfusion Matrix:")
print(
    "Rows = Actual, "
    "Columns = Predicted\n"
)

print(
    "               "
    + " ".join(
        f"{label[:5]:>7}"
        for label in CLASSES
    )
)

for i, label in enumerate(
    CLASSES
):

    print(
        f"{label[:12]:12s}"
        + " ".join(
            f"{value:7d}"
            for value in cm[i]
        )
    )


# ============================================================
# 20. SAVE OVERALL METRICS
# ============================================================

with open(
    METRICS_FILE,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow(
        [
            "algorithm",
            "accuracy",
            "macro_precision",
            "macro_recall",
            "macro_f1"
        ]
    )

    writer.writerow(
        [
            "Genetic Algorithm",
            metrics["accuracy"],
            metrics[
                "macro_precision"
            ],
            metrics[
                "macro_recall"
            ],
            metrics["macro_f1"]
        ]
    )


# ============================================================
# 21. SAVE GA FITNESS HISTORY
# ============================================================

with open(
    HISTORY_FILE,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow(
        [
            "generation",
            "best_fitness",
            "average_fitness",
            "overall_best_fitness"
        ]
    )

    writer.writerows(history)


# ============================================================
# 22. SAVE CONFUSION MATRIX
# ============================================================

with open(
    CONFUSION_FILE,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow(
        ["actual"] + CLASSES
    )

    for i, label in enumerate(
        CLASSES
    ):

        writer.writerow(
            [label] + list(cm[i])
        )


# ============================================================
# 23. SAVE PREDICTIONS
# ============================================================

with open(
    PREDICTIONS_FILE,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow(
        [
            "id_student",
            "actual_result",
            "predicted_result",
            "correct"
        ]
    )

    for student_id, actual, predicted in zip(
        test_student_ids,
        y_test,
        test_predictions
    ):

        writer.writerow(
            [
                student_id,
                CLASSES[actual],
                CLASSES[predicted],
                int(actual == predicted)
            ]
        )


# ============================================================
# 24. SAVE BEST CHROMOSOME WEIGHTS
# ============================================================

best_weights = (
    chromosome_to_weights(
        best_chromosome
    )
)

with open(
    WEIGHTS_FILE,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.writer(file)

    writer.writerow(
        [
            "outcome",
            *FEATURES,
            "bias"
        ]
    )

    for i, label in enumerate(
        CLASSES
    ):

        writer.writerow(
            [
                label,
                *best_weights[i]
            ]
        )


print(
    "\nFiles saved:"
)

print(METRICS_FILE)
print(PREDICTIONS_FILE)
print(HISTORY_FILE)
print(CONFUSION_FILE)
print(WEIGHTS_FILE)


spark.stop()

print(
    "\nGA CLASSIFICATION COMPLETED"
)