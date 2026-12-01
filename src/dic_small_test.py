
import csv
import math
from itertools import combinations
from pathlib import Path

# -----------------------------------------
# SETTINGS
# -----------------------------------------

ROOT = Path(__file__).resolve().parent.parent
INPUT = ROOT / "data" / "processed" / "dic_transactions.csv"

SAMPLE_SIZE = 100
MIN_SUPPORT = 0.10
BLOCK_SIZE = 20
MAX_ITEMSET_SIZE = 3

# -----------------------------------------
# LOAD SMALL SAMPLE
# -----------------------------------------

transactions = []

with open(INPUT, newline="", encoding="utf-8") as file:
    reader = csv.DictReader(file)

    for row in reader:
        items = frozenset(
            item.strip()
            for item in row["items"].split(",")
            if item.strip()
        )
        transactions.append(items)

        if len(transactions) >= SAMPLE_SIZE:
            break

N = len(transactions)
threshold = math.ceil(N * MIN_SUPPORT)

print("Transactions:", N)
print("Minimum support count:", threshold)

# -----------------------------------------
# INITIALIZE DIC
# -----------------------------------------

all_items = sorted(set().union(*transactions))

# DC: dashed circle
# DS: dashed square
# SC: solid circle
# SS: solid square

candidates = {
    (item,): {
        "count": 0,
        "processed": 0,
        "state": "DC"
    }
    for item in all_items
}


def generate_candidates():
    frequent = {
        itemset
        for itemset, info in candidates.items()
        if info["state"] in ("DS", "SS")
    }

    new = set()

    for size in range(1, MAX_ITEMSET_SIZE):
        level = sorted(
            itemset for itemset in frequent
            if len(itemset) == size
        )

        for left, right in combinations(level, 2):
            if left[:-1] != right[:-1]:
                continue

            candidate = tuple(sorted(set(left) | set(right)))

            if len(candidate) != size + 1:
                continue

            if candidate in candidates:
                continue

            if all(
                subset in frequent
                for subset in combinations(candidate, size)
            ):
                new.add(candidate)

    return sorted(new)


# -----------------------------------------
# DIC BLOCK PROCESSING
# -----------------------------------------

pointer = 0
iteration = 0

while True:
    active = [
        itemset
        for itemset, info in candidates.items()
        if info["state"] in ("DC", "DS")
    ]

    if not active:
        break

    iteration += 1
    end = min(pointer + BLOCK_SIZE, N)
    block = transactions[pointer:end]

    for itemset in active:
        info = candidates[itemset]
        itemset_set = set(itemset)

        info["count"] += sum(
            itemset_set.issubset(transaction)
            for transaction in block
        )

        info["processed"] += len(block)

        if info["count"] >= threshold:
            info["state"] = "DS"

        if info["processed"] >= N:
            info["state"] = (
                "SS" if info["count"] >= threshold else "SC"
            )

    for candidate in generate_candidates():
        candidates[candidate] = {
            "count": 0,
            "processed": 0,
            "state": "DC"
        }

    print(
        f"Iteration {iteration}: "
        f"Candidates={len(candidates)}, "
        f"Confirmed frequent="
        f"{sum(v['state'] == 'SS' for v in candidates.values())}"
    )

    pointer = 0 if end == N else end


# -----------------------------------------
# VALIDATE AGAINST EXACT COUNTS
# -----------------------------------------

dic_results = {
    itemset: info["count"]
    for itemset, info in candidates.items()
    if info["state"] == "SS"
}

exact_results = {}

for size in range(1, MAX_ITEMSET_SIZE + 1):
    for itemset in combinations(all_items, size):
        count = sum(
            set(itemset).issubset(transaction)
            for transaction in transactions
        )

        if count >= threshold:
            exact_results[itemset] = count

print("\n========== VALIDATION ==========")
print("DIC frequent itemsets:", len(dic_results))
print("Exact frequent itemsets:", len(exact_results))

if dic_results == exact_results:
    print("VALIDATION PASSED")
else:
    print("VALIDATION FAILED")

    missing = set(exact_results) - set(dic_results)
    extra = set(dic_results) - set(exact_results)

    wrong_counts = [
        itemset
        for itemset in set(dic_results) & set(exact_results)
        if dic_results[itemset] != exact_results[itemset]
    ]

    print("Missing itemsets:", len(missing))
    print("Extra itemsets:", len(extra))
    print("Incorrect counts:", len(wrong_counts))

print("\nTest completed.")
