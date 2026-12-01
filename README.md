# OULAD InsightLab

### Advanced Learning Analytics & Data Mining using the Open University Learning Analytics Dataset

An integrated M.Tech data-mining project that investigates how students interact with online learning resources and how those behavioural patterns relate to academic outcomes.

The project combines scalable data preparation, exploratory analytics, frequent-pattern mining, supervised classification, evolutionary computation, clustering, density-based discovery, behavioural similarity analysis, and an interactive Streamlit analytics interface.

## Live Application

**OULAD InsightLab:**  
https://oulad-asbd-project.streamlit.app/

## Project Objective

The project studies a central question:

> **What can student engagement behaviour tell us about academic success, failure and withdrawal?**

Rather than relying on a single algorithm, multiple data-mining approaches are applied to the same learning-analytics problem. Each technique answers a different research question.

## Dataset

The project uses the **Open University Learning Analytics Dataset (OULAD)**.

OULAD contains anonymised information describing:

- students,
- course modules,
- course presentations,
- assessments,
- registrations,
- learning resources,
- Virtual Learning Environment interactions,
- and final academic outcomes.

The final outcomes used in this project are:

- Distinction
- Pass
- Fail
- Withdrawn

### Processed data used by the project

The main processed datasets contain:

| Dataset | Records | Purpose |
|---|---:|---|
| Student outcomes | 32,593 | Student-course final outcomes |
| Student activity | 240,357 | Aggregated VLE activity records |
| Daily activity | 53,079 | Daily engagement summaries |
| Mining transactions | 29,228 | Student-course activity transactions |

The original OULAD interaction file `studentVle.csv` is more than 400 MB and is intentionally excluded from this repository.

To reproduce preprocessing from the raw data, download OULAD separately from its official source and place the files under `data/raw/`.

## Complete Analytics Pipeline

The project follows this workflow:

```text
Raw OULAD
   ↓
Data preparation and aggregation
   ↓
Exploratory Data Analysis
   ↓
Student activity transactions
   ↓
Frequent-pattern mining
   ├── Apriori
   ├── FP-Growth
   └── Dynamic Itemset Counting
   ↓
Outcome classification
   ├── Decision Tree
   ├── Logistic Regression
   └── Genetic Algorithm
   ↓
Student segmentation
   ├── K-Means
   └── DBSCAN
   ↓
Behavioural similarity
   └── Cosine Similarity
   ↓
Cross-method interpretation
   ↓
Interactive Streamlit dashboard
```

# 1. Data Preparation and Exploratory Analysis

Raw OULAD interaction records are transformed into student-course activity summaries.

The preprocessing pipeline connects VLE interactions with activity metadata and produces features such as:

- total clicks,
- interaction records,
- active days,
- activity types,
- average clicks per activity,
- maximum activity clicks.

PySpark is used in the end-semester extension for scalable transaction preparation and clustering workflows.

The analysis distinguishes carefully between:

- student-course outcome records,
- student-course-activity records,
- daily activity records,
- and mining transactions.

These counts represent different units of analysis and should not be interpreted as competing counts of unique students.

# 2. Frequent-Pattern Mining

## Apriori

Apriori searches activity transactions for frequent item combinations using candidate generation and pruning.

Recorded settings include:

- Transactions: **29,228**
- Encoded items: **24**
- Minimum support: **2%**
- Minimum confidence: **25%**

The recorded experiment produced:

**41,319 frequent itemsets**

## FP-Growth

FP-Growth mines frequent patterns using an FP-tree without repeatedly generating the candidate sets required by Apriori.

It produced the same recorded number of frequent itemsets:

**41,319**

### Runtime comparison

Recorded three-run mean runtimes:

| Algorithm | Mean runtime |
|---|---:|
| Apriori | ~6.219 s |
| FP-Growth | ~0.430 s |

FP-Growth was approximately:

**14.46× faster**

in this recorded benchmark.

Runtime results depend on hardware, implementation, thresholds and transaction encoding.

## Association Rules

The project interprets association rules using:

### Support

The fraction of all transactions containing an itemset.

### Confidence

The probability of observing the consequent among transactions containing the antecedent.

### Lift

The strength of an association relative to the consequent's baseline occurrence.

A lift greater than 1 indicates positive association but **does not establish causality**.

An example recorded rule is:

```text
folder, quiz, url → Pass
```

with approximately:

- Support: 4.92%
- Confidence: 74.86%
- Lift: 1.77

These results indicate co-occurrence relationships, not proof that using a particular learning resource causes a student to pass.

# 3. Dynamic Itemset Counting

Dynamic Itemset Counting (DIC) was implemented as an Apriori-family extension.

Unlike standard Apriori, DIC can introduce candidates while database scanning is still in progress.

Because full-scale DIC produced a very large active candidate population, correctness was independently tested using a controlled experiment.

### Validation experiment

- Transactions: **100**
- Minimum support count: **10**
- Minimum support: **10%**

Results:

| Method | Frequent itemsets |
|---|---:|
| DIC | 217 |
| Independent exact counting | 217 |

**Validation result: PASSED**

The two methods produced the same set of **217 frequent itemsets**.

The project therefore reports DIC as a correctness-validated experiment rather than incorrectly presenting an incomplete full-dataset run as final output.

# 4. Classification

## Original Binary Classification Experiment

The original supervised classification experiment grouped outcomes into:

**Positive class**

```text
Pass + Distinction
```

**Negative class**

```text
Fail + Withdrawn
```

A student-grouped train/test split was used to reduce student leakage between partitions.

Recorded results:

| Model | Accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Majority baseline | 52.20% | 52.20% | 100.00% | 68.60% |
| Decision Tree | **82.26%** | 79.32% | **89.31%** | **84.02%** |
| Logistic Regression | 78.23% | **83.73%** | 72.37% | 77.64% |

The Decision Tree produced the strongest recorded F1 and accuracy.

These models use course-level aggregated features. Therefore this is a **retrospective classification experiment**, not yet a validated early-warning prediction system.

# 5. Genetic Algorithm Classifier

The end-semester extension introduces evolutionary computation through a Genetic Algorithm classifier.

Each chromosome represents model weights for the four final outcomes:

- Distinction
- Pass
- Fail
- Withdrawn

The Genetic Algorithm uses:

- population-based search,
- tournament selection,
- arithmetic crossover,
- mutation,
- elitism,
- macro-F1 fitness.

### Configuration

- Population size: 50
- Generations: 40
- Train/validation/test split: approximately 70/15/15

Best validation fitness improved from:

**0.3758 → 0.4459**

### Test results

| Metric | Result |
|---|---:|
| Accuracy | **50.27%** |
| Macro Precision | 43.61% |
| Macro Recall | 43.27% |
| Macro F1 | **43.25%** |

Class-wise F1 scores:

| Outcome | F1 |
|---|---:|
| Distinction | 29.14% |
| Pass | **64.91%** |
| Fail | 30.27% |
| Withdrawn | 48.69% |

The Genetic Algorithm successfully improved its population across generations, but the selected representation was less effective than the earlier Decision Tree.

The GA experiment predicts four classes, whereas the earlier Decision Tree and Logistic Regression experiment is binary. Their accuracy values therefore should not be treated as a perfectly controlled direct leaderboard.

# 6. K-Means Clustering

K-Means was used to discover natural student-engagement groups without using final outcomes during cluster formation.

Student features were log-transformed and standardised.

Values of K from 2 to 6 were evaluated using silhouette score.

Recorded scores:

| K | Silhouette |
|---:|---:|
| 2 | **0.7117** |
| 3 | 0.6470 |
| 4 | 0.5953 |
| 5 | 0.5559 |
| 6 | 0.5164 |

The best solution was:

**K = 2**

### High-engagement cluster

- Students: 20,282
- Average clicks: 1,888.88
- Average interactions: 501.45
- Average active days: 252.99

### Low-engagement cluster

- Students: 8,946
- Average clicks: 144.74
- Average interactions: 54.20
- Average active days: 30.54

Approximately **87% of the low-engagement cluster were Fail or Withdrawn**.

This indicates a strong relationship between overall engagement level and academic-risk structure.

# 7. DBSCAN

DBSCAN was used to identify density-based behavioural groups and potential outliers.

The experiment tested several Eps values with:

```text
MinPts = 10
```

The selected configuration was:

- Eps: **0.90**
- MinPts: **10**
- Clusters: **2**
- Silhouette score: **0.6327**

DBSCAN identified a particularly important subgroup of:

**316 extremely low-engagement students**

with averages of approximately:

- 2.32 clicks,
- 1.45 interactions,
- 1.40 active days,
- 1 activity type.

Their outcomes were:

| Outcome | Students |
|---|---:|
| Withdrawn | 224 |
| Fail | 91 |
| Pass | 1 |
| Distinction | 0 |

Therefore:

**315 of 316 students — 99.68% — either failed or withdrew.**

This is the strongest student-risk signal discovered in the project.

It should be interpreted as an association, not proof that low platform activity directly causes academic failure.

# 8. Cosine Similarity

Cosine similarity was used to determine whether students with similar proportional engagement behaviour also achieve similar final outcomes.

A reproducible sample of:

**2,000 students**

generated:

**1,999,000 student-pair comparisons**

Results:

| Pair type | Mean cosine similarity |
|---|---:|
| Same final outcome | 0.9972 |
| Different final outcome | 0.9952 |

Among the 100 most similar student pairs:

**47% shared the same final outcome.**

The difference between same-outcome and different-outcome similarity is very small.

Therefore:

> Similar engagement behaviour does not necessarily imply the same academic outcome.

This complements the clustering analysis. Engagement **level** is strongly associated with risk, while the proportional **shape** of behaviour alone has relatively weak outcome discrimination.

# Main Research Findings

The complete project provides several complementary findings.

### 1. Engagement level is strongly related to academic outcome

K-Means found a clearly separated low-engagement population in which approximately 87% of students failed or withdrew.

### 2. Extreme inactivity is the strongest risk signal

DBSCAN identified 316 extremely inactive students, of whom 99.68% failed or withdrew.

### 3. Engagement contains useful predictive information

The recorded Decision Tree achieved 82.26% binary-classification accuracy.

### 4. Frequent behaviour combinations can be discovered efficiently

Apriori and FP-Growth returned matching frequent-itemset results, while FP-Growth was substantially faster in the recorded benchmark.

### 5. Evolutionary optimisation can learn from engagement features

The Genetic Algorithm improved fitness over successive generations, although its four-class classification performance remained moderate.

### 6. Behavioural similarity is not equivalent to outcome similarity

Students can have nearly identical proportional engagement profiles and still receive different final outcomes.

# Central Conclusion

> **Student engagement is a powerful academic-risk signal, especially when activity becomes extremely low, but engagement behaviour alone does not completely determine academic outcome.**

A practical future application would be an early-warning learning-analytics system that monitors student engagement during the course and identifies unusually inactive students for timely academic support.

Such a system would require time-bounded features, prospective validation, fairness assessment and appropriate human oversight before deployment.

# Interactive Dashboard

The Streamlit interface integrates the complete project into the following research sections:

1. Overview
2. Data & implementation
3. Exploratory analysis
4. Association mining
5. Classification
6. DIC & evolutionary computing
7. Clustering
8. Similarity analysis
9. Dataset explorer
10. Research synthesis

Each section connects:

```text
Research Question
      ↓
Method
      ↓
Parameters / Input
      ↓
Result
      ↓
Visualisation
      ↓
Discovery
      ↓
Limitation
```

# Repository Structure

```text
OULAD_ASBD_Project/
│
├── dashboard/
│   └── app.py
│
├── data/
│   ├── raw/
│   │   └── README / locally downloaded OULAD files
│   │
│   └── processed/
│       ├── student_outcomes.csv
│       ├── student_activity.csv
│       ├── daily_activity.csv
│       └── saved end-semester analysis results
│
├── outputs/
│   └── summarized mining and classification results
│
├── src/
│   └── preprocessing and analysis scripts
│
├── requirements.txt
├── requirements-analysis.txt
├── .gitignore
└── README.md
```

# Running the Dashboard Locally

Clone the repository:

```bash
git clone https://github.com/Surendra-adda/OULAD-ASBD-Project.git
cd OULAD-ASBD-Project
```

Create a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the deployment dependencies:

```bash
pip install -r requirements.txt
```

Run the dashboard:

```bash
streamlit run dashboard/app.py
```

# Reproducing the Analysis

The deployed dashboard uses saved processed results and therefore does not need the large raw OULAD files.

To reproduce the complete analysis:

1. Download OULAD from the official source.
2. Place the raw CSV files under `data/raw/`.
3. Create and activate a Python environment.
4. Install:

```bash
pip install -r requirements-analysis.txt
```

5. Run the required scripts under `src/`.

The analysis scripts cover data preparation, association mining, classification, DIC validation, Genetic Algorithm classification, K-Means, DBSCAN and cosine similarity.

# Technologies

- Python
- PySpark
- pandas
- NumPy
- scikit-learn
- mlxtend
- Streamlit
- Plotly
- Matplotlib

# Limitations

The results should be interpreted with the following limitations:

- The analyses describe historical OULAD data and may not generalise to every educational setting.
- Association rules and clusters show relationships, not causation.
- Most engagement features are aggregated over the complete course and therefore are retrospective.
- The binary classifiers and four-class Genetic Algorithm solve different prediction tasks.
- DIC correctness was validated on a controlled sample rather than presented as an incomplete full-scale run.
- DBSCAN results depend on feature scaling and density parameters.
- Cosine similarity values are highly concentrated because engagement features are strongly aligned.
- Click counts represent platform interactions and are not a direct measure of learning quality.
- Any operational student-risk system would require prospective validation, fairness analysis and human oversight.

# Dataset Citation

Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2017).  
**Open University Learning Analytics Dataset.**  
*Scientific Data, 4*, 170171.

DOI: https://doi.org/10.1038/sdata.2017.171

Dataset information:

https://analyse.kmi.open.ac.uk/open_dataset

UCI repository:

https://archive.ics.uci.edu/dataset/349/open+university+learning+analytics+dataset

# Author

**Surendra**

M.Tech Data Mining / Advanced Scalable Big Data Project

Project repository:  
https://github.com/Surendra-adda/OULAD-ASBD-Project

Live dashboard:  
https://oulad-asbd-project.streamlit.app/