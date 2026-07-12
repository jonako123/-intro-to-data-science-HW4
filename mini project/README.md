# CSV Clustering Explorer

A Streamlit app that takes any uploaded CSV, checks it for data-quality issues, scales its
numeric columns, and clusters it with K-Means.

## Pipeline

1. **Upload** a CSV.
2. **Data quality check** — flags missing values, fully duplicated rows, constant columns,
   ID-like columns, numeric-looking text columns (wrong dtype or stray units like `"23.31h"`),
   and outliers (1.5x IQR rule).
3. **Scale** the selected numeric columns with `StandardScaler`.
4. **K-Means** for K = 2..8; plots the elbow curve (inertia) and silhouette scores, and picks
   the best K by silhouette score.
5. **2D PCA scatter** of the clusters at the best K.
6. **Cluster profiling** — a mean-values table per cluster.

Built with: pandas, scikit-learn, matplotlib, Streamlit.

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
streamlit run app.py
```

Then upload a CSV in the browser tab that opens.

## Datasets used for testing

**[AI Impact on Students](https://www.kaggle.com/datasets/laveshjadon/ai-impact-on-students)** (Kaggle),
50,000 rows on student GenAI usage, GPA, and burnout indicators. To fetch it locally:


**`data/CC_GENERAL.csv`** — the classic credit-card customer segmentation dataset (8,950 rows),
widely used as a clustering tutorial dataset. Unlike the dataset above, it has real missing
values (`MINIMUM_PAYMENTS`, `CREDIT_LIMIT`) and an ID column, so it's a better demo of the
data-quality checks actually catching something.
