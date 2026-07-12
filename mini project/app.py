"""
Streamlit mini-project: Upload any CSV, cluster it with K-Means, and inspect the result.

Pipeline:
    1. Upload CSV
    2. Data-quality report (missing values, duplicates, constant columns, mixed types, outliers)
    3. Scale numeric columns
    4. Run K-Means over a user-chosen K range, plot elbow (inertia) curve and silhouette scores
    5. Let the user pick K (defaulting to the best K by silhouette score) and show its 2D PCA scatter
    6. Profile each cluster with a mean-values table
"""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="CSV Clustering Explorer", layout="wide")
st.title("CSV Clustering Explorer")
st.caption("Upload a CSV, and the app scales its numeric columns, finds a good K with K-Means, "
           "and profiles the resulting clusters.")


# ---------------------------------------------------------------------------
# Data quality report
# ---------------------------------------------------------------------------
def find_id_like_columns(df: pd.DataFrame) -> list:
    """Columns that are near-unique per row and not a float (continuous measurements
    like a balance are naturally near-unique too, but are real clustering signal)."""
    n = len(df)
    if n == 0:
        return []
    return [c for c in df.columns if df[c].dtype.kind != "f" and df[c].nunique(dropna=True) / n > 0.98]


def data_quality_report(df: pd.DataFrame) -> None:
    st.subheader("Data quality check")

    issues_found = False
    id_like_cols = find_id_like_columns(df)

    # Missing values
    missing = df.isna().sum()
    missing = missing[missing > 0]
    if missing.empty:
        st.success("No missing values found.")
    else:
        issues_found = True
        st.warning(f"Missing values found in {len(missing)} column(s).")
        missing_pct = (missing / len(df) * 100).round(2)
        st.dataframe(
            pd.DataFrame({"missing_count": missing, "missing_pct": missing_pct})
            .sort_values("missing_count", ascending=False)
        )

    # Fully duplicated rows
    dup_count = df.duplicated().sum()
    if dup_count == 0:
        st.success("No fully duplicated rows found.")
    else:
        issues_found = True
        st.warning(f"{dup_count} fully duplicated row(s) found.")

    # Constant columns (zero variance / single unique value) - useless for clustering
    constant_cols = [c for c in df.columns if df[c].nunique(dropna=True) <= 1]
    if constant_cols:
        issues_found = True
        st.warning(f"Constant column(s) with a single unique value (won't help clustering): {constant_cols}")

    # Columns that look numeric but are stored as text (mixed/inconsistent typing,
    # including numbers with stray symbols or units such as "23.31h")
    suspect_numeric_as_text = []
    suspect_mixed_units = []
    for c in df.select_dtypes(include="object").columns:
        if c in id_like_cols:
            continue
        sample = df[c].dropna().astype(str)
        if sample.empty:
            continue
        looks_numeric = pd.to_numeric(sample, errors="coerce").notna().mean()
        if looks_numeric > 0.9:
            suspect_numeric_as_text.append(c)
            continue
        stripped = sample.str.replace(r"[^0-9.\-+eE]", "", regex=True)
        looks_numeric_stripped = pd.to_numeric(stripped, errors="coerce").notna().mean()
        if looks_numeric_stripped > 0.9:
            suspect_mixed_units.append(c)
    if suspect_numeric_as_text:
        issues_found = True
        st.warning(f"Column(s) stored as text but fully numeric (wrong dtype): {suspect_numeric_as_text}")
    if suspect_mixed_units:
        issues_found = True
        st.warning(
            f"Column(s) that look numeric but carry stray symbols or units "
            f"(e.g. '23.31h'), causing inconsistent formatting: {suspect_mixed_units}"
        )

    # ID-like columns (near-unique per row) - not useful as clustering features.
    if id_like_cols:
        st.info(f"ID-like column(s) detected (near-unique per row), likely not useful for clustering: {id_like_cols}")

    # Outliers in numeric columns via IQR rule
    numeric_df = df.select_dtypes(include=np.number)
    outlier_summary = {}
    for c in numeric_df.columns:
        col = numeric_df[c].dropna()
        if col.empty:
            continue
        q1, q3 = col.quantile(0.25), col.quantile(0.75)
        iqr = q3 - q1
        if iqr == 0:
            continue
        lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = ((col < lower) | (col > upper)).sum()
        if n_out > 0:
            outlier_summary[c] = n_out
    if outlier_summary:
        issues_found = True
        st.warning("Possible outliers detected (outside 1.5x IQR):")
        st.dataframe(
            pd.DataFrame.from_dict(outlier_summary, orient="index", columns=["outlier_count"])
            .sort_values("outlier_count", ascending=False)
        )
    else:
        st.success("No extreme outliers detected (1.5x IQR rule) in numeric columns.")

    if not issues_found:
        st.success("Dataset looks clean overall: no missing values, duplicates, constant columns, or outliers found.")


# ---------------------------------------------------------------------------
# Clustering pipeline
# ---------------------------------------------------------------------------
SILHOUETTE_SAMPLE_SIZE = 5000  # silhouette_score is O(n^2); sample for large datasets to stay responsive


def run_clustering(numeric_df: pd.DataFrame, k_min: int, k_max: int):
    scaler = StandardScaler()
    X = scaler.fit_transform(numeric_df)
    silhouette_sample = X.shape[0] if X.shape[0] <= SILHOUETTE_SAMPLE_SIZE else SILHOUETTE_SAMPLE_SIZE

    ks = list(range(k_min, k_max + 1))
    inertias = []
    silhouettes = []
    labels_by_k = {}
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(X)
        inertias.append(km.inertia_)
        silhouettes.append(
            silhouette_score(X, labels, sample_size=silhouette_sample, random_state=42)
        )
        labels_by_k[k] = labels

    best_k = ks[int(np.argmax(silhouettes))]
    return X, ks, inertias, silhouettes, best_k, labels_by_k


uploaded_file = st.file_uploader("Upload a CSV file", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    st.subheader("Preview")
    st.dataframe(df.head())
    st.caption(f"{df.shape[0]} rows x {df.shape[1]} columns")

    data_quality_report(df)

    numeric_df = df.select_dtypes(include=np.number).dropna()
    dropped_rows = len(df) - len(numeric_df)

    id_like_cols = [c for c in find_id_like_columns(df) if c in numeric_df.columns]

    st.subheader("Clustering setup")
    numeric_cols = numeric_df.columns.tolist()
    if len(numeric_cols) < 2:
        st.error("Need at least 2 numeric columns to run PCA + K-Means. This dataset doesn't have enough.")
    else:
        default_cols = [c for c in numeric_cols if c not in id_like_cols] or numeric_cols
        selected_cols = st.multiselect("Numeric columns to use for clustering", numeric_cols, default=default_cols)
        if id_like_cols:
            st.caption(f"ID-like column(s) excluded from the default selection: {id_like_cols}")
        if dropped_rows > 0:
            st.info(f"{dropped_rows} row(s) with missing values in numeric columns were dropped before clustering.")

        if len(selected_cols) < 2:
            st.error("Select at least 2 numeric columns.")
        elif len(numeric_df) < 4:
            st.error("Need at least 4 rows (after dropping missing values) to try a range of K.")
        else:
            max_possible_k = min(20, len(numeric_df) - 1)
            k_col1, k_col2 = st.columns(2)
            with k_col1:
                k_min = st.number_input("Minimum K", min_value=2, max_value=max_possible_k - 1, value=2)
            with k_col2:
                k_max = st.number_input(
                    "Maximum K", min_value=k_min + 1, max_value=max_possible_k, value=min(8, max_possible_k)
                )

            with st.spinner(f"Running K-Means for K = {k_min}..{k_max}..."):
                X, ks, inertias, silhouettes, best_k, labels_by_k = run_clustering(
                    numeric_df[selected_cols], k_min, k_max
                )

            st.subheader("Choosing K")
            col1, col2 = st.columns(2)
            with col1:
                fig, ax = plt.subplots()
                ax.plot(ks, inertias, marker="o")
                ax.set_xlabel("K")
                ax.set_ylabel("Inertia")
                ax.set_title("Elbow curve")
                st.pyplot(fig)
            with col2:
                fig, ax = plt.subplots()
                ax.plot(ks, silhouettes, marker="o", color="darkorange")
                ax.set_xlabel("K")
                ax.set_ylabel("Silhouette score")
                ax.set_title("Silhouette scores")
                st.pyplot(fig)

            st.info(f"Best K by silhouette score: {best_k}")
            chosen_k = st.selectbox("K to use for the results below", ks, index=ks.index(best_k))
            chosen_labels = labels_by_k[chosen_k]

            st.subheader(f"2D PCA scatter (K = {chosen_k})")
            pca = PCA(n_components=2, random_state=42)
            coords = pca.fit_transform(X)
            fig, ax = plt.subplots()
            scatter = ax.scatter(coords[:, 0], coords[:, 1], c=chosen_labels, cmap="tab10", s=20)
            ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)")
            ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)")
            legend = ax.legend(*scatter.legend_elements(), title="Cluster")
            ax.add_artist(legend)
            st.pyplot(fig)

            st.subheader(f"Cluster profiles (mean values, K = {chosen_k})")
            profile_df = numeric_df[selected_cols].copy()
            profile_df["cluster"] = chosen_labels
            sizes = profile_df["cluster"].value_counts().sort_index()
            means = profile_df.groupby("cluster").mean()
            means.insert(0, "n_rows", sizes)

            st.caption(
                "Cell color shows each feature's z-score across clusters (red = above average, "
                "blue = below average for that feature). ▲ marks the highest cluster for that "
                "feature; ▼ marks the lowest."
            )
            feature_cols = [c for c in means.columns if c != "n_rows"]
            feature_means = means[feature_cols]
            z_scores = (feature_means - feature_means.mean()) / feature_means.std(ddof=0).replace(0, 1)
            z_limit = float(np.nanmax(np.abs(z_scores.to_numpy()))) or 1.0

            def make_formatter(col: pd.Series):
                col_max, col_min = col.max(), col.min()

                def fmt(v: float) -> str:
                    marker = " ▲" if v == col_max else (" ▼" if v == col_min else "")
                    return f"{v:.2f}{marker}"

                return fmt

            formatters = {c: make_formatter(feature_means[c]) for c in feature_cols}

            styled_means = (
                means.style
                .format(formatters, subset=feature_cols)
                .format(precision=0, subset=["n_rows"])
                .background_gradient(
                    cmap="RdBu_r", gmap=z_scores, vmin=-z_limit, vmax=z_limit, subset=feature_cols, axis=None
                )
            )
            st.dataframe(styled_means)
else:
    st.info("Upload a CSV to get started.")
