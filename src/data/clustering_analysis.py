
from pathlib import Path
import warnings
import joblib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import (
    MultiLabelBinarizer,
    StandardScaler,
)
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score,
)

from extended_classification_pipeline import load_data


# ============================================================
# CONFIGURATION
# ============================================================

RANDOM_STATE = 42

PROJECT_ROOT = Path(__file__).resolve().parents[2]

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "clustering"
MODEL_DIR = PROJECT_ROOT / "models" / "clustering"
REPORT_DIR = PROJECT_ROOT / "reports" / "figures" / "clustering"

for directory in [OUTPUT_DIR, MODEL_DIR, REPORT_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

CLUSTER_RANGE = range(3, 13)

SVD_COMPONENTS = 30

SILHOUETTE_SAMPLE_SIZE = 10000


# ============================================================
# DATA PREPARATION
# ============================================================

def parse_list(value):

    if isinstance(value, list):
        return value

    if not isinstance(value, str):
        return []

    return [
        item.strip()
        for item in value.split(",")
        if item.strip()
    ]


def parse_boolean(value):

    if isinstance(value, bool):
        return int(value)

    if pd.isna(value):
        return np.nan

    if isinstance(value, (int, float)):
        return int(value != 0)

    value = str(value).strip().lower()

    if value in ["true", "1", "yes"]:
        return 1

    if value in ["false", "0", "no"]:
        return 0

    return np.nan


def load_and_prepare_data():

    print("\n" + "=" * 70)
    print("LOADING CLUSTERING DATA")
    print("=" * 70)

    df = load_data()

    df = df.reset_index(drop=True)

    print(f"Dataset shape: {df.shape}")

    required_columns = [
        "Genres",
        "Tags",
        "Categories",
        "Price",
        "Required age",
        "Windows",
        "Mac",
        "Linux",
        "DLC count",
    ]

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    for column in ["Genres", "Tags", "Categories"]:
        df[column] = df[column].apply(parse_list)

    print("List columns prepared.")

    return df


# ============================================================
# MULTILABEL ENCODING
# ============================================================

def encode_list_column(df, column, prefix):

    encoder = MultiLabelBinarizer()

    encoded = encoder.fit_transform(df[column])

    feature_names = [
        f"{prefix}_{label}"
        for label in encoder.classes_
    ]

    result = pd.DataFrame(
        encoded,
        columns=feature_names,
        index=df.index,
    )

    return result, encoder


# ============================================================
# NUMERIC FEATURES
# ============================================================

def create_numeric_features(df):

    numeric = pd.DataFrame(index=df.index)

    numeric["log_price"] = np.log1p(
        pd.to_numeric(
            df["Price"],
            errors="coerce",
        ).clip(lower=0)
    )

    numeric["required_age"] = pd.to_numeric(
        df["Required age"],
        errors="coerce",
    ).clip(lower=0)

    numeric["dlc_count"] = pd.to_numeric(
        df["DLC count"],
        errors="coerce",
    ).clip(lower=0)

    for column in ["Windows", "Mac", "Linux"]:

        numeric[column.lower()] = df[column].apply(
            parse_boolean
        )

    numeric["platform_count"] = numeric[
        ["windows", "mac", "linux"]
    ].sum(axis=1, min_count=1)

    numeric = numeric.drop(
        columns=["windows", "mac", "linux"]
    )

    return numeric


# ============================================================
# FEATURE MATRIX
# ============================================================

def build_feature_matrix(df):

    print("\n" + "=" * 70)
    print("BUILDING FEATURE MATRIX")
    print("=" * 70)

    genres, genre_encoder = encode_list_column(
        df, "Genres", "genre"
    )

    tags, tag_encoder = encode_list_column(
        df, "Tags", "tag"
    )

    categories, category_encoder = encode_list_column(
        df, "Categories", "category"
    )

    numeric = create_numeric_features(df)

    print(f"Genre features: {genres.shape[1]}")
    print(f"Tag features: {tags.shape[1]}")
    print(f"Category features: {categories.shape[1]}")
    print(f"Numeric features: {numeric.shape[1]}")

    numeric = SimpleImputer(
        strategy="median"
    ).set_output(transform="pandas").fit_transform(numeric)

    scaler = StandardScaler()

    numeric_scaled = pd.DataFrame(
        scaler.fit_transform(numeric),
        columns=numeric.columns,
        index=df.index,
    )

    # Sparse categorical features are not scaled.
    X = pd.concat(
        [
            genres,
            tags,
            categories,
            numeric_scaled,
        ],
        axis=1,
    )

    X = X.replace(
        [np.inf, -np.inf],
        0,
    ).fillna(0)

    print(f"\nFinal feature matrix: {X.shape}")
    print(f"Missing values: {X.isna().sum().sum()}")

    encoders = {
        "genres": genre_encoder,
        "tags": tag_encoder,
        "categories": category_encoder,
        "scaler": scaler,
    }

    return X, encoders


# ============================================================
# DIMENSIONALITY REDUCTION
# ============================================================

def reduce_dimensions(X):

    print("\n" + "=" * 70)
    print("TRUNCATED SVD")
    print("=" * 70)

    n_components = min(
        SVD_COMPONENTS,
        X.shape[1] - 1,
        X.shape[0] - 1,
    )

    svd = TruncatedSVD(
        n_components=n_components,
        random_state=RANDOM_STATE,
        n_iter=7,
    )

    X_reduced = svd.fit_transform(X)

    explained_variance = svd.explained_variance_ratio_.sum()

    print(f"Components: {n_components}")
    print(
        f"Explained variance: "
        f"{explained_variance:.4f}"
    )

    print(f"Reduced shape: {X_reduced.shape}")

    return X_reduced, svd


# ============================================================
# KMEANS EXPERIMENTS
# ============================================================

def evaluate_clusters(X):

    print("\n" + "=" * 70)
    print("KMEANS CLUSTER SEARCH")
    print("=" * 70)

    results = []

    for k in CLUSTER_RANGE:

        print(f"\nTesting k={k}...")

        model = KMeans(
            n_clusters=k,
            random_state=RANDOM_STATE,
            n_init=10,
            max_iter=300,
        )

        labels = model.fit_predict(X)

        silhouette = silhouette_score(
            X,
            labels,
            sample_size=min(
                SILHOUETTE_SAMPLE_SIZE,
                len(X),
            ),
            random_state=RANDOM_STATE,
        )

        db_index = davies_bouldin_score(
            X,
            labels,
        )

        ch_score = calinski_harabasz_score(
            X,
            labels,
        )

        result = {
            "n_clusters": k,
            "inertia": model.inertia_,
            "silhouette": silhouette,
            "davies_bouldin": db_index,
            "calinski_harabasz": ch_score,
        }

        results.append(result)

        print(f"Silhouette: {silhouette:.4f}")
        print(f"Davies-Bouldin: {db_index:.4f}")
        print(f"Calinski-Harabasz: {ch_score:.2f}")

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        OUTPUT_DIR / "clustering_metrics.csv",
        index=False,
    )

    return results_df


# ============================================================
# FINAL CLUSTER MODEL
# ============================================================

def train_final_model(X, results_df):

    best_row = results_df.loc[
        results_df["silhouette"].idxmax()
    ]

    best_k = int(best_row["n_clusters"])

    print("\n" + "=" * 70)
    print("BEST CLUSTER CONFIGURATION")
    print("=" * 70)

    print(f"Best k: {best_k}")
    print(
        f"Silhouette: "
        f"{best_row['silhouette']:.4f}"
    )

    model = KMeans(
        n_clusters=best_k,
        random_state=RANDOM_STATE,
        n_init=10,
        max_iter=300,
    )

    labels = model.fit_predict(X)

    joblib.dump(
        model,
        MODEL_DIR / "kmeans_model.joblib",
    )

    return model, labels


# ============================================================
# CLUSTER ANALYSIS
# ============================================================

def analyze_clusters(df, labels):

    result = df.copy()

    result["cluster"] = labels

    result.to_csv(
        OUTPUT_DIR / "games_with_clusters.csv",
        index=False,
    )

    summary = (
        result.groupby("cluster")
        .agg(
            games=("cluster", "size"),
            median_price=("Price", "median"),
            mean_price=("Price", "mean"),
            median_age=("Required age", "median"),
            median_dlc=("DLC count", "median"),
        )
        .reset_index()
    )

    summary["share_percent"] = (
        summary["games"] / len(result) * 100
    )

    summary.to_csv(
        OUTPUT_DIR / "cluster_summary.csv",
        index=False,
    )

    print("\n" + "=" * 70)
    print("CLUSTER SUMMARY")
    print("=" * 70)

    print(
        summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.2f}",
        )
    )

    # Top genres per cluster
    genre_rows = []

    for cluster_id in sorted(result["cluster"].unique()):

        cluster_data = result[
            result["cluster"] == cluster_id
        ]

        genre_counts = (
            cluster_data["Genres"]
            .explode()
            .value_counts()
            .head(10)
        )

        for genre, count in genre_counts.items():

            genre_rows.append({
                "cluster": cluster_id,
                "genre": genre,
                "games": count,
                "share_percent": (
                    count / len(cluster_data) * 100
                ),
            })

    genre_summary = pd.DataFrame(genre_rows)

    genre_summary.to_csv(
        OUTPUT_DIR / "cluster_top_genres.csv",
        index=False,
    )

    # Top tags per cluster
    tag_rows = []

    for cluster_id in sorted(result["cluster"].unique()):

        cluster_data = result[
            result["cluster"] == cluster_id
        ]

        tag_counts = (
            cluster_data["Tags"]
            .explode()
            .value_counts()
            .head(15)
        )

        for tag, count in tag_counts.items():

            tag_rows.append({
                "cluster": cluster_id,
                "tag": tag,
                "games": count,
                "share_percent": (
                    count / len(cluster_data) * 100
                ),
            })

    tag_summary = pd.DataFrame(tag_rows)

    tag_summary.to_csv(
        OUTPUT_DIR / "cluster_top_tags.csv",
        index=False,
    )

    return result, summary


# ============================================================
# VISUALIZATION
# ============================================================

def create_visualizations(results_df, X_reduced, labels):

    print("\nCreating visualizations...")

    # Silhouette score
    plt.figure(figsize=(10, 6))

    plt.plot(
        results_df["n_clusters"],
        results_df["silhouette"],
        marker="o",
    )

    plt.xlabel("Number of clusters")
    plt.ylabel("Silhouette Score")
    plt.title("KMeans: Silhouette Score")
    plt.xticks(list(CLUSTER_RANGE))
    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "silhouette_scores.png",
        dpi=300,
    )

    plt.close()

    # Inertia
    plt.figure(figsize=(10, 6))

    plt.plot(
        results_df["n_clusters"],
        results_df["inertia"],
        marker="o",
    )

    plt.xlabel("Number of clusters")
    plt.ylabel("Inertia")
    plt.title("KMeans: Elbow Method")
    plt.xticks(list(CLUSTER_RANGE))
    plt.grid(alpha=0.3)

    plt.tight_layout()

    plt.savefig(
        REPORT_DIR / "elbow_method.png",
        dpi=300,
    )

    plt.close()

    # Two-dimensional SVD visualization
    if X_reduced.shape[1] >= 2:

        sample_size = min(15000, len(labels))

        rng = np.random.default_rng(RANDOM_STATE)

        indices = rng.choice(
            len(labels),
            size=sample_size,
            replace=False,
        )

        plt.figure(figsize=(12, 8))

        scatter = plt.scatter(
            X_reduced[indices, 0],
            X_reduced[indices, 1],
            c=labels[indices],
            cmap="tab20",
            s=5,
            alpha=0.6,
        )

        plt.xlabel("SVD Component 1")
        plt.ylabel("SVD Component 2")
        plt.title("Steam Games Clusters")

        plt.colorbar(
            scatter,
            label="Cluster",
        )

        plt.tight_layout()

        plt.savefig(
            REPORT_DIR / "clusters_visualization.png",
            dpi=300,
        )

        plt.close()


# ============================================================
# MAIN
# ============================================================

def main():

    warnings.filterwarnings(
        "ignore",
        category=FutureWarning,
    )

    df = load_and_prepare_data()

    X, encoders = build_feature_matrix(df)

    X_reduced, svd = reduce_dimensions(X)

    # Save transformation artifacts
    joblib.dump(
        svd,
        MODEL_DIR / "svd_model.joblib",
    )

    joblib.dump(
        encoders,
        MODEL_DIR / "feature_encoders.joblib",
    )

    results_df = evaluate_clusters(X_reduced)

    model, labels = train_final_model(
        X_reduced,
        results_df,
    )

    clustered_data, summary = analyze_clusters(
        df,
        labels,
    )

    create_visualizations(
        results_df,
        X_reduced,
        labels,
    )

    print("\n" + "=" * 70)
    print("CLUSTERING EXPERIMENT COMPLETED")
    print("=" * 70)

    print(f"Games: {len(df):,}")
    print(f"Clusters: {model.n_clusters}")

    print(f"\nResults: {OUTPUT_DIR}")
    print(f"Models: {MODEL_DIR}")
    print(f"Figures: {REPORT_DIR}")


if __name__ == "__main__":
    main()
