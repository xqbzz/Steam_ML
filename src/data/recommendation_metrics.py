
import ast
import numpy as np
import pandas as pd

from pathlib import Path
from collections import Counter
from scipy.sparse import load_npz
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT_DIR / "data" / "processed" / "recommendations"

FEATURES_PATH = DATA_DIR / "recommendation_features.npz"
METADATA_PATH = DATA_DIR / "recommendation_metadata.csv"

OUTPUT_DIR = DATA_DIR / "metrics"

TOP_N = 10
SAMPLE_SIZE = 500
RANDOM_STATE = 42

RELEVANCE_THRESHOLD = 0.20

GENRE_WEIGHT = 0.4
TAG_WEIGHT = 0.4
CATEGORY_WEIGHT = 0.2


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def parse_list(value):
    """Convert a metadata field into a set of strings."""

    if pd.isna(value):
        return set()

    if isinstance(value, list):
        return set(str(x).strip() for x in value if str(x).strip())

    value = str(value).strip()

    if not value:
        return set()

    try:
        parsed = ast.literal_eval(value)

        if isinstance(parsed, (list, tuple, set)):
            return set(
                str(x).strip()
                for x in parsed
                if str(x).strip()
            )

    except (ValueError, SyntaxError):
        pass

    return set(
        x.strip()
        for x in value.split(",")
        if x.strip()
    )


def jaccard_similarity(set_a, set_b):
    """Calculate Jaccard similarity between two sets."""

    if not set_a and not set_b:
        return 0.0

    union = set_a | set_b

    if not union:
        return 0.0

    return len(set_a & set_b) / len(union)


def metadata_similarity(query_row, candidate_row):
    """Estimate relevance using genres, tags and categories."""

    genre_score = jaccard_similarity(
        query_row["genres_set"],
        candidate_row["genres_set"]
    )

    tag_score = jaccard_similarity(
        query_row["tags_set"],
        candidate_row["tags_set"]
    )

    category_score = jaccard_similarity(
        query_row["categories_set"],
        candidate_row["categories_set"]
    )

    score = (
        GENRE_WEIGHT * genre_score
        + TAG_WEIGHT * tag_score
        + CATEGORY_WEIGHT * category_score
    )

    return score


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 65)
print("RECOMMENDATION SYSTEM METRICS")
print("=" * 65)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

X = load_npz(FEATURES_PATH)

metadata = pd.read_csv(
    METADATA_PATH,
    low_memory=False
).reset_index(drop=True)

if X.shape[0] != len(metadata):
    raise ValueError(
        "Feature matrix and metadata have different row counts."
    )

required_columns = [
    "AppID",
    "Name",
    "Genres",
    "Tags",
    "Categories"
]

missing_columns = [
    col for col in required_columns
    if col not in metadata.columns
]

if missing_columns:
    raise ValueError(
        f"Missing metadata columns: {missing_columns}"
    )

print(f"Feature matrix: {X.shape}")
print(f"Metadata: {metadata.shape}")
print(f"Evaluation sample size: {SAMPLE_SIZE}")


# ============================================================
# PREPARE METADATA
# ============================================================

print("\nPREPARING METADATA")

metadata["genres_set"] = metadata["Genres"].apply(parse_list)
metadata["tags_set"] = metadata["Tags"].apply(parse_list)
metadata["categories_set"] = metadata["Categories"].apply(parse_list)

print("Metadata preparation completed.")


# ============================================================
# BUILD NEAREST NEIGHBORS MODEL
# ============================================================

print("\nBUILDING NEAREST NEIGHBORS MODEL")

model = NearestNeighbors(
    metric="cosine",
    algorithm="brute",
    n_jobs=-1
)

model.fit(X)

print("Model fitted successfully.")


# ============================================================
# SELECT RANDOM QUERY GAMES
# ============================================================

rng = np.random.default_rng(RANDOM_STATE)

sample_size = min(SAMPLE_SIZE, len(metadata))

query_indices = rng.choice(
    len(metadata),
    size=sample_size,
    replace=False
)

print(f"\nSelected {sample_size} query games.")


# ============================================================
# EVALUATION
# ============================================================

print("\nSTARTING EVALUATION")

all_recommended_indices = []
query_results = []

precision_scores = []
diversity_scores = []

BATCH_SIZE = 25

for start in range(0, sample_size, BATCH_SIZE):

    batch_indices = query_indices[
        start:start + BATCH_SIZE
    ]

    distances, neighbors = model.kneighbors(
        X[batch_indices],
        n_neighbors=TOP_N + 1
    )

    for position, query_index in enumerate(batch_indices):

        query_row = metadata.iloc[query_index]

        recommended_indices = [
            int(index)
            for index in neighbors[position]
            if index != query_index
        ][:TOP_N]

        if len(recommended_indices) < TOP_N:
            continue

        # ----------------------------------------------------
        # 1. PRECISION@10
        # ----------------------------------------------------

        relevance_scores = []

        for candidate_index in recommended_indices:

            candidate_row = metadata.iloc[candidate_index]

            score = metadata_similarity(
                query_row,
                candidate_row
            )

            relevance_scores.append(score)

        relevant_count = sum(
            score >= RELEVANCE_THRESHOLD
            for score in relevance_scores
        )

        precision = relevant_count / TOP_N

        precision_scores.append(precision)

        # ----------------------------------------------------
        # 2. INTRA-LIST DIVERSITY
        # ----------------------------------------------------

        recommended_features = X[recommended_indices]

        similarity_matrix = cosine_similarity(
            recommended_features,
            dense_output=True
        )

        upper_triangle = similarity_matrix[
            np.triu_indices(TOP_N, k=1)
        ]

        diversity = float(
            np.mean(1 - upper_triangle)
        )

        diversity_scores.append(diversity)

        # ----------------------------------------------------
        # SAVE RECOMMENDATIONS
        # ----------------------------------------------------

        all_recommended_indices.extend(
            recommended_indices
        )

        query_results.append({
            "Query_AppID": query_row["AppID"],
            "Query_Name": query_row["Name"],
            "Precision@10": precision,
            "Intra_List_Diversity": diversity,
            "Relevant_Games": relevant_count
        })

    completed = min(
        start + BATCH_SIZE,
        sample_size
    )

    print(
        f"Processed {completed}/{sample_size} queries"
    )


# ============================================================
# 3. CATALOG COVERAGE
# ============================================================

print("\nCALCULATING CATALOG COVERAGE")

unique_recommended = len(
    set(all_recommended_indices)
)

catalog_size = len(metadata)

catalog_coverage = (
    unique_recommended / catalog_size
)


# ============================================================
# 4. RECOMMENDATION NOVELTY
# ============================================================

print("CALCULATING RECOMMENDATION NOVELTY")

recommendation_counts = Counter(
    all_recommended_indices
)

total_recommendations = len(
    all_recommended_indices
)

novelty_scores = []

for index in all_recommended_indices:

    frequency = (
        recommendation_counts[index]
        / total_recommendations
    )

    novelty = -np.log2(frequency)

    novelty_scores.append(novelty)

mean_novelty = float(
    np.mean(novelty_scores)
)


# ============================================================
# SUMMARY
# ============================================================

results = {
    "Metric": [
        "Precision@10",
        "Intra-List Diversity",
        "Catalog Coverage",
        "Recommendation Novelty"
    ],

    "Value": [
        np.mean(precision_scores),
        np.mean(diversity_scores),
        catalog_coverage,
        mean_novelty
    ]
}

summary = pd.DataFrame(results)

print("\n" + "=" * 65)
print("FINAL METRICS")
print("=" * 65)

print(summary.to_string(index=False))

print("\nADDITIONAL INFORMATION")
print(f"Evaluated queries: {len(query_results)}")
print(f"Total recommendations: {total_recommendations}")
print(f"Unique recommended games: {unique_recommended}")
print(f"Catalog size: {catalog_size}")


# ============================================================
# SAVE RESULTS
# ============================================================

summary_path = OUTPUT_DIR / "recommendation_metrics.csv"

details_path = OUTPUT_DIR / "recommendation_query_metrics.csv"

summary.to_csv(
    summary_path,
    index=False,
    encoding="utf-8-sig"
)

pd.DataFrame(query_results).to_csv(
    details_path,
    index=False,
    encoding="utf-8-sig"
)

print("\nFILES SAVED")
print(summary_path)
print(details_path)

print("\nEVALUATION COMPLETED")
