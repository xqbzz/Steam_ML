
import ast
import re
import numpy as np
import pandas as pd

from pathlib import Path
from scipy.sparse import hstack, csr_matrix
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler
from sklearn.feature_extraction.text import TfidfVectorizer, TfidfTransformer
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# CONFIG
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = (
    ROOT_DIR / "data" / "processed" /
    "recommendations" / "recommendation_dataset.csv"
)

OUTPUT_DIR = (
    ROOT_DIR / "data" / "processed" /
    "recommendations" / "weight_experiments"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TOP_N = 10
SAMPLE_SIZE = 500
RANDOM_STATE = 42
RELEVANCE_THRESHOLD = 0.20
BATCH_SIZE = 25

# Веса блоков для разных экспериментов.
CONFIGURATIONS = {
    "baseline": {
        "genres": 1.2,
        "tags": 1.0,
        "categories": 0.7,
        "description": 0.8,
        "numeric": 0.25,
    },
    "genre_focus": {
        "genres": 1.6,
        "tags": 1.0,
        "categories": 0.7,
        "description": 0.8,
        "numeric": 0.25,
    },
    "tags_focus": {
        "genres": 1.2,
        "tags": 1.4,
        "categories": 0.7,
        "description": 0.8,
        "numeric": 0.25,
    },
    "description_focus": {
        "genres": 1.2,
        "tags": 1.0,
        "categories": 0.7,
        "description": 1.2,
        "numeric": 0.25,
    },
    "balanced": {
        "genres": 1.0,
        "tags": 1.0,
        "categories": 1.0,
        "description": 1.0,
        "numeric": 0.1,
    },
    "metadata_only": {
        "genres": 1.2,
        "tags": 1.0,
        "categories": 0.7,
        "description": 0.0,
        "numeric": 0.0,
    },
}


# ============================================================
# HELPERS
# ============================================================

def parse_list(value):
    if pd.isna(value):
        return []

    value = str(value).strip()

    if not value:
        return []

    if value.startswith("[") and value.endswith("]"):
        try:
            parsed = ast.literal_eval(value)

            if isinstance(parsed, list):
                return [
                    str(item).strip()
                    for item in parsed
                    if str(item).strip()
                ]
        except (ValueError, SyntaxError):
            pass

    return [
        item.strip().strip("'\"")
        for item in value.split(",")
        if item.strip()
    ]


def clean_description(value):
    if pd.isna(value):
        return ""

    text = str(value).lower()
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def encode_multilabel(values):
    encoder = MultiLabelBinarizer()
    encoded = encoder.fit_transform(values)

    transformer = TfidfTransformer()
    matrix = transformer.fit_transform(encoded)

    return matrix


def weighted_jaccard(query_sets, candidate_sets):
    """
    Взвешенный Jaccard для жанров, тегов и категорий.
    """

    weights = {
        "genres": 0.4,
        "tags": 0.4,
        "categories": 0.2,
    }

    numerator = 0.0
    denominator = 0.0

    for key, weight in weights.items():
        first = query_sets[key]
        second = candidate_sets[key]

        union = first | second

        if not union:
            continue

        intersection = first & second

        numerator += weight * len(intersection) / len(union)
        denominator += weight

    if denominator == 0:
        return 0.0

    return numerator / denominator


# ============================================================
# BUILD FEATURE BLOCKS
# ============================================================

def build_feature_blocks(df):

    print("\nPREPARING CATEGORICAL FEATURES")

    for column in ["Genres", "Tags", "Categories"]:
        df[column] = df[column].apply(parse_list)

    genres_matrix = encode_multilabel(df["Genres"])
    tags_matrix = encode_multilabel(df["Tags"])
    categories_matrix = encode_multilabel(df["Categories"])

    print(f"Genres: {genres_matrix.shape}")
    print(f"Tags: {tags_matrix.shape}")
    print(f"Categories: {categories_matrix.shape}")

    print("\nVECTORIZING DESCRIPTIONS")

    descriptions = df["About the game"].apply(clean_description)

    vectorizer = TfidfVectorizer(
        max_features=50000,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        stop_words="english",
        sublinear_tf=True,
        dtype=np.float32,
    )

    description_matrix = vectorizer.fit_transform(descriptions)

    print(f"Description: {description_matrix.shape}")

    print("\nPREPARING NUMERIC FEATURES")

    numeric = pd.DataFrame({
        "log_price": np.log1p(
            pd.to_numeric(df["Price"], errors="coerce")
        ),
        "required_age": pd.to_numeric(
            df["Required age"], errors="coerce"
        ),
    })

    numeric = numeric.replace(
        [np.inf, -np.inf], np.nan
    )

    numeric = numeric.fillna(numeric.median())

    scaler = StandardScaler()

    numeric_matrix = scaler.fit_transform(
        numeric
    ).astype(np.float32)

    numeric_matrix = csr_matrix(numeric_matrix)

    print(f"Numeric: {numeric_matrix.shape}")

    return {
        "genres": genres_matrix,
        "tags": tags_matrix,
        "categories": categories_matrix,
        "description": description_matrix,
        "numeric": numeric_matrix,
    }


# ============================================================
# BUILD WEIGHTED MATRIX
# ============================================================

def combine_features(blocks, weights):

    matrices = [
        blocks["genres"] * weights["genres"],
        blocks["tags"] * weights["tags"],
        blocks["categories"] * weights["categories"],
        blocks["description"] * weights["description"],
        blocks["numeric"] * weights["numeric"],
    ]

    matrix = hstack(
        matrices,
        format="csr",
        dtype=np.float32,
    )

    matrix.eliminate_zeros()

    return matrix


# ============================================================
# EVALUATION
# ============================================================

def evaluate_configuration(
    config_name,
    weights,
    blocks,
    metadata,
    query_indices,
):

    print("\n" + "=" * 65)
    print(f"EXPERIMENT: {config_name}")
    print("=" * 65)

    matrix = combine_features(blocks, weights)

    print(f"Matrix shape: {matrix.shape}")
    print(f"Non-zero elements: {matrix.nnz:,}")

    model = NearestNeighbors(
        metric="cosine",
        algorithm="brute",
        n_jobs=-1,
    )

    model.fit(matrix)

    recommendations = []
    query_results = []

    for batch_start in range(
        0, len(query_indices), BATCH_SIZE
    ):

        batch_indices = query_indices[
            batch_start:batch_start + BATCH_SIZE
        ]

        batch_matrix = matrix[batch_indices]

        distances, indices = model.kneighbors(
            batch_matrix,
            n_neighbors=min(TOP_N + 10, len(metadata)),
        )

        for position, query_index in enumerate(batch_indices):

            # Исключаем саму игру и повторения.
            selected = []
            seen = {int(query_index)}

            for candidate in indices[position]:

                candidate = int(candidate)

                if candidate in seen:
                    continue

                seen.add(candidate)
                selected.append(candidate)

                if len(selected) == TOP_N:
                    break

            if not selected:
                continue

            recommendations.append(selected)

            # --------------------------------------------
            # Precision@10
            # --------------------------------------------

            query_sets = {
                "genres": metadata.iloc[query_index]["Genres_set"],
                "tags": metadata.iloc[query_index]["Tags_set"],
                "categories": metadata.iloc[query_index]["Categories_set"],
            }

            relevance_scores = []

            for candidate_index in selected:

                candidate_sets = {
                    "genres": metadata.iloc[candidate_index]["Genres_set"],
                    "tags": metadata.iloc[candidate_index]["Tags_set"],
                    "categories": metadata.iloc[candidate_index]["Categories_set"],
                }

                score = weighted_jaccard(
                    query_sets,
                    candidate_sets,
                )

                relevance_scores.append(score)

            precision = np.mean([
                score >= RELEVANCE_THRESHOLD
                for score in relevance_scores
            ])

            # --------------------------------------------
            # Intra-List Diversity
            # --------------------------------------------

            recommended_matrix = matrix[selected]

            similarity_matrix = cosine_similarity(
                recommended_matrix
            )

            upper_triangle = similarity_matrix[
                np.triu_indices(len(selected), k=1)
            ]

            diversity = (
                1.0 - upper_triangle.mean()
                if len(upper_triangle) > 0
                else 0.0
            )

            query_results.append({
                "configuration": config_name,
                "query_index": int(query_index),
                "query_name": metadata.iloc[query_index]["Name"],
                "recommendations_count": len(selected),
                "precision_at_10": precision,
                "intra_list_diversity": diversity,
            })

        processed = min(
            batch_start + BATCH_SIZE,
            len(query_indices),
        )

        print(
            f"Processed {processed}/"
            f"{len(query_indices)} queries"
        )

    # --------------------------------------------
    # CATALOG COVERAGE
    # --------------------------------------------

    unique_recommendations = set(
        index
        for group in recommendations
        for index in group
    )

    total_recommendations = sum(
        len(group) for group in recommendations
    )

    coverage = (
        len(unique_recommendations) / len(metadata)
    )

    # --------------------------------------------
    # NOVELTY
    # --------------------------------------------

    frequency = {}

    for group in recommendations:
        for index in group:
            frequency[index] = frequency.get(index, 0) + 1

    novelty_scores = []

    for group in recommendations:
        for index in group:
            probability = frequency[index] / total_recommendations
            novelty_scores.append(-np.log2(probability))

    novelty = np.mean(novelty_scores)

    # --------------------------------------------
    # FINAL METRICS
    # --------------------------------------------

    query_df = pd.DataFrame(query_results)

    result = {
        "configuration": config_name,
        "genres_weight": weights["genres"],
        "tags_weight": weights["tags"],
        "categories_weight": weights["categories"],
        "description_weight": weights["description"],
        "numeric_weight": weights["numeric"],
        "precision_at_10": query_df["precision_at_10"].mean(),
        "intra_list_diversity": query_df[
            "intra_list_diversity"
        ].mean(),
        "catalog_coverage": coverage,
        "recommendation_novelty": novelty,
        "unique_recommendations": len(unique_recommendations),
        "total_recommendations": total_recommendations,
    }

    query_df["recommendation_novelty"] = np.nan

    # Novelty для каждой игры запроса.
    novelty_by_query = []

    for group in recommendations:
        values = [
            -np.log2(frequency[index] / total_recommendations)
            for index in group
        ]
        novelty_by_query.append(np.mean(values))

    query_df["recommendation_novelty"] = novelty_by_query

    print("\nRESULTS")

    for key, value in result.items():
        print(f"{key:30s}: {value}")

    return result, query_df


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("RECOMMENDATION WEIGHT EXPERIMENTS")
    print("=" * 65)

    # --------------------------------------------
    # Load dataset
    # --------------------------------------------

    df = pd.read_csv(
        DATA_PATH,
        low_memory=False,
    )

    df = df.dropna(subset=["Name"]).copy()
    df = df.reset_index(drop=True)

    print(f"\nDataset shape: {df.shape}")

    # --------------------------------------------
    # Metadata
    # --------------------------------------------

    metadata = df[
        ["AppID", "Name", "Genres", "Tags", "Categories"]
    ].copy()

    for column in ["Genres", "Tags", "Categories"]:
        metadata[column] = metadata[column].apply(parse_list)
        metadata[f"{column}_set"] = metadata[column].apply(set)

    # --------------------------------------------
    # Build blocks once
    # --------------------------------------------

    blocks = build_feature_blocks(df)

    # --------------------------------------------
    # Fixed query sample
    # --------------------------------------------

    rng = np.random.default_rng(RANDOM_STATE)

    query_indices = rng.choice(
        len(metadata),
        size=min(SAMPLE_SIZE, len(metadata)),
        replace=False,
    )

    print(f"\nEvaluation sample size: {len(query_indices)}")

    # --------------------------------------------
    # Run experiments
    # --------------------------------------------

    all_results = []
    all_query_results = []

    for config_name, weights in CONFIGURATIONS.items():

        result, query_df = evaluate_configuration(
            config_name=config_name,
            weights=weights,
            blocks=blocks,
            metadata=metadata,
            query_indices=query_indices,
        )

        all_results.append(result)
        all_query_results.append(query_df)

    # --------------------------------------------
    # Save results
    # --------------------------------------------

    results_df = pd.DataFrame(all_results)

    query_results_df = pd.concat(
        all_query_results,
        ignore_index=True,
    )

    results_path = OUTPUT_DIR / "weight_comparison.csv"
    query_path = OUTPUT_DIR / "weight_query_metrics.csv"

    results_df.to_csv(
        results_path,
        index=False,
    )

    query_results_df.to_csv(
        query_path,
        index=False,
    )

    # --------------------------------------------
    # Print comparison
    # --------------------------------------------

    print("\n" + "=" * 65)
    print("FINAL COMPARISON")
    print("=" * 65)

    display_columns = [
        "configuration",
        "precision_at_10",
        "intra_list_diversity",
        "catalog_coverage",
        "recommendation_novelty",
    ]

    print(
        results_df[display_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\nSaved:")
    print(results_path)
    print(query_path)

    print("\nWEIGHT EXPERIMENTS COMPLETED")


if __name__ == "__main__":
    main()
