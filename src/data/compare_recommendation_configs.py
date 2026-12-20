
import ast
import re
import numpy as np
import pandas as pd

from pathlib import Path
from scipy.sparse import hstack, csr_matrix

from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler
from sklearn.feature_extraction.text import (
    TfidfVectorizer,
    TfidfTransformer,
)
from sklearn.neighbors import NearestNeighbors


# ============================================================
# CONFIG
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = (
    ROOT_DIR / "data" / "processed"
    / "recommendations" / "recommendation_dataset.csv"
)

OUTPUT_DIR = (
    ROOT_DIR / "data" / "processed"
    / "recommendations" / "config_comparison"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TOP_N = 10

TEST_GAMES = {
    "The Witcher 3": 292030,
    "Stardew Valley": 413150,
    "Counter-Strike 2": 730,
    "Terraria": 105600,
    "Hollow Knight": 367520,
}

CONFIGURATIONS = {
    "baseline": {
        "genres": 1.2,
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
}


# ============================================================
# HELPERS
# ============================================================

def parse_list(value):
    """Преобразование строки в список признаков."""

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
    """Очистка игрового описания."""

    if pd.isna(value):
        return ""

    text = str(value).lower()

    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(
        r"https?://\S+|www\.\S+",
        " ",
        text,
    )
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def format_app_id(value):
    """Приведение AppID к единому строковому формату."""

    return str(int(float(value)))


def encode_multilabel(values):
    """Multi-Hot Encoding + TF-IDF."""

    encoder = MultiLabelBinarizer()

    encoded = encoder.fit_transform(values)

    transformer = TfidfTransformer()

    return transformer.fit_transform(encoded)


# ============================================================
# FEATURE BUILDING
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

    # --------------------------------------------------------
    # DESCRIPTION
    # --------------------------------------------------------

    print("\nVECTORIZING DESCRIPTIONS")

    descriptions = df["About the game"].apply(
        clean_description
    )

    vectorizer = TfidfVectorizer(
        max_features=50000,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.95,
        stop_words="english",
        sublinear_tf=True,
        dtype=np.float32,
    )

    description_matrix = vectorizer.fit_transform(
        descriptions
    )

    print(f"Description: {description_matrix.shape}")

    # --------------------------------------------------------
    # NUMERIC
    # --------------------------------------------------------

    print("\nPREPARING NUMERIC FEATURES")

    numeric = pd.DataFrame({
        "log_price": np.log1p(
            pd.to_numeric(
                df["Price"],
                errors="coerce",
            )
        ),
        "required_age": pd.to_numeric(
            df["Required age"],
            errors="coerce",
        ),
    })

    numeric = numeric.replace(
        [np.inf, -np.inf],
        np.nan,
    )

    numeric = numeric.fillna(
        numeric.median()
    )

    scaler = StandardScaler()

    numeric_matrix = scaler.fit_transform(
        numeric
    ).astype(np.float32)

    numeric_matrix = csr_matrix(
        numeric_matrix
    )

    print(f"Numeric: {numeric_matrix.shape}")

    return {
        "genres": genres_matrix,
        "tags": tags_matrix,
        "categories": categories_matrix,
        "description": description_matrix,
        "numeric": numeric_matrix,
    }


# ============================================================
# COMBINE FEATURES
# ============================================================

def combine_features(blocks, weights):

    matrix = hstack(
        [
            blocks["genres"] * weights["genres"],
            blocks["tags"] * weights["tags"],
            blocks["categories"] * weights["categories"],
            blocks["description"] * weights["description"],
            blocks["numeric"] * weights["numeric"],
        ],
        format="csr",
        dtype=np.float32,
    )

    matrix.eliminate_zeros()

    return matrix


# ============================================================
# RECOMMENDATIONS
# ============================================================

def get_recommendations(
    matrix,
    metadata,
    query_indices,
    config_name,
):

    print(f"\nFITTING MODEL: {config_name}")

    model = NearestNeighbors(
        metric="cosine",
        algorithm="brute",
        n_jobs=-1,
    )

    model.fit(matrix)

    distances, indices = model.kneighbors(
        matrix[query_indices],
        n_neighbors=TOP_N + 1,
    )

    results = {}

    for position, query_index in enumerate(query_indices):

        query = metadata.iloc[query_index]

        query_app_id = str(query["AppID"])
        query_name = query["Name"]

        recommendations = []

        # Исключаем исходную игру.
        seen = {query_app_id}

        for distance, candidate_index in zip(
            distances[position],
            indices[position],
        ):

            candidate = metadata.iloc[int(candidate_index)]

            candidate_app_id = str(candidate["AppID"])

            if candidate_app_id in seen:
                continue

            seen.add(candidate_app_id)

            recommendations.append({
                "rank": len(recommendations) + 1,
                "app_id": candidate_app_id,
                "name": candidate["Name"],
                "similarity": 1.0 - float(distance),
                "genres": ", ".join(candidate["Genres"]),
                "tags": ", ".join(candidate["Tags"]),
            })

            if len(recommendations) == TOP_N:
                break

        results[query_app_id] = {
            "query_name": query_name,
            "app_id": query_app_id,
            "recommendations": recommendations,
        }

    return results


# ============================================================
# COMPARE CONFIGURATIONS
# ============================================================

def compare_results(baseline, tags_focus):

    comparison_rows = []
    summary_rows = []

    for game_name, app_id in TEST_GAMES.items():

        app_id = str(app_id)

        # Поиск строго по AppID.
        if app_id not in baseline:
            raise KeyError(
                f"{game_name} (AppID={app_id}) "
                "not found in baseline results."
            )

        if app_id not in tags_focus:
            raise KeyError(
                f"{game_name} (AppID={app_id}) "
                "not found in tags_focus results."
            )

        base_data = baseline[app_id]
        tags_data = tags_focus[app_id]

        base_recs = base_data["recommendations"]
        tags_recs = tags_data["recommendations"]

        base_ids = {
            str(item["app_id"])
            for item in base_recs
        }

        tags_ids = {
            str(item["app_id"])
            for item in tags_recs
        }

        common_ids = base_ids & tags_ids
        added_ids = tags_ids - base_ids
        removed_ids = base_ids - tags_ids

        # ----------------------------------------------------
        # PRINT RESULTS
        # ----------------------------------------------------

        print("\n" + "=" * 70)
        print(f"{game_name} (AppID: {app_id})")
        print("=" * 70)

        print("\nBASELINE")

        for item in base_recs:
            print(
                f'{item["rank"]:2}. '
                f'{item["name"]} '
                f'(similarity={item["similarity"]:.4f})'
            )

        print("\nTAGS FOCUS")

        for item in tags_recs:
            print(
                f'{item["rank"]:2}. '
                f'{item["name"]} '
                f'(similarity={item["similarity"]:.4f})'
            )

        print("\nCHANGES")

        print(
            f"Common recommendations: "
            f"{len(common_ids)}/{TOP_N}"
        )

        print("\nAdded:")

        for item in tags_recs:
            if str(item["app_id"]) not in base_ids:
                print(f'  + {item["name"]}')

        print("\nRemoved:")

        for item in base_recs:
            if str(item["app_id"]) not in tags_ids:
                print(f'  - {item["name"]}')

        # ----------------------------------------------------
        # SAVE DETAILED RESULTS
        # ----------------------------------------------------

        for config_name, data in [
            ("baseline", base_recs),
            ("tags_focus", tags_recs),
        ]:

            for item in data:

                comparison_rows.append({
                    "query_game": game_name,
                    "query_app_id": app_id,
                    "configuration": config_name,
                    **item,
                })

        # ----------------------------------------------------
        # SUMMARY METRICS
        # ----------------------------------------------------

        union_size = len(base_ids | tags_ids)

        jaccard = (
            len(common_ids) / union_size
            if union_size > 0
            else 0.0
        )

        baseline_mean_similarity = np.mean([
            item["similarity"]
            for item in base_recs
        ])

        tags_focus_mean_similarity = np.mean([
            item["similarity"]
            for item in tags_recs
        ])

        summary_rows.append({
            "query_game": game_name,
            "query_app_id": app_id,
            "common_recommendations": len(common_ids),
            "added_recommendations": len(added_ids),
            "removed_recommendations": len(removed_ids),
            "list_jaccard_similarity": jaccard,
            "baseline_mean_similarity": baseline_mean_similarity,
            "tags_focus_mean_similarity": tags_focus_mean_similarity,
        })

    return (
        pd.DataFrame(comparison_rows),
        pd.DataFrame(summary_rows),
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("RECOMMENDATION CONFIGURATION COMPARISON")
    print("=" * 70)

    # --------------------------------------------------------
    # LOAD DATA
    # --------------------------------------------------------

    df = pd.read_csv(
        DATA_PATH,
        low_memory=False,
    )

    df = df.dropna(
        subset=["Name"]
    ).copy()

    df = df.reset_index(drop=True)

    print(f"\nDataset shape: {df.shape}")

    # --------------------------------------------------------
    # PREPARE METADATA
    # --------------------------------------------------------

    metadata = df[
        [
            "AppID",
            "Name",
            "Genres",
            "Tags",
            "Categories",
        ]
    ].copy()

    metadata["AppID"] = metadata["AppID"].apply(
        format_app_id
    )

    for column in ["Genres", "Tags", "Categories"]:
        metadata[column] = metadata[column].apply(
            parse_list
        )

    # --------------------------------------------------------
    # FIND TEST GAMES
    # --------------------------------------------------------

    app_id_to_index = {
        app_id: index
        for index, app_id in enumerate(metadata["AppID"])
    }

    query_indices = []

    print("\nCHECKING TEST GAMES")

    for game_name, app_id in TEST_GAMES.items():

        app_id = str(app_id)

        if app_id not in app_id_to_index:
            raise ValueError(
                f"Game not found: {game_name}, "
                f"AppID={app_id}"
            )

        index = app_id_to_index[app_id]

        actual_name = metadata.iloc[index]["Name"]

        print(
            f"{game_name}: found as "
            f"{actual_name} (AppID={app_id})"
        )

        query_indices.append(index)

    # --------------------------------------------------------
    # BUILD FEATURES ONCE
    # --------------------------------------------------------

    blocks = build_feature_blocks(df)

    # --------------------------------------------------------
    # RUN CONFIGURATIONS
    # --------------------------------------------------------

    all_results = {}

    for config_name, weights in CONFIGURATIONS.items():

        matrix = combine_features(
            blocks,
            weights,
        )

        print(
            f"\n{config_name}: "
            f"matrix={matrix.shape}, "
            f"nnz={matrix.nnz:,}"
        )

        all_results[config_name] = get_recommendations(
            matrix=matrix,
            metadata=metadata,
            query_indices=query_indices,
            config_name=config_name,
        )

    # --------------------------------------------------------
    # COMPARE
    # --------------------------------------------------------

    comparison_df, summary_df = compare_results(
        baseline=all_results["baseline"],
        tags_focus=all_results["tags_focus"],
    )

    # --------------------------------------------------------
    # SAVE RESULTS
    # --------------------------------------------------------

    recommendations_path = (
        OUTPUT_DIR / "recommendation_comparison.csv"
    )

    summary_path = (
        OUTPUT_DIR / "recommendation_comparison_summary.csv"
    )

    comparison_df.to_csv(
        recommendations_path,
        index=False,
    )

    summary_df.to_csv(
        summary_path,
        index=False,
    )

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print("\n" + "=" * 70)
    print("FINAL SUMMARY")
    print("=" * 70)

    print(
        summary_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\nSaved:")
    print(recommendations_path)
    print(summary_path)

    print("\nCOMPARISON COMPLETED")


if __name__ == "__main__":
    main()
