
import pandas as pd
import numpy as np

from pathlib import Path
from scipy.sparse import load_npz
from sklearn.neighbors import NearestNeighbors


# ============================================================
# CONFIG
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT_DIR / "data" / "processed" / "recommendations"

FEATURES_PATH = DATA_DIR / "recommendation_features.npz"
METADATA_PATH = DATA_DIR / "recommendation_metadata.csv"

TOP_N = 10


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 65)
print("TESTING RECOMMENDATION SYSTEM")
print("=" * 65)

X = load_npz(FEATURES_PATH)

metadata = pd.read_csv(
    METADATA_PATH,
    low_memory=False
)

print(f"\nFeature matrix: {X.shape}")
print(f"Metadata: {metadata.shape}")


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
# RECOMMENDATION FUNCTION
# ============================================================

def recommend_games(game_name, top_n=TOP_N):

    matches = metadata[
        metadata["Name"].str.contains(
            game_name,
            case=False,
            na=False,
            regex=False
        )
    ]

    if matches.empty:
        print(f"\nGame not found: {game_name}")
        return None

    print("\nSEARCH RESULTS")
    print("-" * 65)

    for i, (_, row) in enumerate(matches.head(10).iterrows()):
        print(f"{i}. {row['Name']} (AppID: {row['AppID']})")

    # Для теста выбираем первое совпадение.
    game_index = matches.index[0]

    distances, indices = model.kneighbors(
        X[game_index],
        n_neighbors=top_n + 1
    )

    results = []

    for distance, index in zip(distances[0], indices[0]):

        if index == game_index:
            continue

        row = metadata.iloc[index]

        similarity = 1 - distance

        results.append({
            "Name": row["Name"],
            "AppID": row["AppID"],
            "Similarity": round(float(similarity), 4),
            "Price": row["Price"],
            "Genres": row["Genres"],
        })

        if len(results) >= top_n:
            break

    recommendations = pd.DataFrame(results)

    print(f"\nTOP {top_n} RECOMMENDATIONS")
    print("=" * 100)

    print(
        recommendations.to_string(index=False)
    )

    return recommendations


# ============================================================
# TEST
# ============================================================

test_games = [
    "The Witcher 3",
    "Stardew Valley",
    "Counter-Strike 2",
    "Terraria",
    "Hollow Knight",
]

for game in test_games:

    print("\n\n" + "#" * 65)
    print(f"QUERY: {game}")
    print("#" * 65)

    recommend_games(game)


print("\nRECOMMENDATION TEST COMPLETED")
