
import pandas as pd
import numpy as np

from pathlib import Path
from scipy.sparse import load_npz
from sklearn.neighbors import NearestNeighbors


ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT_DIR / "data" / "processed" / "recommendations"

FEATURES_PATH = DATA_DIR / "recommendation_features.npz"
METADATA_PATH = DATA_DIR / "recommendation_metadata.csv"

TOP_N = 10


# ============================================================
# LOAD DATA
# ============================================================

print("=" * 65)
print("RECOMMENDATION SYSTEM EVALUATION")
print("=" * 65)

X = load_npz(FEATURES_PATH)

metadata = pd.read_csv(
    METADATA_PATH,
    low_memory=False
).reset_index(drop=True)

print(f"Features: {X.shape}")
print(f"Metadata: {metadata.shape}")


# ============================================================
# BUILD MODEL
# ============================================================

model = NearestNeighbors(
    metric="cosine",
    algorithm="brute",
    n_jobs=-1
)

model.fit(X)

print("Model fitted successfully.")


# ============================================================
# RECOMMENDATIONS BY APPID
# ============================================================

def recommend_by_appid(app_id, top_n=TOP_N):

    matches = metadata.index[
        metadata["AppID"] == app_id
    ].tolist()

    if not matches:
        print(f"AppID {app_id} not found.")
        return None

    game_index = matches[0]

    distances, indices = model.kneighbors(
        X[game_index],
        n_neighbors=top_n + 1
    )

    results = []

    for distance, index in zip(distances[0], indices[0]):

        if index == game_index:
            continue

        row = metadata.iloc[index]

        results.append({
            "Name": row["Name"],
            "AppID": row["AppID"],
            "Similarity": round(float(1 - distance), 4),
            "Price": row["Price"],
            "Genres": row["Genres"]
        })

        if len(results) >= top_n:
            break

    return pd.DataFrame(results)


# ============================================================
# TEST CASES
# ============================================================

test_games = {
    "The Witcher 3": 292030,
    "Stardew Valley": 413150,
    "Counter-Strike 2": 730,
    "Terraria": 105600,
    "Hollow Knight": 367520
}


# ============================================================
# RUN EVALUATION
# ============================================================

all_results = []

for game_name, app_id in test_games.items():

    print("\n" + "=" * 65)
    print(f"QUERY: {game_name} | AppID: {app_id}")
    print("=" * 65)

    recommendations = recommend_by_appid(app_id)

    if recommendations is None:
        continue

    print(recommendations.to_string(index=False))

    recommendations["Query"] = game_name

    all_results.append(recommendations)


# ============================================================
# SAVE RESULTS
# ============================================================

if all_results:

    evaluation_df = pd.concat(
        all_results,
        ignore_index=True
    )

    output_path = DATA_DIR / "recommendation_test_results.csv"

    evaluation_df.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nResults saved:")
    print(output_path)


print("\nEVALUATION COMPLETED")
