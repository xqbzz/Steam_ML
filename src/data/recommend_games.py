
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import load_npz
from sklearn.neighbors import NearestNeighbors


# ============================================================
# PATHS
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT_DIR / "data" / "processed" / "recommendations"
MODEL_DIR = ROOT_DIR / "models" / "recommendations"

FEATURES_PATH = DATA_DIR / "recommendation_features.npz"
METADATA_PATH = DATA_DIR / "recommendation_metadata.csv"
ARTIFACTS_PATH = MODEL_DIR / "recommendation_artifacts.joblib"


# ============================================================
# RECOMMENDATION SYSTEM
# ============================================================

class GameRecommender:

    def __init__(self):
        print("Loading recommendation data...")

        self.features = load_npz(FEATURES_PATH)
        self.metadata = pd.read_csv(METADATA_PATH)

        self.metadata["AppID"] = (
            pd.to_numeric(self.metadata["AppID"], errors="coerce")
            .astype("Int64")
        )

        self.artifacts = joblib.load(ARTIFACTS_PATH)

        if self.features.shape[0] != len(self.metadata):
            raise ValueError(
                "Feature matrix and metadata have different row counts."
            )

        self.model = NearestNeighbors(
            metric="cosine",
            algorithm="brute",
            n_jobs=-1
        )

        print("Fitting nearest neighbors model...")
        self.model.fit(self.features)

        print("Recommendation system ready.")
        print(f"Games: {self.features.shape[0]:,}")
        print(f"Features: {self.features.shape[1]:,}")

    # --------------------------------------------------------
    # SEARCH GAME
    # --------------------------------------------------------

    def search_game(self, query, limit=10):

        if isinstance(query, (int, np.integer)):
            matches = self.metadata[
                self.metadata["AppID"] == int(query)
            ]

        elif isinstance(query, str) and query.strip().isdigit():
            matches = self.metadata[
                self.metadata["AppID"] == int(query.strip())
            ]

        else:
            query = str(query).strip().lower()

            matches = self.metadata[
                self.metadata["Name"]
                .fillna("")
                .str.lower()
                .str.contains(query, regex=False)
            ]

        if matches.empty:
            print(f"No games found for: {query}")
            return pd.DataFrame()

        return matches.head(limit).copy()

    # --------------------------------------------------------
    # RECOMMEND GAMES
    # --------------------------------------------------------

    def recommend(self, query, top_n=10):

        matches = self.search_game(query)

        if matches.empty:
            return pd.DataFrame()

        if len(matches) > 1:
            print("\nSeveral games found:")
            print(
                matches[["AppID", "Name"]]
                .to_string(index=False)
            )

            print("\nPlease use an exact AppID.")
            return pd.DataFrame()

        game_index = matches.index[0]
        source_game = matches.iloc[0]

        distances, indices = self.model.kneighbors(
            self.features[game_index],
            n_neighbors=min(top_n + 1, len(self.metadata))
        )

        recommendations = []

        for distance, index in zip(distances[0], indices[0]):

            candidate = self.metadata.iloc[index]

            if candidate["AppID"] == source_game["AppID"]:
                continue

            recommendations.append({
                "AppID": candidate["AppID"],
                "Name": candidate["Name"],
                "Price": candidate["Price"],
                "Similarity": round(1 - float(distance), 4)
            })

            if len(recommendations) == top_n:
                break

        result = pd.DataFrame(recommendations)

        print("\n" + "=" * 70)
        print(f"RECOMMENDATIONS FOR: {source_game['Name']}")
        print("=" * 70)

        if not result.empty:
            print(result.to_string(index=False))

        return result


# ============================================================
# MANUAL TEST
# ============================================================

if __name__ == "__main__":

    recommender = GameRecommender()

    # Test by game name
    recommender.recommend("Stardew Valley", top_n=10)

    # Test by AppID
    recommender.recommend(292030, top_n=10)
