
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MultiLabelBinarizer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


# ==========================================
# 1. SETTINGS
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "games"
    / "games.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "outputs"
)

OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

REFERENCE_DATE = pd.Timestamp("2026-12-20")

AGE_ORDER = [
    "Over 5 years",
    "2-5 years",
    "1-2 years",
    "6-12 months",
    "Under 6 months"
]

THRESHOLDS = [
    0.01, 0.02, 0.03, 0.04, 0.05,
    0.075, 0.10, 0.125, 0.15, 0.175,
    0.20, 0.25, 0.30, 0.35, 0.40,
    0.45, 0.50
]


# ==========================================
# 2. AGE CATEGORIES
# ==========================================

def assign_age_category(release_date):

    if pd.isna(release_date):
        return None

    if release_date > REFERENCE_DATE:
        return None

    if release_date >= REFERENCE_DATE - pd.DateOffset(months=6):
        return "Under 6 months"

    elif release_date >= REFERENCE_DATE - pd.DateOffset(months=12):
        return "6-12 months"

    elif release_date >= REFERENCE_DATE - pd.DateOffset(years=2):
        return "1-2 years"

    elif release_date >= REFERENCE_DATE - pd.DateOffset(years=5):
        return "2-5 years"

    return "Over 5 years"


# ==========================================
# 3. LOAD DATA
# ==========================================

def load_data():

    print("Loading dataset...")

    df = pd.read_csv(
        DATA_PATH,
        usecols=[
            "AppID",
            "Release date",
            "Windows",
            "Mac",
            "Linux",
            "Price",
            "Genres",
            "Positive"
        ],
        low_memory=False
    )

    print(f"Loaded games: {len(df):,}")

    return df


# ==========================================
# 4. FEATURE ENGINEERING
# ==========================================

def prepare_features(df):

    df = df.copy()

    df["Release date"] = pd.to_datetime(
        df["Release date"],
        format="%b %d, %Y",
        errors="coerce"
    )

    df["age_category"] = df["Release date"].apply(
        assign_age_category
    )

    df = df.dropna(subset=["age_category"]).copy()

    # Platform count
    platform_columns = ["Windows", "Mac", "Linux"]

    for column in platform_columns:
        df[column] = df[column].fillna(False).astype(int)

    df["platform_count"] = df[platform_columns].sum(axis=1)

    # Price
    df["Price"] = pd.to_numeric(
        df["Price"],
        errors="coerce"
    )

    df["Price"] = df["Price"].fillna(
        df["Price"].median()
    )

    df["log_price"] = np.log1p(
        df["Price"].clip(lower=0)
    )

    # Target
    y = (df["Positive"] > 1000).astype(int)

    # Age encoding
    df["age_category"] = pd.Categorical(
        df["age_category"],
        categories=AGE_ORDER,
        ordered=True
    )

    age_features = pd.get_dummies(
        df["age_category"],
        prefix="age",
        drop_first=True,
        dtype=int
    )

    # Genre encoding
    def parse_genres(value):

        if pd.isna(value) or not str(value).strip():
            return ["Unknown"]

        return [
            genre.strip()
            for genre in str(value).split(",")
            if genre.strip()
        ]

    genre_lists = df["Genres"].apply(parse_genres)

    mlb = MultiLabelBinarizer()

    genre_matrix = mlb.fit_transform(genre_lists)

    genre_features = pd.DataFrame(
        genre_matrix,
        columns=[
            f"genre_{genre}"
            for genre in mlb.classes_
        ],
        index=df.index
    )

    # Combine
    X = pd.concat(
        [
            df[["log_price", "platform_count"]],
            age_features,
            genre_features
        ],
        axis=1
    )

    print(f"\nGames: {len(df):,}")
    print(f"Features: {X.shape[1]}")
    print(f"Popular games: {y.sum():,}")
    print(f"Popularity rate: {y.mean() * 100:.2f}%")

    return X, y


# ==========================================
# 5. BUILD MODEL
# ==========================================

def build_model():

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                StandardScaler(),
                ["log_price", "platform_count"]
            )
        ],
        remainder="passthrough"
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                LogisticRegression(
                    max_iter=1000,
                    solver="lbfgs",
                    class_weight=None,
                    random_state=42
                )
            )
        ]
    )

    return model


# ==========================================
# 6. EVALUATE THRESHOLDS
# ==========================================

def evaluate_thresholds(y_true, probabilities):

    results = []

    for threshold in THRESHOLDS:

        predictions = (
            probabilities >= threshold
        ).astype(int)

        results.append({
            "threshold": threshold,
            "predicted_popular": int(predictions.sum()),
            "precision": precision_score(
                y_true,
                predictions,
                zero_division=0
            ),
            "recall": recall_score(
                y_true,
                predictions,
                zero_division=0
            ),
            "f1": f1_score(
                y_true,
                predictions,
                zero_division=0
            ),
            "accuracy": accuracy_score(
                y_true,
                predictions
            )
        })

    return pd.DataFrame(results)


# ==========================================
# 7. FINAL TEST
# ==========================================

def evaluate_test(y_test, probabilities, threshold):

    predictions = (
        probabilities >= threshold
    ).astype(int)

    print("\n" + "=" * 70)
    print("FINAL TEST RESULTS")
    print("=" * 70)

    print(f"Selected threshold: {threshold:.3f}")

    print(
        f"ROC-AUC: {roc_auc_score(y_test, probabilities):.4f}"
    )

    print(
        f"PR-AUC: {average_precision_score(y_test, probabilities):.4f}"
    )

    print(
        f"Accuracy: {accuracy_score(y_test, predictions):.4f}"
    )

    print(
        f"Precision: {precision_score(y_test, predictions, zero_division=0):.4f}"
    )

    print(
        f"Recall: {recall_score(y_test, predictions, zero_division=0):.4f}"
    )

    print(
        f"F1-score: {f1_score(y_test, predictions, zero_division=0):.4f}"
    )

    print("\nConfusion matrix:")

    print(confusion_matrix(y_test, predictions))

    print(
        f"\nPredicted popular games: {predictions.sum():,}"
    )

    print(
        f"Actually popular games: {y_test.sum():,}"
    )


# ==========================================
# 8. MAIN
# ==========================================

def main():

    df = load_data()

    X, y = prepare_features(df)

    # First split: 80% train+validation, 20% test
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Second split: 75% of 80% = 60% total train
    # 25% of 80% = 20% total validation
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=0.25,
        random_state=42,
        stratify=y_train_val
    )

    print("\n" + "=" * 70)
    print("DATA SPLIT")
    print("=" * 70)

    print(f"Train: {len(X_train):,}")
    print(f"Validation: {len(X_val):,}")
    print(f"Test: {len(X_test):,}")

    # Train
    print("\nTraining model...")

    model = build_model()

    model.fit(X_train, y_train)

    # Validation probabilities
    val_probabilities = model.predict_proba(X_val)[:, 1]

    print("\n" + "=" * 70)
    print("VALIDATION PERFORMANCE")
    print("=" * 70)

    print(
        f"ROC-AUC: {roc_auc_score(y_val, val_probabilities):.4f}"
    )

    print(
        f"PR-AUC: {average_precision_score(y_val, val_probabilities):.4f}"
    )

    # Threshold comparison
    threshold_results = evaluate_thresholds(
        y_val,
        val_probabilities
    )

    threshold_results.to_csv(
        OUTPUT_PATH / "threshold_validation.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 70)
    print("THRESHOLD COMPARISON ON VALIDATION")
    print("=" * 70)

    print(
        threshold_results.round(4).to_string(index=False)
    )

    # Select threshold with best F1
    best_index = threshold_results["f1"].idxmax()

    best_threshold = float(
        threshold_results.loc[best_index, "threshold"]
    )

    print("\n" + "=" * 70)
    print("SELECTED THRESHOLD")
    print("=" * 70)

    print(f"Threshold: {best_threshold:.3f}")

    print(
        f"Validation F1: "
        f"{threshold_results.loc[best_index, 'f1']:.4f}"
    )

    # Final test
    test_probabilities = model.predict_proba(X_test)[:, 1]

    evaluate_test(
        y_test,
        test_probabilities,
        best_threshold
    )

    print("\nResults saved in data/outputs/")


if __name__ == "__main__":
    main()
