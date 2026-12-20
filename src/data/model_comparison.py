
from pathlib import Path
import time

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, MultiLabelBinarizer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix,
    precision_recall_curve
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

RANDOM_STATE = 42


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

    print("\nPreparing features...")

    df = df.copy()

    # Release date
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

    # Final feature matrix
    X = pd.concat(
        [
            df[["log_price", "platform_count"]],
            age_features,
            genre_features
        ],
        axis=1
    )

    print(f"Games: {len(df):,}")
    print(f"Features: {X.shape[1]}")
    print(f"Popular games: {y.sum():,}")
    print(f"Popularity rate: {y.mean() * 100:.2f}%")

    return X, y


# ==========================================
# 5. MODEL DEFINITIONS
# ==========================================

def build_models():

    models = {

        "Logistic Regression": Pipeline(
            steps=[
                (
                    "preprocessor",
                    ColumnTransformer(
                        transformers=[
                            (
                                "numeric",
                                StandardScaler(),
                                ["log_price", "platform_count"]
                            )
                        ],
                        remainder="passthrough"
                    )
                ),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=1000,
                        solver="lbfgs",
                        random_state=RANDOM_STATE
                    )
                )
            ]
        ),

        "Random Forest": Pipeline(
            steps=[
                (
                    "preprocessor",
                    ColumnTransformer(
                        transformers=[
                            (
                                "numeric",
                                StandardScaler(),
                                ["log_price", "platform_count"]
                            )
                        ],
                        remainder="passthrough"
                    )
                ),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=200,
                        max_depth=20,
                        min_samples_leaf=5,
                        n_jobs=-1,
                        random_state=RANDOM_STATE
                    )
                )
            ]
        ),

        "HistGradientBoosting": Pipeline(
            steps=[
                (
                    "preprocessor",
                    ColumnTransformer(
                        transformers=[
                            (
                                "numeric",
                                StandardScaler(),
                                ["log_price", "platform_count"]
                            )
                        ],
                        remainder="passthrough"
                    )
                ),
                (
                    "classifier",
                    HistGradientBoostingClassifier(
                        max_iter=150,
                        learning_rate=0.08,
                        max_leaf_nodes=31,
                        l2_regularization=1.0,
                        early_stopping=True,
                        random_state=RANDOM_STATE
                    )
                )
            ]
        )
    }

    return models


# ==========================================
# 6. SELECT THRESHOLD ON VALIDATION
# ==========================================

def find_best_threshold(y_true, probabilities):

    precision, recall, thresholds = precision_recall_curve(
        y_true,
        probabilities
    )

    # Last precision/recall values have no corresponding threshold
    precision = precision[:-1]
    recall = recall[:-1]

    f1_scores = (
        2 * precision * recall
        / (precision + recall + 1e-10)
    )

    best_index = np.argmax(f1_scores)

    return {
        "threshold": float(thresholds[best_index]),
        "precision": float(precision[best_index]),
        "recall": float(recall[best_index]),
        "f1": float(f1_scores[best_index])
    }


# ==========================================
# 7. EVALUATE MODEL
# ==========================================

def evaluate_model(model, X_val, y_val, X_test, y_test, model_name):

    print(f"\nTraining {model_name}...")

    start_time = time.perf_counter()

    model.fit(X_train, y_train)

    training_time = time.perf_counter() - start_time

    # Validation
    val_probabilities = model.predict_proba(X_val)[:, 1]

    threshold_result = find_best_threshold(
        y_val,
        val_probabilities
    )

    threshold = threshold_result["threshold"]

    # Test
    test_probabilities = model.predict_proba(X_test)[:, 1]

    test_predictions = (
        test_probabilities >= threshold
    ).astype(int)

    result = {
        "model": model_name,
        "threshold": threshold,
        "validation_f1": threshold_result["f1"],
        "training_time_seconds": training_time,
        "roc_auc": roc_auc_score(y_test, test_probabilities),
        "pr_auc": average_precision_score(y_test, test_probabilities),
        "accuracy": accuracy_score(y_test, test_predictions),
        "precision": precision_score(
            y_test,
            test_predictions,
            zero_division=0
        ),
        "recall": recall_score(
            y_test,
            test_predictions,
            zero_division=0
        ),
        "f1": f1_score(
            y_test,
            test_predictions,
            zero_division=0
        ),
        "predicted_popular": int(test_predictions.sum())
    }

    print(f"Training time: {training_time:.2f} seconds")
    print(f"Selected threshold: {threshold:.5f}")
    print(f"Validation F1: {threshold_result['f1']:.4f}")
    print(f"Test ROC-AUC: {result['roc_auc']:.4f}")
    print(f"Test PR-AUC: {result['pr_auc']:.4f}")
    print(f"Test Precision: {result['precision']:.4f}")
    print(f"Test Recall: {result['recall']:.4f}")
    print(f"Test F1: {result['f1']:.4f}")

    print("\nConfusion matrix:")
    print(confusion_matrix(y_test, test_predictions))

    return result


# ==========================================
# 8. MAIN
# ==========================================

def main():

    global X_train, y_train

    df = load_data()

    X, y = prepare_features(df)

    # 80% train+validation, 20% test
    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y
    )

    # 60% train, 20% validation
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=y_train_val
    )

    print("\n" + "=" * 70)
    print("DATA SPLIT")
    print("=" * 70)

    print(f"Train: {len(X_train):,}")
    print(f"Validation: {len(X_val):,}")
    print(f"Test: {len(X_test):,}")

    models = build_models()

    results = []

    for model_name, model in models.items():

        result = evaluate_model(
            model,
            X_val,
            y_val,
            X_test,
            y_test,
            model_name
        )

        results.append(result)

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        "f1",
        ascending=False
    )

    results_df.to_csv(
        OUTPUT_PATH / "model_comparison.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 90)
    print("FINAL MODEL COMPARISON")
    print("=" * 90)

    print(
        results_df.round(4).to_string(index=False)
    )

    print("\nResults saved in data/outputs/model_comparison.csv")


if __name__ == "__main__":
    main()
