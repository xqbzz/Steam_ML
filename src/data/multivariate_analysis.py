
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
# 1. PATHS AND SETTINGS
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

    # Remove future releases and missing dates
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

    # Target variable
    df["is_popular"] = (
        df["Positive"] > 1000
    ).astype(int)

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

    # Genre processing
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

    # Combine features
    numeric_features = df[
        ["log_price", "platform_count"]
    ]

    X = pd.concat(
        [
            numeric_features,
            age_features,
            genre_features
        ],
        axis=1
    )

    y = df["is_popular"]

    print(f"Games after filtering: {len(df):,}")
    print(f"Features: {X.shape[1]}")
    print(f"Popular games: {y.sum():,}")
    print(f"Popularity rate: {y.mean() * 100:.2f}%")

    return X, y


# ==========================================
# 5. BUILD MODEL
# ==========================================

def build_model(X):

    numeric_columns = [
        "log_price",
        "platform_count"
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                StandardScaler(),
                numeric_columns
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
# 6. MODEL EVALUATION
# ==========================================

def evaluate_model(model, X_test, y_test):

    probabilities = model.predict_proba(X_test)[:, 1]

    predictions = (
        probabilities >= 0.5
    ).astype(int)

    print("\n" + "=" * 70)
    print("MODEL PERFORMANCE")
    print("=" * 70)

    print(f"ROC-AUC: {roc_auc_score(y_test, probabilities):.4f}")

    print(
        f"PR-AUC: {average_precision_score(y_test, probabilities):.4f}"
    )

    print(f"Accuracy: {accuracy_score(y_test, predictions):.4f}")

    print(f"Precision: {precision_score(y_test, predictions, zero_division=0):.4f}")

    print(f"Recall: {recall_score(y_test, predictions, zero_division=0):.4f}")

    print(f"F1-score: {f1_score(y_test, predictions, zero_division=0):.4f}")

    print("\nConfusion matrix:")

    print(confusion_matrix(y_test, predictions))


# ==========================================
# 7. FEATURE IMPORTANCE
# ==========================================

def analyze_coefficients(model):

    preprocessor = model.named_steps["preprocessor"]

    classifier = model.named_steps["classifier"]

    feature_names = preprocessor.get_feature_names_out()

    coefficients = classifier.coef_[0]

    results = pd.DataFrame({
        "feature": feature_names,
        "coefficient": coefficients,
        "odds_ratio": np.exp(coefficients)
    })

    results["abs_coefficient"] = (
        results["coefficient"].abs()
    )

    results = results.sort_values(
        "abs_coefficient",
        ascending=False
    )

    results.to_csv(
        OUTPUT_PATH / "multivariate_coefficients.csv",
        index=False,
        encoding="utf-8-sig"
    )

    print("\n" + "=" * 70)
    print("TOP POSITIVE FEATURES")
    print("=" * 70)

    print(
        results.sort_values(
            "coefficient",
            ascending=False
        ).head(15)[
            ["feature", "coefficient", "odds_ratio"]
        ].round(4).to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("TOP NEGATIVE FEATURES")
    print("=" * 70)

    print(
        results.sort_values(
            "coefficient",
            ascending=True
        ).head(15)[
            ["feature", "coefficient", "odds_ratio"]
        ].round(4).to_string(index=False)
    )


# ==========================================
# 8. MAIN
# ==========================================

def main():

    df = load_data()

    X, y = prepare_features(df)

    print("\nSplitting dataset...")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print(f"Train size: {len(X_train):,}")
    print(f"Test size: {len(X_test):,}")

    print("\nTraining logistic regression...")

    model = build_model(X)

    model.fit(X_train, y_train)

    print("Training completed.")

    evaluate_model(
        model,
        X_test,
        y_test
    )

    analyze_coefficients(model)

    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETED")
    print("=" * 70)

    print("Results saved in data/outputs/")


if __name__ == "__main__":
    main()
