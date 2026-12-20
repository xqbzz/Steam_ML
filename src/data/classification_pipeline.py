
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler


# ============================================================
# SETTINGS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "games"
    / "games.csv"
)

REFERENCE_DATE = pd.Timestamp("2026-12-20")

POPULARITY_THRESHOLD = 1000
RANDOM_STATE = 42

AGE_ORDER = [
    "Over 5 years",
    "2-5 years",
    "1-2 years",
    "6-12 months",
    "Under 6 months",
]


# ============================================================
# 1. LOAD DATA
# ============================================================

def load_data():

    columns = [
        "AppID",
        "Name",
        "Release date",
        "Windows",
        "Mac",
        "Linux",
        "Price",
        "Genres",
        "Positive",
        "Negative",
        "Peak CCU",
        "Estimated owners",
    ]

    df = pd.read_csv(
        DATA_PATH,
        usecols=columns,
        low_memory=False,
    )

    print(f"Loaded games: {len(df):,}")

    return df


# ============================================================
# 2. GAME AGE
# ============================================================

def assign_age_category(release_date):

    if pd.isna(release_date):
        return None

    if release_date > REFERENCE_DATE:
        return None

    if release_date >= REFERENCE_DATE - pd.DateOffset(months=6):
        return "Under 6 months"

    if release_date >= REFERENCE_DATE - pd.DateOffset(months=12):
        return "6-12 months"

    if release_date >= REFERENCE_DATE - pd.DateOffset(years=2):
        return "1-2 years"

    if release_date >= REFERENCE_DATE - pd.DateOffset(years=5):
        return "2-5 years"

    return "Over 5 years"


# ============================================================
# 3. GENRE PROCESSING
# ============================================================

def parse_genres(value):

    if pd.isna(value) or not str(value).strip():
        return ["Unknown genre"]

    genres = [
        genre.strip()
        for genre in str(value).split(",")
        if genre.strip()
    ]

    return genres if genres else ["Unknown genre"]


# ============================================================
# 4. FEATURE ENGINEERING
# ============================================================

def prepare_features(df):

    df = df.copy()

    # Release date
    df["Release date"] = pd.to_datetime(
        df["Release date"],
        format="%b %d, %Y",
        errors="coerce",
    )

    df["age_group"] = df["Release date"].apply(
        assign_age_category
    )

    # Exclude invalid dates and future releases
    df = df.dropna(subset=["age_group"]).copy()

    # Platform count
    platform_columns = ["Windows", "Mac", "Linux"]

    for column in platform_columns:
        df[column] = df[column].fillna(False).astype(int)

    df["platform_count"] = df[platform_columns].sum(axis=1)

    # Price
    df["Price"] = pd.to_numeric(
        df["Price"],
        errors="coerce",
    )

    df["Price"] = df["Price"].fillna(
        df["Price"].median()
    )

    df["log_price"] = np.log1p(
        df["Price"].clip(lower=0)
    )

    # Age encoding
    df["age_group"] = pd.Categorical(
        df["age_group"],
        categories=AGE_ORDER,
        ordered=True,
    )

    age_features = pd.get_dummies(
        df["age_group"],
        prefix="age",
        drop_first=True,
        dtype=int,
    )

    # Genre encoding
    genre_lists = df["Genres"].apply(parse_genres)

    mlb = MultiLabelBinarizer()

    genre_matrix = mlb.fit_transform(genre_lists)

    genre_features = pd.DataFrame(
        genre_matrix,
        columns=mlb.classes_,
        index=df.index,
    )

    # Final feature matrix
    X = pd.concat(
        [
            df[["log_price", "platform_count"]],
            age_features,
            genre_features,
        ],
        axis=1,
    )

    # Target
    y = (
        df["Positive"] > POPULARITY_THRESHOLD
    ).astype(int)

    print(f"Games after filtering: {len(df):,}")
    print(f"Features: {X.shape[1]}")
    print(f"Popular games: {y.sum():,}")
    print(f"Popularity rate: {y.mean() * 100:.2f}%")

    return df, X, y


# ============================================================
# 5. DATA SPLIT
# ============================================================

def split_data(X, y):

    X_train_val, X_test, y_train_val, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_train_val,
        y_train_val,
        test_size=0.25,
        random_state=RANDOM_STATE,
        stratify=y_train_val,
    )

    print("\nDATA SPLIT")
    print(f"Train: {len(X_train):,}")
    print(f"Validation: {len(X_val):,}")
    print(f"Test: {len(X_test):,}")

    return (
        X_train,
        X_val,
        X_test,
        y_train,
        y_val,
        y_test,
    )


# ============================================================
# 6. MODEL
# ============================================================

def build_classifier():

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                StandardScaler(),
                ["log_price", "platform_count"],
            ),
        ],
        remainder="passthrough",
    )

    model = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "classifier",
                HistGradientBoostingClassifier(
                    max_iter=150,
                    learning_rate=0.08,
                    max_leaf_nodes=31,
                    l2_regularization=1.0,
                    early_stopping=True,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    return model
