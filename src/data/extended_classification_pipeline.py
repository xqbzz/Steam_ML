
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer


# ============================================================
# CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT_DIR / "data" / "raw" / "games" / "games.csv"
OUTPUT_DIR = ROOT_DIR / "data" / "processed"

SNAPSHOT_DATE = pd.Timestamp("2026-12-20")
RANDOM_STATE = 42

TARGET_COLUMN = "is_popular"

AGE_LABELS = [
    "Under 6 months",
    "6-12 months",
    "1-2 years",
    "2-5 years",
    "Over 5 years",
    "Unknown",
]


# ============================================================
# DATA LOADING
# ============================================================

def load_data():
    print("=" * 65)
    print("LOADING DATA")
    print("=" * 65)

    df = pd.read_csv(DATA_PATH, low_memory=False)

    required_columns = [
        "AppID",
        "Release date",
        "Price",
        "Positive",
        "Genres",
        "Tags",
        "Categories",
        "About the game",
        "Windows",
        "Mac",
        "Linux",
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    df["release_date"] = pd.to_datetime(
        df["Release date"],
        errors="coerce"
    )

    # Exclude games released after the dataset snapshot date.
    df = df[
        df["release_date"].isna()
        | (df["release_date"] <= SNAPSHOT_DATE)
    ].copy()

    df["Positive"] = pd.to_numeric(
        df["Positive"],
        errors="coerce"
    ).fillna(0)

    df[TARGET_COLUMN] = (
        df["Positive"] > 1000
    ).astype("int8")

    df.reset_index(drop=True, inplace=True)

    print(f"Dataset shape: {df.shape}")
    print(f"Popular games: {df[TARGET_COLUMN].sum():,}")
    print(
        f"Popularity rate: "
        f"{df[TARGET_COLUMN].mean() * 100:.2f}%"
    )

    return df


# ============================================================
# LIST PARSING
# ============================================================

def parse_list(value):
    if pd.isna(value):
        return []

    return [
        item.strip()
        for item in str(value).split(",")
        if item.strip()
    ]


def prepare_list_columns(df):
    result = df.copy()

    for column in [
        "Genres",
        "Tags",
        "Categories",
    ]:
        result[column + "_list"] = (
            result[column].apply(parse_list)
        )

    return result


# ============================================================
# AGE FEATURES
# ============================================================

def create_age_group(release_dates):
    age_days = (
        SNAPSHOT_DATE - release_dates
    ).dt.days

    conditions = [
        age_days < 183,
        age_days < 365,
        age_days < 730,
        age_days < 1825,
        age_days >= 1825,
    ]

    choices = [
        "Under 6 months",
        "6-12 months",
        "1-2 years",
        "2-5 years",
        "Over 5 years",
    ]

    age_group = np.select(
        conditions,
        choices,
        default="Unknown"
    )

    # Invalid or missing dates are assigned Unknown.
    age_group = np.where(
        release_dates.isna() | (age_days < 0),
        "Unknown",
        age_group
    )

    return pd.Series(
        age_group,
        index=release_dates.index,
        dtype="object"
    )


# ============================================================
# SPLIT DATA
# ============================================================

def split_data(df):
    y = df[TARGET_COLUMN]
    indices = df.index

    train_idx, temp_idx = train_test_split(
        indices,
        test_size=0.4,
        random_state=RANDOM_STATE,
        stratify=y
    )

    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=0.5,
        random_state=RANDOM_STATE,
        stratify=y.loc[temp_idx]
    )

    print("\n" + "=" * 65)
    print("DATA SPLIT")
    print("=" * 65)

    for name, idx in [
        ("Train", train_idx),
        ("Validation", val_idx),
        ("Test", test_idx),
    ]:
        print(
            f"{name}: {len(idx):,} rows | "
            f"popular: {y.loc[idx].mean() * 100:.2f}%"
        )

    assert len(set(train_idx) & set(val_idx)) == 0
    assert len(set(train_idx) & set(test_idx)) == 0
    assert len(set(val_idx) & set(test_idx)) == 0

    return train_idx, val_idx, test_idx


# ============================================================
# FEATURE ENCODING
# ============================================================

def encode_multilabel(train_df, val_df, test_df, column):
    """
    Fit vocabulary only on training data.
    Validation and test can only use known training labels.
    """

    encoder = MultiLabelBinarizer()

    train_values = encoder.fit_transform(
        train_df[column]
    )

    val_values = encoder.transform(
        val_df[column]
    )

    test_values = encoder.transform(
        test_df[column]
    )

    feature_names = [
        f"{column}_{item}"
        for item in encoder.classes_
    ]

    train_encoded = pd.DataFrame(
        train_values,
        index=train_df.index,
        columns=feature_names,
        dtype="float32"
    )

    val_encoded = pd.DataFrame(
        val_values,
        index=val_df.index,
        columns=feature_names,
        dtype="float32"
    )

    test_encoded = pd.DataFrame(
        test_values,
        index=test_df.index,
        columns=feature_names,
        dtype="float32"
    )

    return (
        train_encoded,
        val_encoded,
        test_encoded,
        encoder
    )


# ============================================================
# BASE FEATURES
# ============================================================

def create_base_features(
    train_df,
    val_df,
    test_df
):
    datasets = [
        train_df,
        val_df,
        test_df
    ]

    # Price imputation is fitted on train only.
    train_prices = pd.to_numeric(
        train_df["Price"],
        errors="coerce"
    )

    price_median = train_prices.median()

    if pd.isna(price_median):
        price_median = 0.0

    feature_frames = []

    for data in datasets:
        features = pd.DataFrame(index=data.index)

        price = pd.to_numeric(
            data["Price"],
            errors="coerce"
        ).fillna(price_median)

        features["log_price"] = np.log1p(
            price.clip(lower=0)
        ).astype("float32")

        features["platform_count"] = (
            data[["Windows", "Mac", "Linux"]]
            .fillna(False)
            .astype(bool)
            .sum(axis=1)
            .astype("float32")
        )

        age_group = create_age_group(
            data["release_date"]
        )

        age_dummies = pd.get_dummies(
            age_group,
            dtype="float32"
        )

        age_dummies = age_dummies.reindex(
            columns=AGE_LABELS,
            fill_value=0
        )

        age_dummies.columns = [
            f"age_{column}"
            for column in age_dummies.columns
        ]

        features = pd.concat(
            [features, age_dummies],
            axis=1
        )

        feature_frames.append(features)

    # Genre vocabulary is also fitted on train only.
    genre_encoded = encode_multilabel(
        train_df,
        val_df,
        test_df,
        "Genres_list"
    )

    train_features = pd.concat(
        [feature_frames[0], genre_encoded[0]],
        axis=1
    )

    val_features = pd.concat(
        [feature_frames[1], genre_encoded[1]],
        axis=1
    )

    test_features = pd.concat(
        [feature_frames[2], genre_encoded[2]],
        axis=1
    )

    return (
        train_features,
        val_features,
        test_features,
        genre_encoded[3]
    )


# ============================================================
# EXTENDED FEATURES
# ============================================================

def create_extended_features(
    train_df,
    val_df,
    test_df,
    base_features
):
    datasets = [
        train_df,
        val_df,
        test_df
    ]

    additional_frames = []

    for data in datasets:
        extra = pd.DataFrame(index=data.index)

        extra["tags_count"] = (
            data["Tags_list"]
            .apply(len)
            .astype("float32")
        )

        extra["categories_count"] = (
            data["Categories_list"]
            .apply(len)
            .astype("float32")
        )

        extra["description_length"] = (
            data["About the game"]
            .fillna("")
            .astype(str)
            .str.len()
            .astype("float32")
        )

        additional_frames.append(extra)

    tags_encoded = encode_multilabel(
        train_df,
        val_df,
        test_df,
        "Tags_list"
    )

    categories_encoded = encode_multilabel(
        train_df,
        val_df,
        test_df,
        "Categories_list"
    )

    extended_features = []

    for i in range(3):
        parts = [
            base_features[i],
            additional_frames[i],
            tags_encoded[i],
            categories_encoded[i],
        ]

        extended_features.append(
            pd.concat(parts, axis=1).astype("float32")
        )

    return (
        extended_features[0],
        extended_features[1],
        extended_features[2],
        tags_encoded[3],
        categories_encoded[3]
    )


# ============================================================
# MAIN
# ============================================================

def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    df = load_data()
    df = prepare_list_columns(df)

    train_idx, val_idx, test_idx = split_data(df)

    train_df = df.loc[train_idx].copy()
    val_df = df.loc[val_idx].copy()
    test_df = df.loc[test_idx].copy()

    # Build baseline features.
    (
        X_train_base,
        X_val_base,
        X_test_base,
        genre_encoder
    ) = create_base_features(
        train_df,
        val_df,
        test_df
    )

    # Build extended features.
    (
        X_train_ext,
        X_val_ext,
        X_test_ext,
        tags_encoder,
        categories_encoder
    ) = create_extended_features(
        train_df,
        val_df,
        test_df,
        (
            X_train_base,
            X_val_base,
            X_test_base
        )
    )

    y_train = train_df[TARGET_COLUMN]
    y_val = val_df[TARGET_COLUMN]
    y_test = test_df[TARGET_COLUMN]

    print("\n" + "=" * 65)
    print("FEATURE DIMENSIONS")
    print("=" * 65)

    print("\nBASELINE:")
    print("Train:", X_train_base.shape)
    print("Validation:", X_val_base.shape)
    print("Test:", X_test_base.shape)

    print("\nEXTENDED:")
    print("Train:", X_train_ext.shape)
    print("Validation:", X_val_ext.shape)
    print("Test:", X_test_ext.shape)

    print("\n" + "=" * 65)
    print("ENCODER INFORMATION")
    print("=" * 65)

    print("Genres:", len(genre_encoder.classes_))
    print("Tags:", len(tags_encoder.classes_))
    print("Categories:", len(categories_encoder.classes_))

    print("\n" + "=" * 65)
    print("FEATURE VALIDATION")
    print("=" * 65)

    for name, X in [
        ("Baseline train", X_train_base),
        ("Extended train", X_train_ext),
        ("Extended validation", X_val_ext),
        ("Extended test", X_test_ext),
    ]:
        print(
            f"{name}: "
            f"NaN={X.isna().sum().sum()}, "
            f"Inf={np.isinf(X.to_numpy()).sum()}"
        )

    # Save split indices for reproducibility.
    split_df = pd.DataFrame({
        "row_index": (
            list(train_idx)
            + list(val_idx)
            + list(test_idx)
        ),
        "split": (
            ["train"] * len(train_idx)
            + ["validation"] * len(val_idx)
            + ["test"] * len(test_idx)
        )
    })

    split_df.to_csv(
        OUTPUT_DIR / "classification_splits.csv",
        index=False
    )

    # Save feature names for documentation.
    feature_manifest = pd.DataFrame({
        "feature": X_train_ext.columns,
        "dtype": X_train_ext.dtypes.astype(str).values,
        "in_baseline": [
            col in X_train_base.columns
            for col in X_train_ext.columns
        ]
    })

    feature_manifest.to_csv(
        OUTPUT_DIR / "extended_feature_manifest.csv",
        index=False
    )

    print("\nSaved:")
    print(OUTPUT_DIR / "classification_splits.csv")
    print(OUTPUT_DIR / "extended_feature_manifest.csv")

    print("\nPipeline preparation completed.")


if __name__ == "__main__":
    main()
