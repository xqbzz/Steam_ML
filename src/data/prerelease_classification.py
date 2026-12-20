
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    precision_recall_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.utils.class_weight import compute_sample_weight


# ============================================================
# CONFIGURATION
# ============================================================

from extended_classification_pipeline import (
    load_data,
    TARGET_COLUMN,
    OUTPUT_DIR,
)

RANDOM_STATE = 42

SNAPSHOT_DATE = pd.Timestamp("2026-12-20")

MODEL_PARAMS = {
    "max_iter": 150,
    "learning_rate": 0.08,
    "max_leaf_nodes": 31,
    "l2_regularization": 1.0,
    "early_stopping": True,
    "random_state": RANDOM_STATE,
}


# ============================================================
# DATA PREPARATION
# ============================================================

def parse_list(value):
    """Convert comma-separated values into a list."""

    if isinstance(value, list):
        return value

    if pd.isna(value):
        return []

    if not isinstance(value, str):
        return []

    return [
        item.strip()
        for item in value.split(",")
        if item.strip()
    ]


def prepare_data():

    print("=" * 70)
    print("LOADING DATA")
    print("=" * 70)

    df = load_data()

    for column in ["Genres", "Tags", "Categories"]:
        if column in df.columns:
            df[column] = df[column].apply(parse_list)

    df = df.reset_index(drop=True)

    print(f"Dataset shape: {df.shape}")
    print(f"Popular games: {df[TARGET_COLUMN].sum():,}")
    print(
        f"Popularity rate: "
        f"{df[TARGET_COLUMN].mean() * 100:.2f}%"
    )

    return df


def split_data(df):

    train, temporary = train_test_split(
        df,
        test_size=0.4,
        random_state=RANDOM_STATE,
        stratify=df[TARGET_COLUMN],
    )

    val, test = train_test_split(
        temporary,
        test_size=0.5,
        random_state=RANDOM_STATE,
        stratify=temporary[TARGET_COLUMN],
    )

    train = train.reset_index(drop=True)
    val = val.reset_index(drop=True)
    test = test.reset_index(drop=True)

    print("\n" + "=" * 70)
    print("DATA SPLIT")
    print("=" * 70)

    for name, part in [
        ("Train", train),
        ("Validation", val),
        ("Test", test),
    ]:
        print(
            f"{name}: {len(part):,} rows | "
            f"popular: {part[TARGET_COLUMN].mean() * 100:.2f}%"
        )

    return train, val, test


# ============================================================
# FEATURE HELPERS
# ============================================================

def encode_multilabel(train, val, test, column, prefix):

    encoder = MultiLabelBinarizer()

    train_values = train[column].apply(parse_list)
    val_values = val[column].apply(parse_list)
    test_values = test[column].apply(parse_list)

    train_encoded = encoder.fit_transform(train_values)
    val_encoded = encoder.transform(val_values)
    test_encoded = encoder.transform(test_values)

    columns = [
        f"{prefix}_{label}"
        for label in encoder.classes_
    ]

    X_train = pd.DataFrame(
        train_encoded,
        columns=columns,
        index=train.index,
    )

    X_val = pd.DataFrame(
        val_encoded,
        columns=columns,
        index=val.index,
    )

    X_test = pd.DataFrame(
        test_encoded,
        columns=columns,
        index=test.index,
    )

    return X_train, X_val, X_test


def parse_platform(value):

    if isinstance(value, bool):
        return int(value)

    if pd.isna(value):
        return 0

    if isinstance(value, (int, float)):
        return int(value != 0)

    return int(str(value).strip().lower() in ["true", "1", "yes"])


def create_platform_count(df):

    columns = ["Windows", "Mac", "Linux"]

    available = [
        column for column in columns
        if column in df.columns
    ]

    if not available:
        return pd.Series(0, index=df.index)

    return df[available].apply(
        lambda column: column.map(parse_platform)
    ).sum(axis=1)


def create_age_features(train, val, test):

    labels = [
        "Under 6 months",
        "6-12 months",
        "1-2 years",
        "2-5 years",
        "Over 5 years",
        "Unknown",
    ]

    def get_age_group(df):

        dates = pd.to_datetime(
            df["Release date"],
            errors="coerce",
        )

        age_days = (SNAPSHOT_DATE - dates).dt.days

        result = pd.cut(
            age_days,
            bins=[-1, 183, 365, 730, 1825, np.inf],
            labels=labels[:-1],
        )

        return result.astype("object").fillna("Unknown")

    train_age = get_age_group(train)
    val_age = get_age_group(val)
    test_age = get_age_group(test)

    def encode(series, index):

        result = pd.get_dummies(series)

        result = result.reindex(
            columns=labels,
            fill_value=0,
        )

        result.columns = [
            f"age_{column}"
            for column in result.columns
        ]

        return result.astype(int).set_axis(index)

    return (
        encode(train_age, train.index),
        encode(val_age, val.index),
        encode(test_age, test.index),
    )


def create_numeric_features(train, val, test, column, new_name):

    train_values = pd.to_numeric(
        train[column],
        errors="coerce",
    )

    val_values = pd.to_numeric(
        val[column],
        errors="coerce",
    )

    test_values = pd.to_numeric(
        test[column],
        errors="coerce",
    )

    median = train_values.median()

    if pd.isna(median):
        median = 0

    train_values = train_values.fillna(median)
    val_values = val_values.fillna(median)
    test_values = test_values.fillna(median)

    return (
        train_values.rename(new_name),
        val_values.rename(new_name),
        test_values.rename(new_name),
    )


# ============================================================
# PRE-RELEASE FEATURES
# ============================================================

def create_prerelease_features(train, val, test):

    print("\nCreating pre-release features...")

    # Genres
    X_train_genres, X_val_genres, X_test_genres = (
        encode_multilabel(
            train,
            val,
            test,
            "Genres",
            "Genres_list",
        )
    )

    # Initial price
    train_price, val_price, test_price = (
        create_numeric_features(
            train,
            val,
            test,
            "Initial price",
            "initial_price",
        )
    )

    # Required age
    train_age, val_age, test_age = (
        create_numeric_features(
            train,
            val,
            test,
            "Required age",
            "required_age",
        )
    )

    # Log initial price
    train_price = np.log1p(train_price.clip(lower=0))
    val_price = np.log1p(val_price.clip(lower=0))
    test_price = np.log1p(test_price.clip(lower=0))

    train_price.name = "initial_price_log"
    val_price.name = "initial_price_log"
    test_price.name = "initial_price_log"

    train_age = train_age.clip(lower=0)
    val_age = val_age.clip(lower=0)
    test_age = test_age.clip(lower=0)

    # Platform count
    train_platforms = create_platform_count(train)
    val_platforms = create_platform_count(val)
    test_platforms = create_platform_count(test)

    train_platforms.name = "platform_count"
    val_platforms.name = "platform_count"
    test_platforms.name = "platform_count"

    # Genre only
    X_train_genre_only = X_train_genres.copy()
    X_val_genre_only = X_val_genres.copy()
    X_test_genre_only = X_test_genres.copy()

    # Genre + initial price + required age
    X_train_genre_price = pd.concat(
        [
            X_train_genres,
            train_price,
            train_age,
        ],
        axis=1,
    )

    X_val_genre_price = pd.concat(
        [
            X_val_genres,
            val_price,
            val_age,
        ],
        axis=1,
    )

    X_test_genre_price = pd.concat(
        [
            X_test_genres,
            test_price,
            test_age,
        ],
        axis=1,
    )

    # Pre-release proxy
    X_train_proxy = pd.concat(
        [
            X_train_genres,
            train_price,
            train_age,
            train_platforms,
        ],
        axis=1,
    )

    X_val_proxy = pd.concat(
        [
            X_val_genres,
            val_price,
            val_age,
            val_platforms,
        ],
        axis=1,
    )

    X_test_proxy = pd.concat(
        [
            X_test_genres,
            test_price,
            test_age,
            test_platforms,
        ],
        axis=1,
    )

    return {
        "Genre only": (
            X_train_genre_only,
            X_val_genre_only,
            X_test_genre_only,
        ),
        "Genre + Initial price + Required age": (
            X_train_genre_price,
            X_val_genre_price,
            X_test_genre_price,
        ),
        "Pre-release proxy": (
            X_train_proxy,
            X_val_proxy,
            X_test_proxy,
        ),
    }


# ============================================================
# EXTENDED FEATURES
# ============================================================

def create_extended_features(train, val, test):

    print("Creating extended features...")

    # Base features: genres
    X_train_genres, X_val_genres, X_test_genres = (
        encode_multilabel(
            train, val, test, "Genres", "Genres_list"
        )
    )

    # Tags
    X_train_tags, X_val_tags, X_test_tags = (
        encode_multilabel(
            train, val, test, "Tags", "Tags_list"
        )
    )

    # Categories
    X_train_categories, X_val_categories, X_test_categories = (
        encode_multilabel(
            train, val, test, "Categories", "Categories_list"
        )
    )

    # Age
    age_train, age_val, age_test = create_age_features(
        train, val, test
    )

    # Price
    price_train, price_val, price_test = (
        create_numeric_features(
            train, val, test, "Price", "log_price"
        )
    )

    price_train = np.log1p(price_train.clip(lower=0))
    price_val = np.log1p(price_val.clip(lower=0))
    price_test = np.log1p(price_test.clip(lower=0))

    price_train.name = "log_price"
    price_val.name = "log_price"
    price_test.name = "log_price"

    # Platform count
    platforms_train = create_platform_count(train)
    platforms_val = create_platform_count(val)
    platforms_test = create_platform_count(test)

    platforms_train.name = "platform_count"
    platforms_val.name = "platform_count"
    platforms_test.name = "platform_count"

    # List counts
    def list_count(df, column):
        return df[column].apply(
            lambda x: len(parse_list(x))
        )

    tags_count_train = list_count(train, "Tags").rename("tags_count")
    tags_count_val = list_count(val, "Tags").rename("tags_count")
    tags_count_test = list_count(test, "Tags").rename("tags_count")

    categories_count_train = list_count(
        train, "Categories"
    ).rename("categories_count")

    categories_count_val = list_count(
        val, "Categories"
    ).rename("categories_count")

    categories_count_test = list_count(
        test, "Categories"
    ).rename("categories_count")

    # Description length
    def description_length(df):

        if "About the game" not in df.columns:
            return pd.Series(0, index=df.index)

        return (
            df["About the game"]
            .fillna("")
            .astype(str)
            .str.len()
        )

    description_train = description_length(train).rename(
        "description_length"
    )

    description_val = description_length(val).rename(
        "description_length"
    )

    description_test = description_length(test).rename(
        "description_length"
    )

    X_train = pd.concat(
        [
            X_train_genres,
            X_train_tags,
            X_train_categories,
            age_train,
            price_train,
            platforms_train,
            tags_count_train,
            categories_count_train,
            description_train,
        ],
        axis=1,
    )

    X_val = pd.concat(
        [
            X_val_genres,
            X_val_tags,
            X_val_categories,
            age_val,
            price_val,
            platforms_val,
            tags_count_val,
            categories_count_val,
            description_val,
        ],
        axis=1,
    )

    X_test = pd.concat(
        [
            X_test_genres,
            X_test_tags,
            X_test_categories,
            age_test,
            price_test,
            platforms_test,
            tags_count_test,
            categories_count_test,
            description_test,
        ],
        axis=1,
    )

    return X_train, X_val, X_test


# ============================================================
# MODEL TRAINING AND EVALUATION
# ============================================================

def find_best_threshold(y_true, probabilities):

    precision, recall, thresholds = precision_recall_curve(
        y_true,
        probabilities,
    )

    if len(thresholds) == 0:
        return 0.5

    denominator = precision[:-1] + recall[:-1]

    f1_scores = np.divide(
        2 * precision[:-1] * recall[:-1],
        denominator,
        out=np.zeros_like(denominator),
        where=denominator != 0,
    )

    best_index = np.argmax(f1_scores)

    return float(thresholds[best_index])


def evaluate_experiment(
    name,
    X_train,
    X_val,
    X_test,
    y_train,
    y_val,
    y_test,
):

    print("\n" + "=" * 70)
    print(f"TRAINING: {name}")
    print("=" * 70)

    print(f"Features: {X_train.shape[1]}")

    model = HistGradientBoostingClassifier(
        **MODEL_PARAMS
    )

    sample_weights = compute_sample_weight(
        class_weight="balanced",
        y=y_train,
    )

    model.fit(
        X_train,
        y_train,
        sample_weight=sample_weights,
    )

    # Validation: threshold selection
    val_probabilities = model.predict_proba(X_val)[:, 1]

    threshold = find_best_threshold(
        y_val,
        val_probabilities,
    )

    val_predictions = (
        val_probabilities >= threshold
    ).astype(int)

    val_f1 = f1_score(
        y_val,
        val_predictions,
        zero_division=0,
    )

    # Test: final evaluation
    test_probabilities = model.predict_proba(X_test)[:, 1]

    predictions = (
        test_probabilities >= threshold
    ).astype(int)

    result = {
        "Experiment": name,
        "Features": X_train.shape[1],
        "Threshold": threshold,
        "Validation_F1": val_f1,
        "ROC_AUC": roc_auc_score(
            y_test,
            test_probabilities,
        ),
        "PR_AUC": average_precision_score(
            y_test,
            test_probabilities,
        ),
        "Precision": precision_score(
            y_test,
            predictions,
            zero_division=0,
        ),
        "Recall": recall_score(
            y_test,
            predictions,
            zero_division=0,
        ),
        "F1": f1_score(
            y_test,
            predictions,
            zero_division=0,
        ),
    }

    print(f"Threshold: {threshold:.4f}")
    print(f"Validation F1: {val_f1:.4f}")
    print(f"Test ROC-AUC: {result['ROC_AUC']:.4f}")
    print(f"Test PR-AUC: {result['PR_AUC']:.4f}")
    print(f"Test Precision: {result['Precision']:.4f}")
    print(f"Test Recall: {result['Recall']:.4f}")
    print(f"Test F1: {result['F1']:.4f}")

    return result


# ============================================================
# MAIN
# ============================================================

def main():

    df = prepare_data()

    train, val, test = split_data(df)

    y_train = train[TARGET_COLUMN].astype(int)
    y_val = val[TARGET_COLUMN].astype(int)
    y_test = test[TARGET_COLUMN].astype(int)

    # Pre-release experiments
    experiments = create_prerelease_features(
        train, val, test
    )

    # Extended experiment
    X_train_extended, X_val_extended, X_test_extended = (
        create_extended_features(
            train, val, test
        )
    )

    experiments["Extended"] = (
        X_train_extended,
        X_val_extended,
        X_test_extended,
    )

    # Run experiments
    results = []

    for name, matrices in experiments.items():

        X_train, X_val, X_test = matrices

        result = evaluate_experiment(
            name,
            X_train,
            X_val,
            X_test,
            y_train,
            y_val,
            y_test,
        )

        results.append(result)

    # Save results
    results_df = pd.DataFrame(results)

    output_dir = Path(OUTPUT_DIR) / "feature_analysis"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = (
        output_dir / "prerelease_classification.csv"
    )

    results_df.to_csv(
        output_path,
        index=False,
    )

    print("\n" + "=" * 70)
    print("FINAL RESULTS")
    print("=" * 70)

    print(
        results_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
