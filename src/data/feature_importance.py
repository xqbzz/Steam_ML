
from pathlib import Path
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MultiLabelBinarizer, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


# ============================================================
# SETTINGS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = PROJECT_ROOT / "data" / "raw" / "games" / "games.csv"
OUTPUT_DIR = PROJECT_ROOT / "data" / "outputs"

REFERENCE_DATE = pd.Timestamp("2026-12-20")
POPULARITY_THRESHOLD = 1000
RANDOM_STATE = 42

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 1. LOAD DATA
# ============================================================

print("Loading dataset...")

columns = [
    "AppID",
    "Release date",
    "Windows",
    "Mac",
    "Linux",
    "Price",
    "Genres",
    "Positive",
]

df = pd.read_csv(DATA_PATH, usecols=columns)

print(f"Loaded games: {len(df):,}")


# ============================================================
# 2. PREPARE FEATURES
# ============================================================

print("\nPreparing features...")

df["Release date"] = pd.to_datetime(
    df["Release date"],
    format="%b %d, %Y",
    errors="coerce"
)

# Exclude games with unknown or future release dates
df = df.dropna(subset=["Release date"])
df = df[df["Release date"] <= REFERENCE_DATE].copy()

# Game age
age_days = (REFERENCE_DATE - df["Release date"]).dt.days

df["age_group"] = pd.cut(
    age_days,
    bins=[-1, 183, 365, 730, 1825, np.inf],
    labels=[
        "Under 6 months",
        "6-12 months",
        "1-2 years",
        "2-5 years",
        "Over 5 years",
    ]
)

# Price
df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
df["Price"] = df["Price"].fillna(df["Price"].median())

df["log_price"] = np.log1p(df["Price"])

# Number of supported platforms
platform_columns = ["Windows", "Mac", "Linux"]

for col in platform_columns:
    df[col] = df[col].fillna(False).astype(int)

df["platform_count"] = df[platform_columns].sum(axis=1)

# Age categories
# "Over 5 years" is the baseline category
age_categories = [
    "Over 5 years",
    "2-5 years",
    "1-2 years",
    "6-12 months",
    "Under 6 months",
]

df["age_group"] = pd.Categorical(
    df["age_group"],
    categories=age_categories,
    ordered=True
)

age_features = pd.get_dummies(
    df["age_group"],
    prefix="age",
    drop_first=True,
    dtype=int
)

# Genres
def parse_genres(value):
    if pd.isna(value) or str(value).strip() == "":
        return ["Unknown genre"]

    genres = [
        genre.strip()
        for genre in str(value).split(",")
        if genre.strip()
    ]

    return genres if genres else ["Unknown genre"]


genre_lists = df["Genres"].apply(parse_genres)

mlb = MultiLabelBinarizer()
genre_features = pd.DataFrame(
    mlb.fit_transform(genre_lists),
    columns=mlb.classes_,
    index=df.index
)

# Combine all features
X = pd.concat(
    [
        df[["log_price", "platform_count"]],
        age_features,
        genre_features,
    ],
    axis=1
)

# Target: more than 1000 positive reviews
y = (df["Positive"] > POPULARITY_THRESHOLD).astype(int)

print(f"Games: {len(X):,}")
print(f"Features: {X.shape[1]}")
print(f"Popular games: {y.sum():,}")
print(f"Popularity rate: {y.mean():.2%}")


# ============================================================
# 3. TRAIN / VALIDATION / TEST SPLIT
# ============================================================

print("\nSplitting dataset...")

X_train_val, X_test, y_train_val, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)

X_train, X_val, y_train, y_val = train_test_split(
    X_train_val,
    y_train_val,
    test_size=0.25,
    random_state=RANDOM_STATE,
    stratify=y_train_val
)

print(f"Train: {len(X_train):,}")
print(f"Validation: {len(X_val):,}")
print(f"Test: {len(X_test):,}")


# ============================================================
# 4. TRAIN HISTGRADIENTBOOSTING
# ============================================================

print("\nTraining HistGradientBoosting...")

numeric_features = ["log_price", "platform_count"]

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", StandardScaler(), numeric_features),
    ],
    remainder="passthrough"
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
                random_state=RANDOM_STATE
            )
        )
    ]
)

start_time = time.time()

model.fit(X_train, y_train)

training_time = time.time() - start_time

print(f"Training completed in {training_time:.2f} seconds")


# ============================================================
# 5. BASELINE QUALITY
# ============================================================

test_probabilities = model.predict_proba(X_test)[:, 1]

baseline_score = average_precision_score(
    y_test,
    test_probabilities
)

print("\n" + "=" * 65)
print("BASELINE MODEL QUALITY")
print("=" * 65)

print(f"Test PR-AUC: {baseline_score:.4f}")


# ============================================================
# 6. PERMUTATION IMPORTANCE
# ============================================================

print("\nCalculating permutation importance...")
print("This may take a little time.")

start_time = time.time()

importance_result = permutation_importance(
    estimator=model,
    X=X_test,
    y=y_test,
    scoring="average_precision",
    n_repeats=10,
    random_state=RANDOM_STATE,
    n_jobs=-1
)

importance_time = time.time() - start_time

importance_df = pd.DataFrame({
    "feature": X_test.columns,
    "importance_mean": importance_result.importances_mean,
    "importance_std": importance_result.importances_std,
})

importance_df = importance_df.sort_values(
    "importance_mean",
    ascending=False
).reset_index(drop=True)

importance_df["rank"] = np.arange(1, len(importance_df) + 1)

print(f"Calculation time: {importance_time:.2f} seconds")


# ============================================================
# 7. SAVE RESULTS
# ============================================================

csv_path = OUTPUT_DIR / "permutation_importance.csv"

importance_df.to_csv(
    csv_path,
    index=False
)

print(f"\nCSV saved: {csv_path}")


# ============================================================
# 8. VISUALIZATION
# ============================================================

top_features = importance_df.head(20).sort_values(
    "importance_mean",
    ascending=True
)

plt.figure(figsize=(11, 8))

plt.barh(
    top_features["feature"],
    top_features["importance_mean"],
    xerr=top_features["importance_std"],
    capsize=3
)

plt.xlabel("Decrease in Average Precision after permutation")
plt.ylabel("Feature")
plt.title("Permutation Feature Importance — HistGradientBoosting")
plt.grid(axis="x", alpha=0.3)
plt.tight_layout()

plot_path = OUTPUT_DIR / "permutation_importance.png"

plt.savefig(
    plot_path,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print(f"Plot saved: {plot_path}")


# ============================================================
# 9. FINAL REPORT
# ============================================================

print("\n" + "=" * 75)
print("TOP 20 MOST IMPORTANT FEATURES")
print("=" * 75)

print(
    importance_df.head(20)[
        ["rank", "feature", "importance_mean", "importance_std"]
    ].to_string(index=False)
)

print("\n" + "=" * 75)
print("FEATURE IMPORTANCE ANALYSIS COMPLETED")
print("=" * 75)
