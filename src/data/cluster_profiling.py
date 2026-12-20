
from pathlib import Path
import ast

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "clustering"
    / "games_with_clusters.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "clustering"
    / "profiles"
)

FIGURE_DIR = (
    PROJECT_ROOT
    / "reports"
    / "figures"
    / "clustering"
    / "profiles"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
FIGURE_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# LOAD DATA
# ============================================================

def parse_list(value):

    if isinstance(value, list):
        return value

    if not isinstance(value, str) or not value.strip():
        return []

    try:
        parsed = ast.literal_eval(value)

        if isinstance(parsed, list):
            return parsed

    except (ValueError, SyntaxError):
        pass

    return [
        item.strip().strip("'\"[]")
        for item in value.split(",")
        if item.strip()
    ]


def load_data():

    print("=" * 70)
    print("LOADING CLUSTERED DATA")
    print("=" * 70)

    df = pd.read_csv(INPUT_PATH)

    for column in ["Genres", "Tags", "Categories"]:
        df[column] = df[column].apply(parse_list)

    print(f"Games: {len(df):,}")
    print(f"Clusters: {df['cluster'].nunique()}")

    return df


# ============================================================
# BASIC CLUSTER PROFILE
# ============================================================

def create_basic_profile(df):

    print("\nCreating basic cluster profiles...")

    numeric_columns = [
        "Price",
        "Required age",
        "DLC count",
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

    records = []

    for cluster_id, group in df.groupby("cluster"):

        record = {
            "cluster": cluster_id,
            "games": len(group),
            "share_percent": len(group) / len(df) * 100,
            "median_price": group["Price"].median(),
            "mean_price": group["Price"].mean(),
            "free_games_percent": (
                group["Price"].eq(0).mean() * 100
            ),
            "median_required_age": (
                group["Required age"].median()
            ),
            "median_dlc_count": group["DLC count"].median(),
            "mean_dlc_count": group["DLC count"].mean(),
        }

        for platform in ["Windows", "Mac", "Linux"]:

            if platform in group.columns:

                platform_values = group[platform].apply(
                    lambda x: (
                        str(x).strip().lower()
                        in ["true", "1", "yes"]
                    )
                )

                record[f"{platform.lower()}_percent"] = (
                    platform_values.mean() * 100
                )

        records.append(record)

    profile = pd.DataFrame(records)

    profile.to_csv(
        OUTPUT_DIR / "cluster_basic_profiles.csv",
        index=False,
    )

    print("\nBASIC CLUSTER PROFILES")
    print(
        profile.to_string(
            index=False,
            float_format=lambda x: f"{x:.2f}",
        )
    )

    return profile


# ============================================================
# MULTILABEL ANALYSIS
# ============================================================

def analyze_multilabel(df, column, label):

    print(f"\nAnalyzing {label}...")

    overall_counts = (
        df[column]
        .explode()
        .dropna()
        .value_counts()
    )

    overall_share = overall_counts / len(df)

    records = []

    for cluster_id, group in df.groupby("cluster"):

        counts = (
            group[column]
            .explode()
            .dropna()
            .value_counts()
        )

        cluster_share = counts / len(group)

        for item, count in counts.items():

            share = cluster_share[item]
            baseline = overall_share.get(item, 0)

            records.append({
                "cluster": cluster_id,
                "feature": item,
                "games": int(count),
                "cluster_share_percent": share * 100,
                "overall_share_percent": baseline * 100,
                "lift": (
                    share / baseline
                    if baseline > 0 else np.nan
                ),
            })

    result = pd.DataFrame(records)

    result.to_csv(
        OUTPUT_DIR / f"cluster_{label.lower()}_profiles.csv",
        index=False,
    )

    # Top 15 features by cluster share.
    top_records = []

    for cluster_id in sorted(df["cluster"].unique()):

        cluster_result = result[
            result["cluster"] == cluster_id
        ]

        top = cluster_result.nlargest(
            15,
            "cluster_share_percent",
        )

        for _, row in top.iterrows():

            top_records.append(row.to_dict())

    top_df = pd.DataFrame(top_records)

    top_df.to_csv(
        OUTPUT_DIR / f"cluster_top_{label.lower()}.csv",
        index=False,
    )

    # Most distinctive features by lift.
    distinctive_records = []

    for cluster_id in sorted(df["cluster"].unique()):

        cluster_result = result[
            (result["cluster"] == cluster_id)
            & (result["games"] >= 50)
        ]

        top = cluster_result.nlargest(10, "lift")

        for _, row in top.iterrows():

            distinctive_records.append(row.to_dict())

    distinctive_df = pd.DataFrame(distinctive_records)

    distinctive_df.to_csv(
        OUTPUT_DIR / f"cluster_distinctive_{label.lower()}.csv",
        index=False,
    )

    print(f"{label}: {result['feature'].nunique()} unique features")

    return result, top_df, distinctive_df


# ============================================================
# PRICE ANALYSIS
# ============================================================

def analyze_prices(df):

    print("\nAnalyzing price segments...")

    df = df.copy()

    df["price_group"] = pd.cut(
        df["Price"],
        bins=[
            -0.01,
            0,
            5,
            15,
            30,
            np.inf,
        ],
        labels=[
            "Free",
            "Budget",
            "Mid-range",
            "Premium",
            "High-price",
        ],
    )

    table = pd.crosstab(
        df["cluster"],
        df["price_group"],
        normalize="index",
    ) * 100

    table.to_csv(
        OUTPUT_DIR / "cluster_price_distribution.csv"
    )

    print("\nPRICE DISTRIBUTION (%)")
    print(table.round(2).to_string())

    return table


# ============================================================
# VISUALIZATION
# ============================================================

def create_visualizations(profile, price_table):

    print("\nCreating profile visualizations...")

    # Cluster sizes
    plt.figure(figsize=(9, 6))

    plt.bar(
        profile["cluster"].astype(str),
        profile["games"],
    )

    plt.xlabel("Cluster")
    plt.ylabel("Number of games")
    plt.title("Games per Cluster")

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "cluster_sizes.png",
        dpi=300,
    )

    plt.close()

    # Free games percentage
    plt.figure(figsize=(9, 6))

    plt.bar(
        profile["cluster"].astype(str),
        profile["free_games_percent"],
    )

    plt.xlabel("Cluster")
    plt.ylabel("Free games (%)")
    plt.title("Free Games by Cluster")

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "cluster_free_games.png",
        dpi=300,
    )

    plt.close()

    # Price segments
    price_table.plot(
        kind="bar",
        stacked=True,
        figsize=(11, 7),
    )

    plt.xlabel("Cluster")
    plt.ylabel("Games (%)")
    plt.title("Price Distribution by Cluster")
    plt.legend(title="Price group")

    plt.tight_layout()

    plt.savefig(
        FIGURE_DIR / "cluster_price_distribution.png",
        dpi=300,
    )

    plt.close()


# ============================================================
# MAIN
# ============================================================

def main():

    df = load_data()

    profile = create_basic_profile(df)

    genres = analyze_multilabel(
        df,
        "Genres",
        "Genres",
    )

    tags = analyze_multilabel(
        df,
        "Tags",
        "Tags",
    )

    categories = analyze_multilabel(
        df,
        "Categories",
        "Categories",
    )

    price_table = analyze_prices(df)

    create_visualizations(
        profile,
        price_table,
    )

    print("\n" + "=" * 70)
    print("CLUSTER PROFILING COMPLETED")
    print("=" * 70)

    print(f"Profiles: {OUTPUT_DIR}")
    print(f"Figures: {FIGURE_DIR}")


if __name__ == "__main__":
    main()
