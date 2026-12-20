
from pathlib import Path
import sys
import json
import re
from urllib.request import urlopen

import pandas as pd
import streamlit as st


# ============================================================
# PROJECT PATHS
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))


# ============================================================
# IMPORT RECOMMENDER
# ============================================================

from src.data.recommend_games import GameRecommender


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="STEAM//ML — Game Intelligence",
    page_icon="🎮",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# CURRENCY CONVERSION
# ============================================================

CURRENCIES = {
    "USD": "$",
    "EUR": "€",
    "RUB": "₽",
    "GBP": "£",
}


@st.cache_data(ttl=3600, show_spinner=False)
def load_currency_rates():
    url = "https://open.er-api.com/v6/latest/USD"

    with urlopen(url, timeout=10) as response:
        data = json.loads(response.read().decode("utf-8"))

    if data.get("result") != "success":
        raise ValueError("Currency API returned an error.")

    api_rates = data["rates"]

    return {
        currency: float(api_rates[currency])
        for currency in ["USD", "EUR", "RUB", "GBP"]
    }


def format_price(price, currency, rates):
    price = pd.to_numeric(price, errors="coerce")

    if pd.isna(price):
        return "PRICE UNKNOWN"

    if price == 0:
        return "FREE"

    if currency not in rates:
        return f"RATE UNAVAILABLE ({currency})"

    converted_price = price * rates[currency]

    return f"{CURRENCIES[currency]}{converted_price:,.2f}"


try:
    currency_rates = load_currency_rates()
    currency_available = True

except Exception:
    currency_rates = {"USD": 1.0}
    currency_available = False


# ============================================================
# ANALYTICS HELPERS
# ============================================================

def find_column(df, *possible_names):
    """Find a column using several possible names."""

    normalized = {
        str(column).strip().lower(): column
        for column in df.columns
    }

    for name in possible_names:
        result = normalized.get(name.strip().lower())

        if result is not None:
            return result

    return None


def to_numeric_series(df, column):
    if column is None:
        return pd.Series(float("nan"), index=df.index)

    return pd.to_numeric(df[column], errors="coerce")


def to_bool_series(series):
    """Convert common dataset boolean representations to True/False."""

    return (
        series.astype(str)
        .str.strip()
        .str.lower()
        .isin(["true", "1", "yes", "y"])
    )


def prepare_analytics_data(metadata):
    """Prepare a safe copy of metadata for analytics."""

    df = metadata.copy()

    columns = {
        "name": find_column(df, "Name", "name"),
        "appid": find_column(df, "AppID", "appid"),
        "price": find_column(df, "Price", "price"),
        "release": find_column(df, "Release date", "release_date"),
        "positive": find_column(df, "Positive", "positive"),
        "negative": find_column(df, "Negative", "negative"),
        "genres": find_column(df, "Genres", "genres"),
        "windows": find_column(df, "Windows", "windows"),
        "mac": find_column(df, "Mac", "mac"),
        "linux": find_column(df, "Linux", "linux"),
    }

    df["_price"] = to_numeric_series(df, columns["price"])
    df["_positive"] = to_numeric_series(df, columns["positive"])
    df["_negative"] = to_numeric_series(df, columns["negative"])

    df["_reviews"] = (
        df["_positive"].fillna(0)
        + df["_negative"].fillna(0)
    )

    review_total = df["_reviews"].replace(0, float("nan"))

    df["_positive_ratio"] = (
        df["_positive"] / review_total
    )

    if columns["release"] is not None:
        df["_release_date"] = pd.to_datetime(
            df[columns["release"]],
            errors="coerce"
        )
    else:
        df["_release_date"] = pd.NaT

    if columns["genres"] is not None:
        df["_genres"] = (
            df[columns["genres"]]
            .fillna("")
            .astype(str)
        )
    else:
        df["_genres"] = ""

    for platform in ["windows", "mac", "linux"]:
        column = columns[platform]

        if column is not None:
            df[f"_{platform}"] = to_bool_series(df[column])
        else:
            df[f"_{platform}"] = False

    return df, columns


def render_analytics_page(metadata, selected_currency, rates):
    """Render the Game Analytics dashboard."""

    df, columns = prepare_analytics_data(metadata)

    st.markdown(
        '<div class="section-label">DATA INTELLIGENCE / ANALYTICS</div>',
        unsafe_allow_html=True
    )

    st.markdown("## Steam Market Analytics")

    st.markdown(
        '<div class="section-description">'
        'Explore the Steam game catalog through data analytics '
        'and interactive visualizations.'
        '</div>',
        unsafe_allow_html=True
    )

    # --------------------------------------------------------
    # DATA AVAILABILITY
    # --------------------------------------------------------

    available_fields = [
        label
        for label, column in columns.items()
        if column is not None
    ]

    st.caption(
        f"ANALYTICS DATASET · {len(df):,} RECORDS · "
        f"{len(available_fields)} AVAILABLE FIELD GROUPS"
    )

    # --------------------------------------------------------
    # FILTERS
    # --------------------------------------------------------

    st.markdown("### Dashboard filters")

    filter_col1, filter_col2 = st.columns(2)

    with filter_col1:

        all_genres = []

        for value in df["_genres"].dropna():
            genres = re.split(r",|;|\|", str(value))

            all_genres.extend([
                genre.strip()
                for genre in genres
                if genre.strip()
            ])

        genre_options = sorted(set(all_genres))

        selected_genres = st.multiselect(
            "Filter by genre",
            options=genre_options,
            placeholder="All genres"
        )

    with filter_col2:

        platform_options = {
            "All platforms": None,
            "Windows": "_windows",
            "macOS": "_mac",
            "Linux": "_linux",
        }

        selected_platform = st.selectbox(
            "Filter by platform",
            options=list(platform_options.keys())
        )

    filtered = df.copy()

    if selected_genres:
        genre_pattern = "|".join(
            re.escape(genre)
            for genre in selected_genres
        )

        filtered = filtered[
            filtered["_genres"].str.contains(
                genre_pattern,
                case=False,
                na=False,
                regex=True
            )
        ]

    platform_column = platform_options[selected_platform]

    if platform_column is not None:
        filtered = filtered[
            filtered[platform_column]
        ]

    if filtered.empty:
        st.warning(
            "No games match the selected filters. "
            "Try changing the filters."
        )
        return

    st.divider()

    # --------------------------------------------------------
    # KPI METRICS
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-label">MARKET OVERVIEW</div>',
        unsafe_allow_html=True
    )

    st.markdown("### Key statistics")

    total_games = len(filtered)

    valid_prices = filtered["_price"].dropna()

    free_games = int(
        (filtered["_price"] == 0).sum()
    )

    paid_games = int(
        (filtered["_price"] > 0).sum()
    )

    total_reviews = filtered["_reviews"].sum()

    avg_rating = (
        filtered["_positive_ratio"].mean() * 100
        if filtered["_positive_ratio"].notna().any()
        else None
    )

    metric1, metric2, metric3, metric4 = st.columns(4)

    with metric1:
        st.metric(
            "Games in catalog",
            f"{total_games:,}".replace(",", " ")
        )

    with metric2:
        st.metric(
            "Free games",
            f"{free_games:,}".replace(",", " "),
            f"{free_games / total_games * 100:.1f}% of catalog"
        )

    with metric3:
        st.metric(
            "Total reviews",
            f"{total_reviews:,.0f}".replace(",", " ")
        )

    with metric4:
        st.metric(
            "Average positive ratio",
            f"{avg_rating:.1f}%"
            if avg_rating is not None
            else "N/A"
        )

    metric5, metric6, metric7 = st.columns(3)

    with metric5:
        if not valid_prices.empty:
            avg_price = valid_prices.mean()

            st.metric(
                "Average price",
                format_price(
                    avg_price,
                    selected_currency,
                    rates
                )
            )
        else:
            st.metric("Average price", "N/A")

    with metric6:
        st.metric(
            "Paid games",
            f"{paid_games:,}".replace(",", " ")
        )

    with metric7:
        st.metric(
            "Free / paid ratio",
            f"{free_games / max(paid_games, 1):.2f}"
        )

    st.divider()

    # --------------------------------------------------------
    # PRICE ANALYTICS
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-label">ECONOMY / PRICING</div>',
        unsafe_allow_html=True
    )

    st.markdown("### Price distribution")

    price_col1, price_col2 = st.columns(2)

    with price_col1:

        price_data = filtered["_price"].dropna()

        if not price_data.empty:

            price_labels = [
                "FREE",
                "$0.01–5",
                "$5–10",
                "$10–15",
                "$15–20",
                "$20–30",
                "$30–50",
                "$50–100",
                "$100+"
            ]

            price_bins = [
                -0.001, 0, 5, 10, 15, 20, 30, 50, 100,
                float("inf")
            ]

            price_groups = pd.cut(
                price_data,
                bins=price_bins,
                labels=price_labels,
                include_lowest=True
            )

            price_distribution = (
                price_groups.value_counts()
                .reindex(price_labels, fill_value=0)
            )

            st.bar_chart(
                price_distribution,
                use_container_width=True
            )

        else:
            st.info("Price information is unavailable.")

    with price_col2:

        if not price_data.empty:

            paid_prices = price_data[price_data > 0]

            if not paid_prices.empty:

                st.markdown("**Paid game price statistics**")

                price_stats = pd.DataFrame({
                    "Metric": [
                        "Minimum",
                        "25th percentile",
                        "Median",
                        "75th percentile",
                        "Maximum"
                    ],
                    "Price": [
                        paid_prices.min(),
                        paid_prices.quantile(0.25),
                        paid_prices.median(),
                        paid_prices.quantile(0.75),
                        paid_prices.max()
                    ]
                })

                price_stats["Price"] = price_stats["Price"].apply(
                    lambda value: format_price(
                        value,
                        selected_currency,
                        rates
                    )
                )

                st.dataframe(
                    price_stats,
                    use_container_width=True,
                    hide_index=True
                )

                st.caption(
                    "Statistics are calculated from the original "
                    "dataset prices in USD and converted for display."
                )

            else:
                st.info("No paid games in the selected dataset.")

        else:
            st.info("Price information is unavailable.")

    st.divider()

    # --------------------------------------------------------
    # GENRE ANALYTICS
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-label">GENRE INTELLIGENCE</div>',
        unsafe_allow_html=True
    )

    st.markdown("### Most common genres")

    genre_col1, genre_col2 = st.columns([1.5, 1])

    genre_rows = (
        filtered[["_genres"]]
        .assign(
            Genre=lambda x: x["_genres"].str.split(r",|;|\|")
        )
        .explode("Genre")
    )

    genre_rows["Genre"] = (
        genre_rows["Genre"]
        .astype(str)
        .str.strip()
    )

    genre_rows = genre_rows[
        genre_rows["Genre"] != ""
    ]

    genre_counts = (
        genre_rows["Genre"]
        .value_counts()
        .head(15)
    )

    with genre_col1:

        if not genre_counts.empty:
            st.bar_chart(
                genre_counts.sort_values(),
                horizontal=True,
                use_container_width=True
            )
        else:
            st.info("Genre information is unavailable.")

    with genre_col2:

        if not genre_counts.empty:

            st.markdown("**Genre ranking**")

            genre_table = genre_counts.reset_index()

            genre_table.columns = [
                "Genre",
                "Games"
            ]

            genre_table["Share"] = (
                genre_table["Games"] / total_games * 100
            ).round(2)

            st.dataframe(
                genre_table,
                use_container_width=True,
                hide_index=True
            )

            st.caption(
                "A game can belong to multiple genres, "
                "so genre shares may add up to more than 100%."
            )

    st.divider()

    # --------------------------------------------------------
    # RELEASE ANALYTICS
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-label">TIME SERIES / RELEASES</div>',
        unsafe_allow_html=True
    )

    st.markdown("### Release activity over time")

    release_data = filtered[
        filtered["_release_date"].notna()
    ].copy()

    if not release_data.empty:

        release_data["_year"] = (
            release_data["_release_date"].dt.year
        )

        current_year = pd.Timestamp.now().year

        release_data = release_data[
            (release_data["_year"] >= 1990)
            & (release_data["_year"] <= current_year)
        ]

        yearly_releases = (
            release_data["_year"]
            .value_counts()
            .sort_index()
        )

        if not yearly_releases.empty:

            st.line_chart(
                yearly_releases,
                use_container_width=True
            )

            release_col1, release_col2 = st.columns(2)

            with release_col1:
                st.metric(
                    "Years represented",
                    f"{yearly_releases.index.min()}–"
                    f"{yearly_releases.index.max()}"
                )

            with release_col2:
                peak_year = int(yearly_releases.idxmax())

                st.metric(
                    "Peak release year",
                    str(peak_year),
                    f"{yearly_releases.max():,} games"
                )

        else:
            st.info("No valid release years found.")

    else:
        st.info("Release date information is unavailable.")

    st.divider()

    # --------------------------------------------------------
    # PLATFORM ANALYTICS
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-label">PLATFORM ECOSYSTEM</div>',
        unsafe_allow_html=True
    )

    st.markdown("### Platform availability")

    platform_col1, platform_col2 = st.columns([1, 1])

    platform_counts = pd.Series({
        "Windows": int(filtered["_windows"].sum()),
        "macOS": int(filtered["_mac"].sum()),
        "Linux": int(filtered["_linux"].sum())
    })

    with platform_col1:

        st.bar_chart(
            platform_counts,
            horizontal=True,
            use_container_width=True
        )

    with platform_col2:

        platform_table = platform_counts.reset_index()

        platform_table.columns = [
            "Platform",
            "Games"
        ]

        platform_table["Share"] = (
            platform_table["Games"] / total_games * 100
        ).round(2)

        st.dataframe(
            platform_table,
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "One game can support multiple platforms. "
            "Platform shares are not mutually exclusive."
        )

    st.divider()

    # --------------------------------------------------------
    # TOP GAMES
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-label">COMMUNITY / POPULARITY</div>',
        unsafe_allow_html=True
    )

    st.markdown("### Most reviewed games")

    if columns["name"] is not None:

        top_games = filtered[
            filtered["_reviews"] > 0
        ].nlargest(10, "_reviews").copy()

        if not top_games.empty:

            display_columns = [
                columns["name"],
                "_positive",
                "_negative",
                "_reviews",
                "_positive_ratio"
            ]

            if columns["appid"] is not None:
                display_columns.insert(
                    0,
                    columns["appid"]
                )

            top_table = top_games[display_columns].copy()

            rename_columns = {
                columns["name"]: "Game",
                "_positive": "Positive reviews",
                "_negative": "Negative reviews",
                "_reviews": "Total reviews",
                "_positive_ratio": "Positive ratio"
            }

            if columns["appid"] is not None:
                rename_columns[columns["appid"]] = "AppID"

            top_table = top_table.rename(
                columns=rename_columns
            )

            top_table["Positive ratio"] = (
                top_table["Positive ratio"] * 100
            ).round(2).astype(str) + "%"

            top_table["Total reviews"] = (
                top_table["Total reviews"]
                .round(0)
                .astype("Int64")
            )

            top_table["Positive reviews"] = (
                top_table["Positive reviews"]
                .fillna(0)
                .round(0)
                .astype("Int64")
            )

            top_table["Negative reviews"] = (
                top_table["Negative reviews"]
                .fillna(0)
                .round(0)
                .astype("Int64")
            )

            st.dataframe(
                top_table,
                use_container_width=True,
                hide_index=True
            )

        else:
            st.info("Review information is unavailable.")

    else:
        st.info("Game names are unavailable.")

    st.divider()

    # --------------------------------------------------------
    # ANALYTICS EXPORT
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-label">DATA EXPORT</div>',
        unsafe_allow_html=True
    )

    export_df = filtered.copy()

    export_df = export_df.drop(
        columns=[
            column
            for column in export_df.columns
            if column.startswith("_")
        ],
        errors="ignore"
    )

    csv_data = export_df.to_csv(
        index=False
    ).encode("utf-8-sig")

    st.download_button(
        label="📥 Download filtered dataset",
        data=csv_data,
        file_name="steam_analytics_export.csv",
        mime="text/csv"
    )

    st.caption(
        f"Export contains {len(export_df):,} games "
        "after applying the selected filters."
    )


# ============================================================
# DESIGN SYSTEM
# ============================================================

st.markdown(
    """
    <style>

    .stApp {
        background: #080B12;
        color: #EDF2FA;
    }

    [data-testid="stHeader"] {
        background: rgba(8, 11, 18, 0.85);
    }

    [data-testid="stMainBlockContainer"] {
        max-width: 1450px;
        padding-top: 2.5rem;
        padding-bottom: 3rem;
    }

    h1, h2, h3 {
        color: #EDF2FA !important;
        letter-spacing: -0.5px;
    }

    p, label, li {
        color: #B5C0D0;
    }

    [data-testid="stSidebar"] {
        background: #0D121C;
        border-right: 1px solid #202B3B;
    }

    [data-testid="stSidebar"] > div:first-child {
        padding-top: 2rem;
    }

    [data-testid="stSidebar"] h1,
    [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3 {
        color: #EDF2FA !important;
    }

    .brand {
        font-size: 1.55rem;
        font-weight: 850;
        letter-spacing: -1px;
        color: #EDF2FA;
    }

    .brand-accent {
        color: #54D6FF;
    }

    .brand-caption {
        color: #718096;
        font-size: 0.72rem;
        letter-spacing: 2px;
        margin-top: 4px;
        margin-bottom: 30px;
    }

    .hero {
        background:
            radial-gradient(
                circle at 90% 20%,
                rgba(84, 214, 255, 0.13),
                transparent 35%
            ),
            linear-gradient(
                120deg,
                #121D2C,
                #111522 65%,
                #17152A
            );

        border: 1px solid #25364A;
        border-radius: 18px;
        padding: 34px 38px;
        margin-bottom: 30px;
    }

    .hero-label {
        color: #54D6FF;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 3px;
        margin-bottom: 12px;
    }

    .hero-title {
        font-size: 2.5rem;
        font-weight: 850;
        line-height: 1.15;
        color: #F1F6FF;
        letter-spacing: -1.5px;
    }

    .hero-description {
        color: #A7B4C7;
        font-size: 1rem;
        margin-top: 12px;
        max-width: 650px;
    }

    .section-label {
        color: #54D6FF;
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 2px;
        margin-bottom: 8px;
    }

    .section-description {
        color: #8290A4;
        font-size: 0.92rem;
        margin-top: -8px;
        margin-bottom: 22px;
    }

    [data-testid="stMetric"] {
        background: #121A27;
        border: 1px solid #253247;
        border-radius: 13px;
        padding: 18px 20px;
    }

    [data-testid="stMetricLabel"] {
        color: #8998AD !important;
    }

    [data-testid="stMetricValue"] {
        color: #54D6FF !important;
        font-weight: 750;
    }

    [data-testid="stTextInput"] input,
    [data-testid="stSelectbox"] > div > div,
    [data-testid="stMultiSelect"] > div > div {
        background: #111A28 !important;
        border: 1px solid #2B3A50 !important;
        border-radius: 9px !important;
        color: #EDF2FA !important;
    }

    [data-testid="stTextInput"] input:focus {
        border-color: #54D6FF !important;
        box-shadow: 0 0 0 1px #54D6FF !important;
    }

    .stButton > button,
    .stFormSubmitButton > button,
    .stLinkButton > a,
    .stDownloadButton > button {
        border-radius: 9px;
        border: 1px solid #31516C;
        background: #152B40;
        color: #65D9FF;
        font-weight: 700;
        transition: all 0.2s ease;
    }

    .stButton > button:hover,
    .stFormSubmitButton > button:hover,
    .stLinkButton > a:hover,
    .stDownloadButton > button:hover {
        background: #1D3D59;
        border-color: #54D6FF;
        color: white;
        box-shadow: 0 0 15px rgba(84, 214, 255, 0.12);
    }

    [data-testid="stVerticalBlockBorderWrapper"] {
        background: #111925;
        border-color: #273448 !important;
        border-radius: 13px;
    }

    [data-testid="stExpander"] {
        background: #111925;
        border: 1px solid #273448;
        border-radius: 10px;
    }

    [class*="st-key-recommendation_card"] {
        height: 100%;
        background: #111925;
        border: 1px solid #273448;
        border-radius: 14px;
        padding: 12px;
        transition:
            border-color 0.25s ease,
            box-shadow 0.25s ease,
            transform 0.25s ease;
    }

    [class*="st-key-recommendation_card"]:hover {
        border-color: #54D6FF;
        box-shadow: 0 0 20px rgba(84, 214, 255, 0.12);
        transform: translateY(-4px);
    }

    [class*="st-key-recommendation_card"] [data-testid="stImage"] img {
        width: 100%;
        aspect-ratio: 460 / 215;
        object-fit: cover;
        border-radius: 9px;
    }

    [class*="st-key-recommendation_card"] h3 {
        min-height: 3.2rem;
        font-size: 1.1rem;
    }

    [class*="st-key-recommendation_card"] [data-testid="stMetric"] {
        background: #0D1521;
        border-color: #26364B;
        padding: 10px 12px;
    }

    [class*="st-key-recommendation_card"] [data-testid="stProgressBar"] {
        margin-top: 4px;
        margin-bottom: 4px;
    }

    [class*="st-key-recommendation_card"] [data-testid="stProgressBar"] > div > div {
        background: linear-gradient(90deg, #54D6FF, #9875FF);
        border-radius: 10px;
    }

    .game-badge {
        display: inline-block;
        padding: 4px 9px;
        border-radius: 5px;
        background: rgba(84, 214, 255, 0.12);
        color: #54D6FF;
        font-size: 0.68rem;
        font-weight: 800;
        letter-spacing: 1px;
        margin-top: 8px;
    }

    .game-price-free {
        display: inline-block;
        padding: 4px 9px;
        border-radius: 5px;
        background: rgba(101, 230, 174, 0.10);
        color: #65E6AE;
        font-size: 0.78rem;
        font-weight: 800;
    }

    .game-price-paid {
        display: inline-block;
        padding: 4px 9px;
        border-radius: 5px;
        background: rgba(152, 117, 255, 0.10);
        color: #B49AFF;
        font-size: 0.78rem;
        font-weight: 800;
    }

    .similarity-label {
        color: #54D6FF;
        font-size: 0.75rem;
        font-weight: 700;
        letter-spacing: 1px;
    }

    hr {
        border-color: #253247 !important;
    }

    [data-testid="stDataFrame"] {
        border: 1px solid #253247;
        border-radius: 10px;
        overflow: hidden;
    }

    .footer {
        color: #65748A;
        font-size: 0.78rem;
        text-align: center;
        padding: 20px 0;
        letter-spacing: 0.5px;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# LOAD RECOMMENDATION SYSTEM
# ============================================================

@st.cache_resource(show_spinner="Loading recommendation engine...")
def load_recommender():
    return GameRecommender()


try:
    recommender = load_recommender()

except Exception as error:
    st.error("Не удалось загрузить рекомендательную систему.")
    st.exception(error)
    st.stop()


# ============================================================
# SESSION STATE
# ============================================================

if "search_results" not in st.session_state:
    st.session_state["search_results"] = None

if "recommendations" not in st.session_state:
    st.session_state["recommendations"] = None

if "recommended_game" not in st.session_state:
    st.session_state["recommended_game"] = None


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        """
        <div class="brand">
            STEAM<span class="brand-accent">//ML</span>
        </div>
        <div class="brand-caption">
            GAME INTELLIGENCE PLATFORM
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown("### Navigation")

    selected_page = st.radio(
        "Platform sections",
        [
            "🎮  Game Discovery",
            "📊  Game Analytics",
            "🧠  Research"
        ],
        label_visibility="collapsed",
        key="navigation_page"
    )

    st.divider()

    st.markdown("### Currency")

    selected_currency = st.selectbox(
        "Display prices in",
        options=list(CURRENCIES.keys()),
        format_func=lambda currency: (
            f"{currency} ({CURRENCIES[currency]})"
        ),
        key="currency_selector"
    )

    if not currency_available:
        st.warning(
            "Exchange rates are unavailable. "
            "Only USD prices can currently be converted."
        )

    st.caption(
        "Exchange rates: "
        "[ExchangeRate-API](https://www.exchangerate-api.com)"
    )

    st.divider()

    st.markdown("### Recommendation Engine")

    st.caption("ALGORITHM")
    st.write("Content-Based Filtering")

    st.caption("SIMILARITY")
    st.write("Cosine Similarity")

    st.caption("SEARCH METHOD")
    st.write("Nearest Neighbors")

    st.divider()

    st.markdown("### Dataset")

    st.metric(
        "Games in catalog",
        f"{len(recommender.metadata):,}".replace(",", " ")
    )

    st.metric(
        "Feature dimensions",
        f"{recommender.features.shape[1]:,}".replace(",", " ")
    )

    st.divider()

    st.caption("STEAM//ML · VERSION 0.3")
    st.caption("Built with Python & Scikit-learn")


# ============================================================
# PAGE ROUTING: GAME ANALYTICS
# ============================================================

if selected_page == "📊  Game Analytics":

    st.html(
        """
        <div class="hero">
            <div class="hero-label">
                DATA INTELLIGENCE / STEAM ANALYTICS
            </div>

            <div class="hero-title">
                Understand the<br>
                Steam ecosystem.
            </div>

            <div class="hero-description">
                Explore game distribution, pricing, genres,
                platform availability and community activity
                through data analytics.
            </div>
        </div>
        """
    )

    render_analytics_page(
        recommender.metadata,
        selected_currency,
        currency_rates
    )

    st.divider()

    st.markdown(
        """
        <div class="footer">
            STEAM//ML &nbsp;·&nbsp;
            GAME INTELLIGENCE PLATFORM &nbsp;·&nbsp;
            POWERED BY DATA SCIENCE
        </div>
        """,
        unsafe_allow_html=True
    )

    st.stop()


# ============================================================
# PAGE ROUTING: RESEARCH PLACEHOLDER
# ============================================================

if selected_page == "🧠  Research":

    st.html(
        """
        <div class="hero">
            <div class="hero-label">
                MACHINE LEARNING / RESEARCH LAB
            </div>

            <div class="hero-title">
                Explore the science<br>
                behind the games.
            </div>

            <div class="hero-description">
                A dedicated space for machine learning models,
                experiments, evaluation metrics and research results.
            </div>
        </div>
        """
    )

    st.markdown("## Research Lab")

    st.info(
        "Research section is being prepared. "
        "The next step will be integrating classification, "
        "regression, clustering and recommendation evaluation."
    )

    st.markdown("### Planned experiments")

    research_col1, research_col2, research_col3 = st.columns(3)

    with research_col1:
        st.metric("Classification", "In development")
        st.caption("Predicting game popularity.")

    with research_col2:
        st.metric("Regression", "In development")
        st.caption("Estimating review volume.")

    with research_col3:
        st.metric("Clustering", "In development")
        st.caption("Discovering game segments.")

    st.divider()

    st.markdown(
        """
        <div class="footer">
            STEAM//ML &nbsp;·&nbsp;
            RESEARCH LAB &nbsp;·&nbsp;
            MACHINE LEARNING
        </div>
        """,
        unsafe_allow_html=True
    )

    st.stop()


# ============================================================
# GAME DISCOVERY
# ============================================================

st.html(
    """
    <div class="hero">
        <div class="hero-label">
            GAME INTELLIGENCE / DISCOVERY SYSTEM
        </div>

        <div class="hero-title">
            Discover your<br>
            next favorite game.
        </div>

        <div class="hero-description">
            Explore the Steam universe with machine learning.
            Discover similar games through intelligent
            content-based recommendations.
        </div>
    </div>
    """
)


# ============================================================
# CATALOG OVERVIEW
# ============================================================

st.markdown(
    '<div class="section-label">PLATFORM OVERVIEW</div>',
    unsafe_allow_html=True
)

st.markdown("## Steam Dataset")

st.markdown(
    '<div class="section-description">'
    'Overview of the recommendation system dataset.'
    '</div>',
    unsafe_allow_html=True
)

metric1, metric2, metric3 = st.columns(3)

with metric1:
    st.metric(
        "Games",
        f"{len(recommender.metadata):,}".replace(",", " ")
    )

with metric2:
    st.metric(
        "Features",
        f"{recommender.features.shape[1]:,}".replace(",", " ")
    )

with metric3:
    st.metric(
        "Recommendation engine",
        "Active"
    )

st.markdown("")
st.divider()


# ============================================================
# GAME SEARCH
# ============================================================

st.markdown(
    '<div class="section-label">GAME DISCOVERY</div>',
    unsafe_allow_html=True
)

st.markdown("## Find your next game")

st.markdown(
    '<div class="section-description">'
    'Enter a game title or Steam AppID to discover similar projects.'
    '</div>',
    unsafe_allow_html=True
)

with st.form("game_search_form"):

    query = st.text_input(
        "Game title or AppID",
        placeholder="e.g. The Witcher 3 or 292030"
    )

    search_button = st.form_submit_button(
        "⌕  Search games",
        use_container_width=True
    )


# ============================================================
# SEARCH RESULTS
# ============================================================

if search_button:

    st.session_state["search_results"] = None
    st.session_state["recommendations"] = None
    st.session_state["recommended_game"] = None

    if not query.strip():

        st.warning("Введи название игры или AppID.")

    else:

        with st.spinner("Searching the catalog..."):

            results = recommender.search_game(
                query,
                limit=20
            )

        if results.empty:

            st.warning("Игры не найдены.")

        else:

            st.session_state["search_results"] = (
                results[["AppID", "Name", "Price"]].copy()
            )


# ============================================================
# GAME SELECTION
# ============================================================

search_results = st.session_state["search_results"]

if search_results is not None and not search_results.empty:

    st.divider()

    st.markdown(
        '<div class="section-label">SEARCH RESULTS</div>',
        unsafe_allow_html=True
    )

    st.markdown("## Select a game")

    if len(search_results) == 1:

        selected_app_id = int(
            search_results.iloc[0]["AppID"]
        )

        st.success(
            f"Найдена игра: {search_results.iloc[0]['Name']}"
        )

    else:

        options = search_results["AppID"].astype(int).tolist()

        def format_game(app_id):

            game = search_results[
                search_results["AppID"] == app_id
            ].iloc[0]

            return f"{game['Name']} (AppID: {app_id})"

        selected_app_id = st.selectbox(
            "Choose a game",
            options=options,
            format_func=format_game
        )

    selected_game = search_results[
        search_results["AppID"] == selected_app_id
    ].iloc[0]

    price = pd.to_numeric(
        selected_game["Price"],
        errors="coerce"
    )

    price_text = format_price(
        price,
        selected_currency,
        currency_rates
    )

    info1, info2 = st.columns(2)

    with info1:
        st.metric(
            "Selected game",
            selected_game["Name"]
        )

    with info2:
        st.metric(
            "Price",
            price_text
        )

    st.markdown("")
    st.divider()

    # --------------------------------------------------------
    # RECOMMENDATION SETTINGS
    # --------------------------------------------------------

    st.markdown(
        '<div class="section-label">PERSONALIZED DISCOVERY</div>',
        unsafe_allow_html=True
    )

    st.markdown("## Recommendation settings")

    top_n = st.slider(
        "Number of recommendations",
        min_value=5,
        max_value=20,
        value=10,
        step=5
    )

    recommend_button = st.button(
        "🎯  Find similar games",
        type="primary",
        use_container_width=True
    )

    # --------------------------------------------------------
    # GENERATE RECOMMENDATIONS
    # --------------------------------------------------------

    if recommend_button:

        with st.spinner("Analyzing game features..."):

            try:

                recommendations = recommender.recommend(
                    int(selected_app_id),
                    top_n=top_n
                )

                st.session_state["recommendations"] = (
                    recommendations
                )

                st.session_state["recommended_game"] = (
                    selected_game["Name"]
                )

            except Exception as error:

                st.error("Не удалось получить рекомендации.")
                st.exception(error)


# ============================================================
# DISPLAY RECOMMENDATIONS
# ============================================================

recommendations = st.session_state["recommendations"]

if recommendations is not None and not recommendations.empty:

    recommended_game = st.session_state["recommended_game"]

    st.divider()

    st.markdown(
        '<div class="section-label">AI RECOMMENDATIONS</div>',
        unsafe_allow_html=True
    )

    st.markdown("## Similar games")

    st.markdown(
        f"Recommendations based on **{recommended_game}**"
    )

    st.caption(
        "Similarity — косинусное сходство между векторами "
        "признаков игр. Это не вероятность того, "
        "что игра понравится."
    )

    # --------------------------------------------------------
    # GAME CARDS
    # --------------------------------------------------------

    columns = st.columns(3)

    for index, (_, game) in enumerate(
        recommendations.iterrows()
    ):

        with columns[index % 3]:

            app_id = int(game["AppID"])

            image_url = (
                f"https://cdn.akamai.steamstatic.com/"
                f"steam/apps/{app_id}/header.jpg"
            )

            price = pd.to_numeric(
                game["Price"],
                errors="coerce"
            )

            price_text = format_price(
                price,
                selected_currency,
                currency_rates
            )

            if pd.isna(price):
                price_class = "game-price-paid"
            else:
                price_class = (
                    "game-price-free"
                    if price == 0
                    else "game-price-paid"
                )

            similarity_percent = (
                float(game["Similarity"]) * 100
            )

            is_recommended = similarity_percent > 80

            with st.container(
                border=True,
                key=f"recommendation_card_{index}"
            ):

                st.image(
                    image_url,
                    use_container_width=True
                )

                if is_recommended:
                    st.markdown(
                        '<span class="game-badge">'
                        'RECOMMENDED'
                        '</span>',
                        unsafe_allow_html=True
                    )

                st.markdown(
                    f'<span class="{price_class}">'
                    f'{price_text}'
                    '</span>',
                    unsafe_allow_html=True
                )

                st.subheader(str(game["Name"]))

                st.caption(f"STEAM APPID: {app_id}")

                st.markdown(
                    '<div class="similarity-label">'
                    'MATCH SCORE'
                    '</div>',
                    unsafe_allow_html=True
                )

                st.progress(
                    min(max(similarity_percent / 100, 0), 1)
                )

                st.metric(
                    label="Similarity",
                    value=f"{similarity_percent:.1f}%"
                )

                st.link_button(
                    "OPEN IN STEAM ↗",
                    f"https://store.steampowered.com/app/{app_id}/",
                    use_container_width=True
                )

    # --------------------------------------------------------
    # DETAILED TABLE
    # --------------------------------------------------------

    with st.expander("View recommendation table"):

        display_df = recommendations.copy()

        display_df["Similarity"] = (
            display_df["Similarity"] * 100
        ).round(2)

        display_df["Price"] = display_df["Price"].apply(
            lambda price: format_price(
                price,
                selected_currency,
                currency_rates
            )
        )

        display_df = display_df.rename(
            columns={
                "Name": "Game",
                "Price": f"Price ({selected_currency})",
                "Similarity": "Similarity (%)"
            }
        )

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True
        )

    # --------------------------------------------------------
    # DOWNLOAD RESULTS
    # --------------------------------------------------------

    csv_export = recommendations.copy()

    csv_export["Price"] = csv_export["Price"].apply(
        lambda price: format_price(
            price,
            selected_currency,
            currency_rates
        )
    )

    csv_export["Similarity"] = (
        csv_export["Similarity"] * 100
    ).round(2)

    csv_data = csv_export.to_csv(
        index=False
    ).encode("utf-8-sig")

    st.download_button(
        label="📥  Download recommendations CSV",
        data=csv_data,
        file_name=(
            f"steam_recommendations_{selected_currency}.csv"
        ),
        mime="text/csv"
    )

elif recommendations is not None and recommendations.empty:

    st.warning("Для выбранной игры рекомендации не найдены.")


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <div class="footer">
        STEAM//ML &nbsp;·&nbsp;
        GAME INTELLIGENCE PLATFORM &nbsp;·&nbsp;
        POWERED BY MACHINE LEARNING
    </div>
    """,
    unsafe_allow_html=True
)
