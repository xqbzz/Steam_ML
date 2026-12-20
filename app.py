
from pathlib import Path
import sys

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
    page_title="Steam Market Intelligence",
    page_icon="🎮",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# CUSTOM CSS
# ============================================================

st.markdown(
    """
    <style>
        .main-title {
            font-size: 2.5rem;
            font-weight: 800;
            margin-bottom: 0;
        }

        .subtitle {
            color: #9CA3AF;
            font-size: 1rem;
            margin-top: 0.3rem;
            margin-bottom: 2rem;
        }

        .stMetric {
            background-color: rgba(128, 128, 128, 0.05);
            padding: 12px;
            border-radius: 10px;
        }
    </style>
    """,
    unsafe_allow_html=True
)


# ============================================================
# LOAD RECOMMENDATION SYSTEM
# ============================================================

@st.cache_resource(show_spinner="Загружаем рекомендательную систему...")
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
# HEADER
# ============================================================

st.markdown(
    '<div class="main-title">🎮 Steam Market Intelligence</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">'
    'Game discovery powered by Content-Based Filtering'
    '</div>',
    unsafe_allow_html=True
)


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.title("О проекте")

    st.write(
        """
        **Steam Market Intelligence** — система анализа
        игрового рынка Steam и поиска похожих игр.
        """
    )

    st.divider()

    st.subheader("Модель")

    st.write("Content-Based Filtering")
    st.write("Cosine Similarity")
    st.write("Nearest Neighbors")

    st.divider()

    st.subheader("Каталог")

    st.metric(
        "Количество игр",
        f"{len(recommender.metadata):,}".replace(",", " ")
    )

    st.metric(
        "Количество признаков",
        f"{recommender.features.shape[1]:,}".replace(",", " ")
    )

    st.divider()

    st.caption("Steam Market Intelligence · 2026")


# ============================================================
# GAME SEARCH
# ============================================================

st.header("Найти игру")

st.write(
    "Введи название игры или её AppID, "
    "чтобы найти похожие проекты."
)

with st.form("game_search_form"):

    query = st.text_input(
        "Название игры или AppID",
        placeholder="Например, The Witcher 3 или 292030"
    )

    search_button = st.form_submit_button(
        "Найти игру",
        use_container_width=True
    )


# ============================================================
# SEARCH RESULTS
# ============================================================

if search_button:

    # Clear previous results
    st.session_state["search_results"] = None
    st.session_state["recommendations"] = None
    st.session_state["recommended_game"] = None

    if not query.strip():

        st.warning("Введи название игры или AppID.")

    else:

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

    st.subheader("Результаты поиска")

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
            "Выбери нужную игру",
            options=options,
            format_func=format_game
        )

    selected_game = search_results[
        search_results["AppID"] == selected_app_id
    ].iloc[0]

    # --------------------------------------------------------
    # SELECTED GAME INFORMATION
    # --------------------------------------------------------

    price = pd.to_numeric(
        selected_game["Price"],
        errors="coerce"
    )

    if pd.notna(price):

        price_text = (
            "Free" if price == 0 else f"${price:.2f}"
        )

    else:

        price_text = "Unknown"

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Выбранная игра",
            selected_game["Name"]
        )

    with col2:

        st.metric(
            "Цена",
            price_text
        )

    st.divider()

    # --------------------------------------------------------
    # RECOMMENDATION SETTINGS
    # --------------------------------------------------------

    st.subheader("Настройки рекомендаций")

    top_n = st.slider(
        "Количество рекомендаций",
        min_value=5,
        max_value=20,
        value=10,
        step=5
    )

    recommend_button = st.button(
        "🎯 Найти похожие игры",
        type="primary",
        use_container_width=True
    )

    # --------------------------------------------------------
    # GENERATE RECOMMENDATIONS
    # --------------------------------------------------------

    if recommend_button:

        with st.spinner("Ищем похожие игры..."):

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

    st.header("Похожие игры")

    st.write(
        f"Результаты для **{recommended_game}**"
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

            price = pd.to_numeric(
                game["Price"],
                errors="coerce"
            )

            if pd.notna(price):

                price_text = (
                    "Free" if price == 0 else f"${price:.2f}"
                )

            else:

                price_text = "Unknown"

            similarity_percent = (
                float(game["Similarity"]) * 100
            )

            # Native Streamlit card
            with st.container(border=True):

                st.subheader(
                    str(game["Name"])
                )

                st.caption(
                    f"AppID: {game['AppID']}"
                )

                st.write(
                    f"**Price:** {price_text}"
                )

                st.metric(
                    label="Similarity",
                    value=f"{similarity_percent:.1f}%"
                )

    # --------------------------------------------------------
    # DETAILED TABLE
    # --------------------------------------------------------

    with st.expander("Посмотреть таблицу рекомендаций"):

        display_df = recommendations.copy()

        display_df["Similarity"] = (
            display_df["Similarity"] * 100
        ).round(2)

        display_df = display_df.rename(
            columns={
                "AppID": "AppID",
                "Name": "Game",
                "Price": "Price ($)",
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

    csv_data = recommendations.to_csv(
        index=False
    ).encode("utf-8-sig")

    st.download_button(
        label="📥 Скачать рекомендации CSV",
        data=csv_data,
        file_name="steam_recommendations.csv",
        mime="text/csv"
    )

elif recommendations is not None and recommendations.empty:

    st.warning("Для выбранной игры рекомендации не найдены.")


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "Steam Market Intelligence | Content-Based Recommendation System"
)
