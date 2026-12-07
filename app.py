"""Streamlit interface. Run: python -m streamlit run app.py"""
from pathlib import Path
import streamlit as st
import pandas as pd
from src.data_preprocessing import load_data, clean_data
from src.recommendation import load_or_build_recommender

ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Movie Recommendation System", page_icon="🎬", layout="wide")


@st.cache_data
def get_data():
    ratings, movies = load_data()
    return clean_data(ratings, movies)


@st.cache_resource
def get_recommender():
    ratings, movies = get_data()
    return load_or_build_recommender(ratings, movies)


st.title("🎬 Movie Recommendation System")
st.caption("Personalized movie suggestions using user-based collaborative filtering")

try:
    ratings, movies = get_data()
except FileNotFoundError as exc:
    st.error(str(exc))
    st.info("Download MovieLens Latest Small, extract it, and place ratings.csv and movies.csv in the dataset/ folder.")
    st.stop()
except Exception as exc:
    st.error(f"Failed to load dataset: {exc}")
    st.stop()

try:
    recommender = get_recommender()
    if not hasattr(recommender, "available_genres") or not hasattr(recommender, "recommend_by_genre"):
        import importlib
        import src.recommendation as rec_mod
        importlib.reload(rec_mod)
        get_recommender.clear()
        recommender = rec_mod.load_or_build_recommender(ratings, movies)
except Exception as exc:
    st.error(f"Failed to initialize recommender: {exc}")
    st.stop()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Users", f"{ratings.userId.nunique():,}")
c2.metric("Movies", f"{movies.movieId.nunique():,}")
c3.metric("Ratings", f"{len(ratings):,}")
c4.metric("Average rating", f"{ratings.rating.mean():.2f} / 5")

st.divider()
tab1, tab2, tab3, tab4 = st.tabs(["Recommendations", "Search by Genre", "Explore movies", "About"])
user_ids = sorted(recommender.user_movie.index.tolist())

with tab1:
    st.subheader("Get personalized recommendations")
    selected_user = st.selectbox("Select a user ID", user_ids)
    number = st.slider("Number of recommendations", min_value=5, max_value=20, value=10)
    if st.button("Recommend movies", type="primary"):
        result = recommender.recommend(int(selected_user), n=number)
        st.success(f"Recommended movies for User {selected_user}")
        result = result.rename(columns={
            "title": "Movie", "genres": "Genres",
            "predicted_rating": "Predicted rating", "neighbour_count": "Similar users"
        })
        st.dataframe(result, use_container_width=True, hide_index=True)
        st.caption("Predicted ratings are estimates from neighbouring users; fallback entries use the movie's average rating.")

with tab2:
    st.subheader("Recommend movies by genre")
    genres_list = recommender.available_genres()
    st.caption(f"Available genres: {', '.join(genres_list)}")

    col_q, col_pick = st.columns([2, 1])
    genre_query = col_q.text_input(
        "Search any genre (separate multiple genres with commas)",
        placeholder="e.g. Action, Sci-Fi, Comedy",
    )
    quick_genre = col_pick.selectbox("Or choose a genre", ["", *genres_list], key="quick_genre")

    col_n, col_min = st.columns(2)
    genre_n = col_n.slider("Number of recommendations", 5, 25, 10, key="genre_n")
    genre_min_ratings = col_min.slider("Minimum number of ratings", 1, 100, 20, key="genre_min_ratings")

    personalize_genre = st.checkbox("Personalize for a specific user", value=False, key="personalize_genre")
    selected_genre_user = (
        st.selectbox("Select user ID", user_ids, key="genre_user")
        if personalize_genre
        else None
    )

    effective_query = genre_query.strip() or quick_genre
    if effective_query:
        genre_recs = recommender.recommend_by_genre(
            effective_query,
            n=genre_n,
            min_ratings=genre_min_ratings,
            user_id=int(selected_genre_user) if selected_genre_user is not None else None,
        )
        if genre_recs.empty:
            st.warning(f"No movies found matching genre '{effective_query}'.")
        else:
            heading = (
                f"Top {len(genre_recs)} '{effective_query}' recommendations for User {selected_genre_user}"
                if selected_genre_user is not None
                else f"Top {len(genre_recs)} recommended '{effective_query}' movies"
            )
            st.success(heading)
            display_df = genre_recs.rename(columns={
                "title": "Movie",
                "genres": "Genres",
                "avg_rating": "Average rating",
                "rating_count": "Votes",
                "predicted_rating": "Predicted rating",
                "neighbour_count": "Similar users",
            })
            for col in ("Average rating", "Predicted rating"):
                if col in display_df.columns:
                    display_df[col] = display_df[col].round(2)
            st.dataframe(display_df, use_container_width=True, hide_index=True)
    else:
        st.info("Type a genre above (e.g., `Sci-Fi` or `Action, Comedy`) or choose one from the dropdown.")

with tab3:
    st.subheader("Popular movies")
    min_ratings = st.slider("Minimum number of ratings", 1, 100, 20)
    movie_stats = (ratings.groupby("movieId")["rating"]
                   .agg(Average="mean", Votes="count").reset_index()
                   .query("Votes >= @min_ratings")
                   .merge(movies, on="movieId", how="left")
                   .sort_values(["Average", "Votes"], ascending=False))
    st.dataframe(movie_stats[["title", "genres", "Average", "Votes"]].head(30),
                 use_container_width=True, hide_index=True)
    st.subheader("Rating distribution")
    hist = ratings["rating"].value_counts().sort_index()
    st.bar_chart(hist)
    st.subheader("Genre counts")
    genre_counts = (movies.assign(genre=movies.genres.str.split("|"))
                    .explode("genre")["genre"].value_counts().head(15))
    st.bar_chart(genre_counts)

with tab4:
    st.markdown("""
    **Algorithm:** User-based collaborative filtering.

    **Workflow:**
    1. Build a user–movie rating matrix.
    2. Calculate cosine similarity between users.
    3. Use similar users' ratings to estimate scores for unseen movies.
    4. Display the highest-scoring movies.

    **Dataset:** MovieLens Latest Small from GroupLens Research.

    **Limitations:** This is a learning project. New users with no ratings cannot receive genuinely personalized collaborative-filtering recommendations. A popular-movie fallback is used when neighbour-based results are limited.
    """)
