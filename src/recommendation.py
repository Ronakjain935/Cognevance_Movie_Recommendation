"""User-based collaborative filtering recommender."""
from pathlib import Path
import re
import sys
import joblib
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_preprocessing import load_data, clean_data

MODEL_PATH = ROOT / "models" / "movie_recommender.joblib"


class MovieRecommender:
    """User-based collaborative filtering recommender using cosine similarity."""

    def __init__(self, ratings: pd.DataFrame, movies: pd.DataFrame):
        self.ratings = ratings.copy()
        self.movies = movies.copy()
        self.user_movie = self.ratings.pivot_table(
            index="userId", columns="movieId", values="rating", fill_value=0
        )
        self.similarity = cosine_similarity(self.user_movie)
        self.similarity_df = pd.DataFrame(
            self.similarity, index=self.user_movie.index, columns=self.user_movie.index
        )
        self.movie_stats = (self.ratings.groupby("movieId")["rating"]
                            .agg(avg_rating="mean", rating_count="count").reset_index())

    def recommend(self, user_id: int, n: int = 10, neighbours: int = 20):
        if user_id not in self.user_movie.index:
            raise ValueError(f"User ID {user_id} is not present in the ratings dataset.")

        # Select most similar users, excluding the selected user.
        similarities = self.similarity_df.loc[user_id].drop(index=user_id)
        similar_users = similarities.sort_values(ascending=False).head(neighbours)
        user_rated = set(self.ratings.loc[self.ratings.userId == user_id, "movieId"])

        # Weighted average of neighbour ratings for movies not yet rated by this user.
        neighbour_ratings = self.ratings[self.ratings.userId.isin(similar_users.index)].copy()
        neighbour_ratings["similarity"] = neighbour_ratings["userId"].map(similar_users)
        neighbour_ratings = neighbour_ratings[~neighbour_ratings.movieId.isin(user_rated)]
        neighbour_ratings["weighted_rating"] = neighbour_ratings["rating"] * neighbour_ratings["similarity"]

        scores = (neighbour_ratings.groupby("movieId")
                  .agg(weighted_sum=("weighted_rating", "sum"),
                       similarity_sum=("similarity", "sum"),
                       neighbour_count=("userId", "nunique")))
        scores["predicted_rating"] = scores["weighted_sum"] / scores["similarity_sum"].replace(0, float("nan"))
        scores = scores.dropna(subset=["predicted_rating"]).reset_index()

        # Popular-movie fallback if few neighbour-based results are available.
        if len(scores) < n:
            fallback = self.movie_stats[~self.movie_stats.movieId.isin(user_rated)].copy()
            fallback["predicted_rating"] = fallback["avg_rating"]
            fallback["neighbour_count"] = 0
            existing = set(scores.movieId)
            fallback = fallback[~fallback.movieId.isin(existing)]
            scores = pd.concat([scores, fallback], ignore_index=True)

        result = scores.merge(self.movies, on="movieId", how="left")
        result = result.sort_values(
            ["predicted_rating", "neighbour_count"], ascending=[False, False]
        ).head(n)
        return result[["movieId", "title", "genres", "predicted_rating", "neighbour_count"]].reset_index(drop=True)

    def available_genres(self) -> list[str]:
        """Return sorted unique genre names present in the movie catalog."""
        genres = (
            self.movies["genres"]
            .dropna()
            .str.split("|")
            .explode()
            .str.strip()
        )
        return sorted(g for g in genres.unique() if g and g != "(no genres listed)")

    def recommend_by_genre(
        self,
        genre_query: str,
        n: int = 10,
        min_ratings: int = 20,
        user_id: int | None = None,
        neighbours: int = 20,
    ) -> pd.DataFrame:
        """Recommend movies matching a searched genre (optionally personalized for a user)."""
        tokens = [t.strip().lower() for t in re.split(r"[,|]+", genre_query) if t.strip()]
        base_cols = ["movieId", "title", "genres", "avg_rating", "rating_count"]
        if user_id is not None:
            base_cols = [*base_cols, "predicted_rating", "neighbour_count"]

        if not tokens:
            return pd.DataFrame(columns=base_cols)

        genres_lower = self.movies["genres"].fillna("").str.lower()
        mask = pd.Series(True, index=self.movies.index)
        for token in tokens:
            mask &= genres_lower.str.contains(re.escape(token), regex=True)

        matched_movies = self.movies[mask]
        if matched_movies.empty:
            return pd.DataFrame(columns=base_cols)

        if user_id is None:
            ranked = matched_movies.merge(self.movie_stats, on="movieId", how="inner")
            eligible = ranked[ranked["rating_count"] >= min_ratings]
            if len(eligible) < n and not ranked.empty:
                eligible = ranked
            return (
                eligible.sort_values(["avg_rating", "rating_count"], ascending=[False, False])
                .head(n)[base_cols]
                .reset_index(drop=True)
            )

        recs = self.recommend(user_id=user_id, n=len(self.movies), neighbours=neighbours)
        ranked = (
            recs[recs["movieId"].isin(matched_movies["movieId"])]
            .merge(self.movie_stats, on="movieId", how="left")
        )
        ranked["avg_rating"] = ranked["avg_rating"].fillna(0.0)
        ranked["rating_count"] = ranked["rating_count"].fillna(0).astype(int)
        eligible = ranked[ranked["rating_count"] >= min_ratings]
        if len(eligible) < n and not ranked.empty:
            eligible = ranked
        return (
            eligible.sort_values(
                ["predicted_rating", "neighbour_count", "rating_count"],
                ascending=[False, False, False],
            )
            .head(n)[base_cols]
            .reset_index(drop=True)
        )

    def save(self, path: Path | str = MODEL_PATH) -> Path:
        """Persist the fitted recommender state as plain data objects to disk."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "ratings": self.ratings,
            "movies": self.movies,
            "user_movie": self.user_movie,
            "similarity": self.similarity,
            "similarity_df": self.similarity_df,
            "movie_stats": self.movie_stats,
        }
        joblib.dump(payload, target, compress=3)
        return target

    @classmethod
    def load(cls, path: Path | str = MODEL_PATH) -> "MovieRecommender":
        """Load a previously saved recommender artifact from disk."""
        source = Path(path)
        if not source.exists():
            raise FileNotFoundError(f"Saved model not found at {source}")
        data = joblib.load(source)
        if isinstance(data, cls):
            return data
        if not isinstance(data, dict) or not {
            "ratings",
            "movies",
            "user_movie",
            "similarity",
            "similarity_df",
            "movie_stats",
        }.issubset(data):
            raise TypeError(f"Invalid recommender artifact in {source}")
        instance = cls.__new__(cls)
        instance.ratings = data["ratings"]
        instance.movies = data["movies"]
        instance.user_movie = data["user_movie"]
        instance.similarity = data["similarity"]
        instance.similarity_df = data["similarity_df"]
        instance.movie_stats = data["movie_stats"]
        return instance


def build_recommender():
    """Load and clean the dataset, then fit a fresh MovieRecommender."""
    ratings, movies = load_data()
    ratings, movies = clean_data(ratings, movies)
    return MovieRecommender(ratings, movies)


def load_or_build_recommender(
    ratings: pd.DataFrame | None = None,
    movies: pd.DataFrame | None = None,
    model_path: Path | str = MODEL_PATH,
) -> MovieRecommender:
    """Load the saved recommender if valid and current; otherwise build and save it."""
    path = Path(model_path)
    if path.exists():
        try:
            model = MovieRecommender.load(path)
            if ratings is None or movies is None or (
                len(model.ratings) == len(ratings) and len(model.movies) == len(movies)
            ):
                return model
        except Exception:
            pass
    recommender = (
        build_recommender()
        if ratings is None or movies is None
        else MovieRecommender(ratings, movies)
    )
    recommender.save(path)
    return recommender


if __name__ == "__main__":
    recommender = build_recommender()
    saved_path = recommender.save(MODEL_PATH)
    print(f"Saved model to: {saved_path}")
    example_user = int(recommender.user_movie.index.min())
    print(f"Recommendations for user {example_user}:")
    print(recommender.recommend(example_user, n=10).to_string(index=False))
