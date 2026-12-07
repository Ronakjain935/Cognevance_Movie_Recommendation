"""Exploratory analysis and charts. Run: python src/eda.py"""
from pathlib import Path
import sys
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_preprocessing import load_data, clean_data
OUT = ROOT / "outputs"


def run_eda(ratings: pd.DataFrame, movies: pd.DataFrame):
    OUT.mkdir(exist_ok=True)
    data = ratings.merge(movies, on="movieId", how="inner")

    summary = {
        "users": int(ratings["userId"].nunique()),
        "movies": int(movies["movieId"].nunique()),
        "ratings": int(len(ratings)),
        "average_rating": round(float(ratings["rating"].mean()), 3),
    }
    pd.DataFrame([summary]).to_csv(OUT / "dataset_summary.csv", index=False)

    plt.figure(figsize=(8, 5))
    sns.histplot(ratings["rating"], bins=10, kde=False)
    plt.title("Distribution of Movie Ratings")
    plt.xlabel("Rating")
    plt.ylabel("Number of ratings")
    plt.tight_layout()
    plt.savefig(OUT / "rating_distribution.png", dpi=150)
    plt.close()

    popular = (data.groupby("title")["rating"].agg(["count", "mean"])
               .query("count >= 20").sort_values(["mean", "count"], ascending=False).head(15))
    popular.to_csv(OUT / "popular_movies.csv")
    if not popular.empty:
        plt.figure(figsize=(10, 7))
        sns.barplot(data=popular.reset_index(), y="title", x="mean")
        plt.title("Top Rated Movies (at least 20 ratings)")
        plt.xlabel("Average rating")
        plt.ylabel("Movie")
        plt.xlim(0, 5)
        plt.tight_layout()
        plt.savefig(OUT / "top_rated_movies.png", dpi=150)
        plt.close()

    genre_rows = data[["movieId", "genres"]].drop_duplicates("movieId").assign(
        genre=lambda frame: frame["genres"].str.split("|")
    ).explode("genre")
    genre_counts = genre_rows["genre"].value_counts().rename_axis("genre").reset_index(name="movie_count")
    genre_counts.to_csv(OUT / "genre_counts.csv", index=False)
    plt.figure(figsize=(10, 6))
    sns.barplot(data=genre_counts.head(15), y="genre", x="movie_count")
    plt.title("Movies by Genre (Top 15)")
    plt.xlabel("Number of movies")
    plt.ylabel("Genre")
    plt.tight_layout()
    plt.savefig(OUT / "genre_counts.png", dpi=150)
    plt.close()

    print("EDA completed. Summary:", summary)
    print(f"Charts and CSV summaries saved in {OUT}")


def main():
    ratings, movies = load_data()
    ratings, movies = clean_data(ratings, movies)
    run_eda(ratings, movies)


if __name__ == "__main__":
    main()
