"""Load and clean MovieLens data. Run from the project root: python src/data_preprocessing.py"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "dataset"
OUTPUT_DIR = ROOT / "outputs"
RATINGS_FILE = DATA_DIR / "ratings.csv"
MOVIES_FILE = DATA_DIR / "movies.csv"


def load_data():
    if not RATINGS_FILE.exists() or not MOVIES_FILE.exists():
        raise FileNotFoundError(
            "Dataset files not found. Put ratings.csv and movies.csv inside the dataset/ folder. "
            "Download MovieLens Latest Small from https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
        )
    ratings = pd.read_csv(RATINGS_FILE)
    movies = pd.read_csv(MOVIES_FILE)
    return ratings, movies


def clean_data(ratings: pd.DataFrame, movies: pd.DataFrame):
    ratings = ratings.copy()
    movies = movies.copy()

    required_ratings = {"userId", "movieId", "rating"}
    required_movies = {"movieId", "title", "genres"}
    if not required_ratings.issubset(ratings.columns):
        raise ValueError(f"ratings.csv must contain columns: {sorted(required_ratings)}")
    if not required_movies.issubset(movies.columns):
        raise ValueError(f"movies.csv must contain columns: {sorted(required_movies)}")

    ratings = ratings.drop_duplicates()
    movies = movies.drop_duplicates(subset=["movieId"])
    ratings["userId"] = pd.to_numeric(ratings["userId"], errors="coerce")
    ratings["movieId"] = pd.to_numeric(ratings["movieId"], errors="coerce")
    ratings["rating"] = pd.to_numeric(ratings["rating"], errors="coerce")
    ratings = ratings.dropna(subset=["userId", "movieId", "rating"])
    ratings = ratings[(ratings["rating"] >= 0.5) & (ratings["rating"] <= 5.0)]
    ratings["userId"] = ratings["userId"].astype(int)
    ratings["movieId"] = ratings["movieId"].astype(int)

    movies["movieId"] = pd.to_numeric(movies["movieId"], errors="coerce")
    movies = movies.dropna(subset=["movieId", "title"])
    movies["movieId"] = movies["movieId"].astype(int)
    movies["title"] = movies["title"].astype(str).str.strip()
    movies["genres"] = movies["genres"].fillna("(no genres listed)").astype(str)

    # Keep only ratings whose movie exists in the metadata.
    ratings = ratings[ratings["movieId"].isin(movies["movieId"])].reset_index(drop=True)
    movies = movies.reset_index(drop=True)
    return ratings, movies


def main():
    OUTPUT_DIR.mkdir(exist_ok=True)
    ratings, movies = load_data()
    clean_ratings, clean_movies = clean_data(ratings, movies)
    clean_ratings.to_csv(OUTPUT_DIR / "cleaned_ratings.csv", index=False)
    clean_movies.to_csv(OUTPUT_DIR / "cleaned_movies.csv", index=False)
    print("Preprocessing completed.")
    print(f"Ratings: {len(ratings):,} -> {len(clean_ratings):,}")
    print(f"Movies:  {len(movies):,} -> {len(clean_movies):,}")
    print(f"Saved cleaned files to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
