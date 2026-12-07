# Cognevance Movie Recommendation System

A beginner-friendly movie recommendation project built with Python, Pandas, scikit-learn and Streamlit. It uses **user-based collaborative filtering** with cosine similarity.

## Features
- Load MovieLens Latest Small ratings and movie metadata
- Basic data validation and preprocessing
- Explore popular movies, ratings and genres
- Recommend movies for a selected user
- Similar-user collaborative filtering with a popular-movie fallback
- Streamlit dashboard

## Dataset
Download the official [MovieLens Latest Small dataset](https://files.grouplens.org/datasets/movielens/ml-latest-small.zip).
Extract the ZIP and copy `ratings.csv` and `movies.csv` into `dataset/`.
The project can also use `tags.csv` and `links.csv`, but they are optional.

Dataset source: GroupLens Research, University of Minnesota. Read the `README.txt` and terms included with the dataset before reuse or redistribution.

Expected structure:
```text
cognevance_movie_recommendation/
├── app.py
├── dataset/
│   ├── movies.csv
│   └── ratings.csv
├── notebooks/
├── src/
│   ├── __init__.py
│   ├── data_preprocessing.py
│   ├── eda.py
│   └── recommendation.py
├── outputs/
├── models/
├── screenshots/
├── requirements.txt
└── README.md
```

## Setup (Windows PowerShell)
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Download and extract the dataset as described above. Then run:
```powershell
python src/data_preprocessing.py
python src/eda.py
python -m streamlit run app.py
```

## How recommendations work
1. A user–movie matrix is created from explicit ratings.
2. Cosine similarity is calculated between users.
3. For a selected user, ratings from the most similar users are combined into predicted scores for movies the selected user has not rated.
4. Highest predicted scores are returned first.
5. If there are not enough similar-user recommendations, popular movies are used as a fallback.

This is an educational baseline, not a production-scale recommender. It does not use movie content or guarantee personal taste.

## Project files
- `src/data_preprocessing.py`: loads, validates, cleans and saves prepared CSVs.
- `src/eda.py`: creates summary charts and analysis.
- `src/recommendation.py`: collaborative filtering implementation.
- `app.py`: interactive Streamlit dashboard.

## Troubleshooting
- **Dataset missing:** ensure `dataset/ratings.csv` and `dataset/movies.csv` exist.
- **No user recommendations:** choose a user ID present in `ratings.csv`; fallback recommendations may appear if too few co-rating neighbours exist.
- **PowerShell activation blocked:** run `Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass`, then activate the environment again.
- **Import error:** run commands from the project root after activating the virtual environment.

## Submission checklist
- [ ] Add the dataset files (check dataset terms first)
- [ ] Run preprocessing and EDA scripts
- [ ] Test recommendations for multiple users
- [ ] Capture screenshots in `screenshots/`
- [ ] Update this README with your own results and observations
- [ ] Create a GitHub repository named `cognevance_movie_recommendation`
- [ ] Push the source code and share the repository link as instructed by your internship document
