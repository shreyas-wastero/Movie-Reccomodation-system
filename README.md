# 🎬 Movie Recommendation System (Mini Project)

Content-based, similarity-driven recommender using **TF-IDF + cosine similarity**.

## Tools needed
- Python 3.9+ (https://www.python.org/downloads/)
- pandas, numpy, scikit-learn (see requirements.txt)
- Any editor: VS Code, PyCharm, or Jupyter

## Setup
```bash
cd movie_recommender
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python recommender.py
```

## Files
| File | Purpose |
|---|---|
| movies.csv | Sample dataset (title, year, genres, rating, overview) |
| recommender.py | Model + command-line menu |
| requirements.txt | Dependencies |

## How it works
1. Each movie's genres (weighted x3) and overview are combined into one text "soup".
2. TF-IDF converts each soup into a numeric vector.
3. Cosine similarity measures how close two movies (or a user profile and a movie) are.
4. Results are ranked by similarity, with a small bonus for high ratings.

Modes: by genres, by one liked movie, by several liked movies (averaged taste vector).

## Use the real MovieLens / TMDB dataset
Keep the same columns: `title, year, genres (pipe separated), rating, overview`.
Download MovieLens (https://grouplens.org/datasets/movielens/) or the TMDB 5000 dataset from Kaggle,
merge into that format, save as movies.csv. No code changes needed.

## Ideas to extend
- Add director/cast columns to the soup
- Web UI with Streamlit or Flask
- Evaluate with precision@k; add collaborative filtering (user ratings matrix)
