"""
Movie Recommendation System (content-based, similarity-based)
-------------------------------------------------------------
Recommends movies from:
  1. a user's favourite GENRES
  2. movies the user has previously LIKED

Technique : TF-IDF vectorisation + cosine similarity
Libraries : pandas, numpy, scikit-learn
"""

import difflib
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _genre_tokens(genres: str) -> list[str]:
    """'Action|Sci-Fi' -> ['action', 'scifi']  (keeps each genre as ONE token)."""
    return [re.sub(r"[^a-z0-9]", "", g.lower()) for g in genres.split("|") if g]


class MovieRecommender:
    GENRE_WEIGHT = 3        # how strongly genres count compared to the overview text
    RATING_WEIGHT = 0.15    # small bonus for highly rated movies (0 = ignore ratings)

    def __init__(self, csv_path: str = "movies.csv"):
        self.df = pd.read_csv(csv_path).fillna("")
        self.df["title_key"] = self.df["title"].str.lower().str.strip()
        self._build_model()

    # ------------------------------------------------------------------
    # 1. Feature engineering + model
    # ------------------------------------------------------------------
    def _build_model(self) -> None:
        """Create a 'soup' of text per movie and convert it to TF-IDF vectors."""
        def make_soup(row):
            genre_part = " ".join(_genre_tokens(row["genres"]) * self.GENRE_WEIGHT)
            return f"{genre_part} {row['overview']}"

        self.df["soup"] = self.df.apply(make_soup, axis=1)

        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.matrix = self.vectorizer.fit_transform(self.df["soup"])

        # Movie-to-movie similarity (n x n)
        self.sim_matrix = cosine_similarity(self.matrix)

        self.all_genres = sorted(
            {g for gs in self.df["genres"] for g in gs.split("|") if g}
        )

    # ------------------------------------------------------------------
    # Utilities
    # ------------------------------------------------------------------
    def find_title(self, query: str):
        """Case-insensitive + fuzzy title lookup. Returns the real title or None."""
        query = query.lower().strip()
        if query in self.df["title_key"].values:
            return self.df.loc[self.df["title_key"] == query, "title"].iloc[0]
        close = difflib.get_close_matches(query, self.df["title_key"], n=1, cutoff=0.5)
        if close:
            return self.df.loc[self.df["title_key"] == close[0], "title"].iloc[0]
        # fallback: substring match
        sub = self.df[self.df["title_key"].str.contains(re.escape(query))]
        return sub["title"].iloc[0] if len(sub) else None

    def _rank(self, similarity: np.ndarray, exclude: list[int], n: int) -> pd.DataFrame:
        """Blend similarity with rating, drop excluded movies, return top-n."""
        score = (1 - self.RATING_WEIGHT) * similarity + \
                self.RATING_WEIGHT * (self.df["rating"].astype(float).values / 10)
        score[exclude] = -1                      # never recommend what they already gave
        top = np.argsort(score)[::-1][:n]
        out = self.df.iloc[top][["title", "year", "genres", "rating"]].copy()
        out["match_%"] = (similarity[top] * 100).round(1)
        return out.reset_index(drop=True)

    # ------------------------------------------------------------------
    # 2. Recommendation modes
    # ------------------------------------------------------------------
    def by_movie(self, title: str, n: int = 5) -> pd.DataFrame:
        """Movies similar to ONE movie."""
        real = self.find_title(title)
        if real is None:
            raise ValueError(f"Movie '{title}' not found in the dataset.")
        idx = self.df.index[self.df["title"] == real][0]
        return self._rank(self.sim_matrix[idx].copy(), exclude=[idx], n=n)

    def by_liked_movies(self, titles: list[str], n: int = 5) -> pd.DataFrame:
        """Movies similar to the AVERAGE taste of several liked movies."""
        idxs = []
        for t in titles:
            real = self.find_title(t)
            if real is None:
                print(f"  (skipping '{t}' - not found)")
                continue
            idxs.append(self.df.index[self.df["title"] == real][0])
        if not idxs:
            raise ValueError("None of the given movies were found.")
        profile = np.asarray(self.matrix[idxs].mean(axis=0))        # user taste vector
        sim = cosine_similarity(profile, self.matrix).ravel()
        return self._rank(sim, exclude=idxs, n=n)

    def by_genres(self, genres: list[str], n: int = 5) -> pd.DataFrame:
        """Movies matching the user's favourite genres."""
        tokens = [re.sub(r"[^a-z0-9]", "", g.lower()) for g in genres]
        valid = {re.sub(r"[^a-z0-9]", "", g.lower()) for g in self.all_genres}
        tokens = [t for t in tokens if t in valid]
        if not tokens:
            raise ValueError(f"No valid genres. Choose from: {', '.join(self.all_genres)}")
        query_vec = self.vectorizer.transform([" ".join(tokens * self.GENRE_WEIGHT)])
        sim = cosine_similarity(query_vec, self.matrix).ravel()
        return self._rank(sim, exclude=[], n=n)


# --------------------------------------------------------------------------
# 3. Simple command-line menu
# --------------------------------------------------------------------------
def main():
    rec = MovieRecommender("movies.csv")
    print("\n🎬  MOVIE RECOMMENDATION SYSTEM")
    print(f"    {len(rec.df)} movies loaded\n")

    menu = """
 1) Recommend by favourite GENRES
 2) Recommend by ONE movie I liked
 3) Recommend by SEVERAL movies I liked
 4) Show available genres / movies
 5) Quit
"""
    while True:
        print(menu)
        choice = input("Choose an option (1-5): ").strip()
        try:
            if choice == "1":
                g = input("Enter genres separated by commas (e.g. Action, Sci-Fi): ")
                print(rec.by_genres([x.strip() for x in g.split(",")]).to_string(index=False))
            elif choice == "2":
                t = input("Enter a movie you liked: ")
                print(f"\nBecause you liked '{rec.find_title(t)}':\n")
                print(rec.by_movie(t).to_string(index=False))
            elif choice == "3":
                t = input("Enter liked movies separated by commas: ")
                print(rec.by_liked_movies([x.strip() for x in t.split(",")]).to_string(index=False))
            elif choice == "4":
                print("\nGenres:", ", ".join(rec.all_genres))
                print("\nMovies:", " | ".join(rec.df["title"]))
            elif choice == "5":
                print("Enjoy your movie night! 🍿")
                break
            else:
                print("Please enter a number from 1 to 5.")
        except ValueError as e:
            print("⚠️ ", e)


if __name__ == "__main__":
    main()
