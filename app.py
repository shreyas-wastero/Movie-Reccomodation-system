"""Tiny Flask server: serves the UI and exposes the recommender as a JSON API."""
import json
from flask import Flask, jsonify, request, send_file
from recommender import MovieRecommender

app = Flask(__name__)
rec = MovieRecommender("movies.csv")


def to_json(df):
    return json.loads(df.rename(columns={"match_%": "match"}).to_json(orient="records"))


@app.get("/")
def index():
    return send_file("index.html")


@app.get("/api/meta")
def meta():
    return jsonify(genres=rec.all_genres, titles=sorted(rec.df["title"].tolist()))


@app.post("/api/recommend")
def recommend():
    body = request.get_json(force=True)
    n = int(body.get("n", 6))
    try:
        if body.get("mode") == "genres":
            out = rec.by_genres(body.get("genres", []), n)
        else:
            out = rec.by_liked_movies(body.get("titles", []), n)
    except ValueError as e:
        return jsonify(error=str(e)), 400
    return jsonify(results=to_json(out))


if __name__ == "__main__":
    app.run(debug=True)
