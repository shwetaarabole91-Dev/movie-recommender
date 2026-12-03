# 🎬 Movie Recommendation System - GenAI Task 20

## Dataset
- **Name:** TMDB 5000 Movie Dataset
- **Link:** https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata
- **File Used:** tmdb_5000_movies.csv

## How it Works
1. **Preprocessing:** Lowercase, remove punctuation, fill missing values, combine overview + genres + keywords into clean_text
2. **TF-IDF:** TfidfVectorizer(max_features=5000, ngram_range=(1,2)) converts text to vectors
3. **Cosine Similarity:** Measures angle between vectors to find similar movies
4. **Recommendation:** `recommend(movie_name, top_n=5)` returns top 5 similar movies

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
