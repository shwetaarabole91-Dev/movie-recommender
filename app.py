import pandas as pd
import re
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="Movie Recommender", page_icon="🎬")
st.title("🎬 Movie Recommendation System")
st.write("Content-Based Recommendation using TF-IDF + Cosine Similarity")

# Load Data - Cached so it loads fast
@st.cache_data
def load_data():
    df = pd.read_csv('tmdb_5000_movies.csv')
    df['overview'] = df['overview'].fillna('')
    df['genres'] = df['genres'].fillna('')
    df['keywords'] = df['keywords'].fillna('')
    # Simple cleaning - lowercase + remove punctuation
    def clean_text(text):
        text = str(text).lower()
        text = re.sub(r'[^a-zA-Z0-9\s]', '', text)
        return text
    df['combined_text'] = df['overview'] + ' ' + df['genres'] + ' ' + df['keywords']
    df['clean_text'] = df['combined_text'].apply(clean_text)
    return df

@st.cache_resource
def build_model(df):
    tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2), stop_words='english')
    tfidf_matrix = tfidf.fit_transform(df['clean_text'])
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    indices = pd.Series(df.index, index=df['title']).drop_duplicates()
    return cosine_sim, indices

df = load_data()
cosine_sim, indices = build_model(df)

def recommend(item_name, top_n=5):
    idx = indices[item_name]
    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = sim_scores[1:top_n+1]
    movie_indices = [i[0] for i in sim_scores]
    result_df = df.iloc[movie_indices][['title', 'overview']]
    return result_df

# --- UI ---
selected_movie = st.selectbox("Select a Movie You Liked:", sorted(df['title'].unique()))

top_n = st.slider("How many recommendations?", 3, 10, 5)

if st.button("Get Recommendations"):
    recommendations = recommend(selected_movie, top_n=top_n)
    st.subheader(f"Because you liked '{selected_movie}', you may also like:")
    for i, row in recommendations.iterrows():
        st.markdown(f"**{row['title']}**")
        st.write(row['overview'][:250] + "...")
        st.divider()

st.sidebar.markdown("### How it works?")
st.sidebar.write("1. TF-IDF converts overview + genres into vectors")
st.sidebar.write("2. Cosine Similarity finds similar movies")
st.sidebar.write("3. Top N most similar movies are shown")