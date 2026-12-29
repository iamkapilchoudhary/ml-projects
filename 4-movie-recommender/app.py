import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DATA_URL = "https://raw.githubusercontent.com/KalyanMurapaka45/End-to-End-Movie-Recommendation-System/14e6f7b05fb2ad2379d29aece3ccdba03b00c91c/Artifacts/main_data.csv"

@st.cache_resource
def load():
    df = pd.read_csv(DATA_URL).dropna(subset=["movie_title", "comb"])
    df["movie_title"] = df["movie_title"].str.strip()
    df = df.drop_duplicates("movie_title").reset_index(drop=True)
    vectors = CountVectorizer(stop_words="english").fit_transform(df["comb"])
    return df, vectors

def recommend(title, df, vectors, n=5):
    i = df.index[df["movie_title"] == title][0]
    scores = cosine_similarity(vectors[i], vectors).ravel()
    scores[i] = -1  # wahi movie dobara na dikhe
    best = scores.argsort()[::-1][:n]
    return df.loc[best, ["movie_title", "genres", "director_name"]]

df, vectors = load()
st.title("Movie Recommender")
title = st.selectbox("Movie chuno", sorted(df["movie_title"]))
if st.button("Recommend"):
    st.dataframe(recommend(title, df, vectors), hide_index=True)
