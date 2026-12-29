import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

DATA_URL = "https://raw.githubusercontent.com/KalyanMurapaka45/Spam-Email-Detection/c2e057fcf277c46fd66b108dafe5212c177f9fd8/data/dataset/dataset.csv"

@st.cache_resource
def train():
    df = pd.read_csv(DATA_URL, encoding="utf-8-sig").drop_duplicates()
    y = (df["Category"] == "spam").astype(int)
    Xtr, Xte, ytr, yte = train_test_split(df["Message"], y, test_size=0.2,
                                          stratify=y, random_state=42)
    model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)),
                          LinearSVC(class_weight="balanced"))
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    return model, precision_score(yte, pred), recall_score(yte, pred)

model, precision, recall = train()
st.title("Spam Message Detector")
st.caption(f"Test precision {precision:.1%} | recall {recall:.1%} | English messages")
text = st.text_area("Message paste karo")
if st.button("Check") and text.strip():
    if model.predict([text])[0]:
        st.error("Spam")
    else:
        st.success("Not spam")
