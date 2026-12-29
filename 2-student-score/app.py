import pandas as pd
import streamlit as st
from sklearn.compose import make_column_transformer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

DATA_URL = "https://raw.githubusercontent.com/KalyanMurapaka45/Student-Perfomance-Prediction/9f22db45ed2457a43a83694a09b0edc66cbd953b/Artifacts/Raw_Data.csv"

@st.cache_resource
def train():
    df = pd.read_csv(DATA_URL)
    X, y = df.drop(columns="math_score"), df["math_score"]
    text_cols = X.select_dtypes(exclude="number").columns.tolist()
    model = make_pipeline(
        make_column_transformer((OneHotEncoder(handle_unknown="ignore"), text_cols),
                                remainder="passthrough"),
        Ridge())
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    return model, X, text_cols, r2_score(yte, pred), mean_absolute_error(yte, pred)

model, X, text_cols, r2, mae = train()
st.title("Student Math Score Predictor")
st.caption(f"Test R2 {r2:.2f} | average error {mae:.1f} marks")
row = {c: st.selectbox(c, sorted(X[c].unique())) if c in text_cols
       else st.slider(c, 0, 100, 65) for c in X.columns}
if st.button("Predict"):
    score = model.predict(pd.DataFrame([row]))[0]
    st.metric("Predicted math score", f"{min(max(score, 0), 100):.0f} / 100")
