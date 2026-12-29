import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

ZERO_IS_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]

DATA_URL = "https://raw.githubusercontent.com/shsarv/Machine-Learning-Projects/028b32244cb688cb1beb0ca90754596aeef5e812/Diabetes%20Prediction%20%5BEND%202%20END%5D/diabetes_pipeline/dataset/kaggle_diabetes.csv"

@st.cache_resource
def train():
    df = pd.read_csv(DATA_URL).drop_duplicates()
    df[ZERO_IS_MISSING] = df[ZERO_IS_MISSING].replace(0, np.nan)
    X, y = df.drop(columns="Outcome"), df["Outcome"]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    model = make_pipeline(SimpleImputer(strategy="median"),
                          RandomForestClassifier(n_estimators=200, random_state=42))
    model.fit(Xtr, ytr)
    pred = model.predict(Xte)
    return model, X, accuracy_score(yte, pred), recall_score(yte, pred)

model, X, acc, rec = train()
st.title("Diabetes Risk Checker")
st.caption(f"Test accuracy {acc:.1%} | recall {rec:.1%} | Learning project, not medical advice")
row = {c: st.number_input(c, min_value=0.0, value=float(X[c].median())) for c in X.columns}
if st.button("Predict"):
    data = pd.DataFrame([row])
    data[ZERO_IS_MISSING] = data[ZERO_IS_MISSING].replace(0, np.nan)
    st.metric("Model score for diabetes", f"{model.predict_proba(data)[0, 1]:.0%}")
