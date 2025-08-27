import streamlit as st
import pandas as pd
from joblib import load
from pathlib import Path

st.title("Titanic Survival Predictor")

model_path = Path("models/titanic_logreg.joblib")
if not model_path.exists():
    st.info("No trained model found. Run python src/models/train.py after placing train.csv in data/raw/")
else:
    clf = load(model_path)
    st.success("Model loaded.")

pclass = st.selectbox("Pclass", [1, 2, 3])
sex = st.selectbox("Sex", ["male", "female"])
age = st.number_input("Age", min_value=0.0, max_value=100.0, value=29.0)
sibsp = st.number_input("Siblings/Spouses Aboard (SibSp)", min_value=0, max_value=10, value=0)
parch = st.number_input("Parents/Children Aboard (Parch)", min_value=0, max_value=10, value=0)
fare = st.number_input("Fare", min_value=0.0, max_value=600.0, value=32.2)
embarked = st.selectbox("Embarked", ["S", "C", "Q"])

if st.button("Predict"):
    X = pd.DataFrame([{
    "Pclass": pclass,
    "Sex": sex,
    "Age": age,
    "SibSp": sibsp,
    "Parch": parch,
    "Fare": fare,
    "Embarked": embarked
    }])

if model_path.exists():
    prob = clf.predict_proba(X)[0,1]
    st.metric("Survival probability", f"{prob:.2%}")
else:
    st.warning("Train a model first.")
