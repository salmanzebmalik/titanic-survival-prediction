import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from joblib import dump
from pathlib import Path

RAW = Path("data/raw/train.csv")
MODEL_DIR = Path("models")
MODEL_DIR.mkdir(exist_ok=True)

def load_data():
    df = pd.read_csv(RAW)
    y = df["Survived"]
    X = df.drop(columns=["Survived", "PassengerId", "Name", "Ticket", "Cabin"])
    return X, y

def build_pipeline(X):
    num_cols = X.select_dtypes(include=["number"]).columns.tolist()
    cat_cols = X.select_dtypes(exclude=["number"]).columns.tolist()
    numeric = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])
    categorical = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore"))
    ])
    pre = ColumnTransformer([
        ("num", numeric, num_cols),
        ("cat", categorical, cat_cols)
    ])

    clf = LogisticRegression(max_iter=1000)
    pipe = Pipeline([("pre", pre), ("clf", clf)])
    return pipe

def main():
    X, y = load_data()
    pipe = build_pipeline(X)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc")
    print(f"CV ROC-AUC: {scores.mean():.3f} ± {scores.std():.3f}")

    pipe.fit(X, y)
    dump(pipe, MODEL_DIR / "titanic_logreg.joblib")
    print("Saved model to models/titanic_logreg.joblib")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc")
    print(f"CV ROC-AUC: {scores.mean():.3f} ± {scores.std():.3f}")

    pipe.fit(X, y)
    dump(pipe, MODEL_DIR / "titanic_logreg.joblib")
    print("Saved model to models/titanic_logreg.joblib")
    
if __name__ == "__main__":
    main()
