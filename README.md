# Titanic Survival Prediction

**Goal:** Predict passenger survival on the Titanic using tabular data.  
**Dataset:** [Kaggle – Titanic: Machine Learning from Disaster](https://www.kaggle.com/c/titanic).  
**Tech stack:** Python, pandas, scikit-learn, matplotlib, seaborn, Streamlit (optional app).

## 1. Problem
Binary classification: predict `Survived` (0/1) from features such as `Sex`, `Pclass`, `Age`, etc.

## 2. Data
Place `train.csv` (and `test.csv` if used) in `data/raw/`.  
Get files from the Kaggle page above.

## 3. Approach
- EDA → missing values, distributions, target balance  
- Preprocessing → imputation, categorical encoding  
- Baseline → Logistic Regression  
- Compare → Random Forest, Gradient Boosting  
- Validation → Stratified K-Fold

## 4. Results
Track metrics (Accuracy, Precision/Recall, ROC-AUC) and plots (confusion matrix, ROC curve, feature importance).

## 5. Reproducibility
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook
streamlit run app/app.py (Optional)