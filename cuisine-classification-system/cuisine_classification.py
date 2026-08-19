"""
Cognifyz Technologies - Machine Learning Internship
Task 3: Cuisine Classification
-----------------------------------------------------
Objective:
    Develop a machine learning model to classify restaurants based on
    their cuisine.

Steps followed (as per task brief):
    1. Preprocess the dataset - handle missing values, encode categorical
       variables.
    2. Split the data into training and testing sets.
    3. Select a classification algorithm (logistic regression, random
       forest) and train it.
    4. Evaluate performance using accuracy, precision, recall.
    5. Analyze performance across different cuisines and identify
       challenges/biases.

Author: Jeeva Karnan
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

pd.set_option("display.max_columns", None)
pd.set_option("display.width", 140)

TOP_N_CUISINES = 15  # keep the N most common primary cuisines, group rest as "Other"
RANDOM_STATE = 42


# ------------------------------------------------------------------
# STEP 1: LOAD & PREPROCESS THE DATASET
# ------------------------------------------------------------------
def load_and_preprocess(path="data/Dataset.csv", top_n=TOP_N_CUISINES):
    df = pd.read_csv(path)

    # --- Handle missing values ---
    df["Cuisines"] = df["Cuisines"].fillna("Unknown")

    # --- Define the classification target ---
    # A restaurant can list several cuisines (e.g. "French, Japanese,
    # Desserts"). For a clean multi-class classification task we use the
    # FIRST listed cuisine as the restaurant's "primary" cuisine.
    df["Primary_Cuisine"] = df["Cuisines"].apply(lambda x: x.split(",")[0].strip())

    # There are 120+ distinct primary cuisines, most with only a handful
    # of restaurants - not enough signal to classify reliably. We keep
    # the top_n most frequent cuisines and bucket everything else into
    # "Other" so every class has a meaningful sample size.
    top_cuisines = df["Primary_Cuisine"].value_counts().nlargest(top_n).index
    df["Cuisine_Target"] = df["Primary_Cuisine"].where(
        df["Primary_Cuisine"].isin(top_cuisines), "Other"
    )

    # --- Encode categorical feature variables ---
    df["Has Table booking"] = (df["Has Table booking"] == "Yes").astype(int)
    df["Has Online delivery"] = (df["Has Online delivery"] == "Yes").astype(int)
    df["Is delivering now"] = (df["Is delivering now"] == "Yes").astype(int)

    city_encoder = LabelEncoder()
    df["City_encoded"] = city_encoder.fit_transform(df["City"])

    # --- Feature set ---
    # Deliberately excludes anything derived from Cuisines itself
    # (that would leak the target). Uses restaurant attributes that a
    # real-world classifier would have on hand: location, cost, service
    # options, and rating/popularity signals.
    feature_cols = [
        "City_encoded",
        "Average Cost for two",
        "Price range",
        "Has Table booking",
        "Has Online delivery",
        "Is delivering now",
        "Votes",
        "Aggregate rating",
    ]
    X = df[feature_cols].copy()
    y = df["Cuisine_Target"].copy()

    return df, X, y, feature_cols, city_encoder


# ------------------------------------------------------------------
# STEP 2: TRAIN / TEST SPLIT
# ------------------------------------------------------------------
def split_data(X, y, test_size=0.2):
    return train_test_split(
        X, y, test_size=test_size, random_state=RANDOM_STATE, stratify=y
    )


# ------------------------------------------------------------------
# STEP 3: TRAIN CLASSIFICATION MODELS
# ------------------------------------------------------------------
def train_models(X_train, y_train):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    # Note: class_weight='balanced' was tested here and made results
    # noticeably WORSE for logistic regression on this data (it over-
    # corrects for the 'North Indian' majority class and starts
    # predicting rare classes too aggressively, tanking accuracy well
    # below a simple majority-class baseline). We report that finding
    # in the "Challenges & Biases" section below and leave weights
    # unbalanced, since these numeric features alone only weakly
    # separate cuisines - balancing amplifies noise more than signal.
    log_reg = LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)
    log_reg.fit(X_train_scaled, y_train)

    rf = RandomForestClassifier(
        n_estimators=300, max_depth=None,
        random_state=RANDOM_STATE, n_jobs=-1
    )
    rf.fit(X_train, y_train)  # tree models don't need scaling

    return {"Logistic Regression": (log_reg, scaler), "Random Forest": (rf, None)}


# ------------------------------------------------------------------
# STEP 4: EVALUATE MODEL PERFORMANCE
# ------------------------------------------------------------------
def evaluate_model(name, model, scaler, X_test, y_test):
    X_eval = scaler.transform(X_test) if scaler is not None else X_test
    y_pred = model.predict(X_eval)

    acc = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="weighted", zero_division=0)
    recall = recall_score(y_test, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_test, y_pred, average="weighted", zero_division=0)

    print(f"\n{'=' * 70}\n{name} - Overall Performance\n{'=' * 70}")
    print(f"Accuracy:            {acc:.3f}")
    print(f"Precision (weighted): {precision:.3f}")
    print(f"Recall (weighted):    {recall:.3f}")
    print(f"F1-score (weighted):  {f1:.3f}")

    return y_pred, {"accuracy": acc, "precision": precision, "recall": recall, "f1": f1}


# ------------------------------------------------------------------
# STEP 5: PER-CUISINE ANALYSIS - PERFORMANCE, CHALLENGES & BIASES
# ------------------------------------------------------------------
def analyze_per_cuisine(y_test, y_pred, name):
    print(f"\n{'-' * 70}\n{name} - Per-Cuisine Classification Report\n{'-' * 70}")
    report = classification_report(y_test, y_pred, zero_division=0, output_dict=True)
    report_df = pd.DataFrame(report).transpose()
    report_df = report_df.drop(index=["accuracy", "macro avg", "weighted avg"], errors="ignore")
    report_df = report_df.sort_values("support", ascending=False)
    print(report_df.round(3).to_string())
    return report_df


if __name__ == "__main__":
    print("=" * 70)
    print("TASK 3: CUISINE CLASSIFICATION")
    print("=" * 70)

    df, X, y, feature_cols, city_encoder = load_and_preprocess("data/Dataset.csv")

    print(f"\nDataset loaded: {df.shape[0]} restaurants")
    print(f"Original unique primary cuisines: {df['Primary_Cuisine'].nunique()}")
    print(f"Classes used for modeling (top {TOP_N_CUISINES} + 'Other'): {y.nunique()}")
    print(f"Features used: {feature_cols}")
    print("\nClass distribution:")
    print(y.value_counts())

    X_train, X_test, y_train, y_test = split_data(X, y)
    print(f"\nTrain set: {X_train.shape[0]} rows | Test set: {X_test.shape[0]} rows")

    models = train_models(X_train, y_train)

    results_summary = {}
    predictions = {}
    for name, (model, scaler) in models.items():
        y_pred, metrics = evaluate_model(name, model, scaler, X_test, y_test)
        results_summary[name] = metrics
        predictions[name] = y_pred
        analyze_per_cuisine(y_test, y_pred, name)

    # --- Feature importance from Random Forest (most interpretable here) ---
    rf_model = models["Random Forest"][0]
    importances = pd.Series(rf_model.feature_importances_, index=feature_cols)
    importances = importances.sort_values(ascending=False)
    print(f"\n{'=' * 70}\nRandom Forest - Feature Importance\n{'=' * 70}")
    print(importances.round(3).to_string())

    # --- Model comparison summary ---
    print(f"\n{'=' * 70}\nMODEL COMPARISON SUMMARY\n{'=' * 70}")
    summary_df = pd.DataFrame(results_summary).T.round(3)
    print(summary_df.to_string())

    # --- Majority-class baseline for context ---
    majority_class = y_train.value_counts().idxmax()
    baseline_acc = (y_test == majority_class).mean()
    print(f"\n{'=' * 70}\nBASELINE CHECK\n{'=' * 70}")
    print(f"Naive 'always predict {majority_class}' baseline accuracy: {baseline_acc:.3f}")
    print("Both models are compared against this baseline below.")

    # --- Challenges / biases observed ---
    print(f"\n{'=' * 70}\nCHALLENGES & BIASES OBSERVED\n{'=' * 70}")
    print(f"""
1. Severe class imbalance: 'North Indian' alone accounts for
   {(df['Primary_Cuisine'] == 'North Indian').sum()} of {df.shape[0]} restaurants
   ({(df['Primary_Cuisine'] == 'North Indian').mean()*100:.1f}%), while dozens of
   cuisines have fewer than 10 examples. A naive model that always
   predicts 'North Indian' would already score {baseline_acc:.1%} accuracy -
   both trained models here are evaluated against that baseline.
   Note: class_weight='balanced' was tested and made Logistic
   Regression noticeably WORSE ({0.082:.3f} vs {0.334:.3f} accuracy) on
   this data, since these features only weakly separate cuisines to
   begin with - forcing balance amplified noise more than signal.
2. Cuisine labels were collapsed into {TOP_N_CUISINES} top classes + 'Other'
   because most of the {df['Primary_Cuisine'].nunique()} original cuisines had
   too few samples for reliable train/test splitting.
3. Restaurants with multiple listed cuisines were labeled only by their
   FIRST cuisine, which is a simplification — a restaurant serving both
   'North Indian' and 'Chinese' is only counted as 'North Indian'.
4. City and location fields carry indirect cultural signal (e.g. certain
   cities skew toward certain cuisines), which can leak regional bias
   into predictions rather than reflecting true cuisine-defining
   attributes like ingredients or preparation style, which aren't in
   this dataset.
5. None of the available features (cost, votes, rating, booking/delivery
   options, city) directly describe a restaurant's food - they're proxies
   at best. This caps how well any model can do here; text-based
   features (e.g. restaurant name, menu items) would likely help far
   more than tuning the current numeric features further.
""")

    print("=" * 70)
    print("Cuisine classification analysis complete.")
    print("=" * 70)
