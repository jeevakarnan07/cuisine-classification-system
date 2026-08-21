# Restaurant Cuisine Classification

Multi-class machine learning project that predicts a restaurant's primary cuisine from location, pricing, service, popularity, and rating attributes.

## Project Overview

Built for the Cognifyz Technologies Machine Learning Internship (Task 3). The dataset contains more than 120 primary-cuisine labels, so the current experiment keeps the 15 most frequent cuisines and groups the remaining classes into `Other`, producing 16 modeling classes.

## Pipeline

- Clean missing values.
- Encode service flags as binary features.
- Encode city information.
- Use an 80/20 stratified train/test split.
- Train Logistic Regression and Random Forest classifiers.
- Compare against a majority-class baseline.
- Report accuracy, weighted precision, weighted recall, weighted F1, per-class metrics, and feature importance.

## Current Results

| Model | Accuracy | Weighted F1 |
|---|---:|---:|
| Majority baseline | 31.3% | — |
| Logistic Regression | 33.4% | 20.7% |
| Random Forest | 33.1% | 29.2% |

The results show that the current tabular features provide only limited information about cuisine. This is an important project finding, not a result to hide: cuisine is fundamentally related to food/menu information that is not represented well by the current columns.

## Main Limitations

- Strong class imbalance.
- 120+ cuisines reduced to 16 classes.
- Only the first cuisine is used as the target label.
- No menu, dish, ingredient, or food-description text is available.
- Current models only modestly outperform the majority baseline.

## Tech Stack

Python · pandas · NumPy · scikit-learn

## Project Structure

```text
cuisine-classification-system/
├── data/
│   └── Dataset.csv
├── cuisine_classification.py
├── sample_output.txt
├── requirements.txt
├── .gitignore
└── README.md
```

## Run Locally

```bash
pip install -r requirements.txt
python cuisine_classification.py
```

## Recommended Next Improvements

### Priority 1 — Add text features
Use TF-IDF on restaurant names, cuisine text, or menu descriptions when available. This is the most meaningful upgrade because the current tabular features do not describe the food itself.

### Priority 2 — Multi-label classification
Predict every cuisine served by a restaurant instead of selecting only the first cuisine.

### Priority 3 — Better imbalance handling
Compare macro-F1, class-specific recall, class weights, and resampling rather than relying mainly on accuracy.

### Priority 4 — Stronger models
Benchmark tuned Random Forest and gradient-boosting models after the feature representation is improved.

## Resume Description

**Restaurant Cuisine Classification | Python, scikit-learn** — Built and evaluated a 16-class cuisine classifier with stratified validation, Logistic Regression and Random Forest models, class-imbalance analysis, per-class metrics, and feature-importance interpretation.

## Author

**Jeeva Karnan** · B.Tech Artificial Intelligence & Data Science
