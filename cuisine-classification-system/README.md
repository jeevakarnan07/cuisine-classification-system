# Restaurant Cuisine Classification

A multi-class classification model that predicts a restaurant's primary cuisine from its attributes (location, cost, price range, service options, and popularity signals). Built as part of the **Cognifyz Technologies Machine Learning Internship** (Task 3).

## Objective

Develop and evaluate a machine learning model that classifies restaurants by cuisine, then analyze where the model performs well or poorly across different cuisines and why.

## Dataset

- **Source:** `data/Dataset.csv`
- **Size:** 9,551 restaurants
- **Target:** `Primary_Cuisine` — the first cuisine listed in the `Cuisines` field for each restaurant (e.g. `"French, Japanese, Desserts"` → `"French"`)

## Approach

1. **Preprocessing**
   - Missing `Cuisines` filled with `"Unknown"`.
   - `Has Table booking`, `Has Online delivery`, `Is delivering now` encoded from Yes/No to 1/0.
   - `City` label-encoded.

2. **Target Simplification**
   - The dataset contains 120+ distinct primary cuisines, most with only a handful of examples — too sparse to classify reliably.
   - Kept the **15 most frequent cuisines** and grouped everything else into an `"Other"` bucket, giving 16 usable classes.

3. **Features Used** (deliberately excludes anything derived from `Cuisines` itself, to avoid leaking the target):
   - City (encoded), Average Cost for two, Price range, Has Table booking, Has Online delivery, Is delivering now, Votes, Aggregate rating

4. **Train / Test Split**
   - 80/20 stratified split so every cuisine class is proportionally represented in both sets.

5. **Models Trained**
   - Logistic Regression (with feature scaling)
   - Random Forest Classifier

6. **Evaluation**
   - Accuracy, weighted precision, weighted recall, weighted F1
   - Per-cuisine classification report (precision/recall/F1/support for each class)
   - Random Forest feature importances
   - Compared against a naive "always predict the majority class" baseline

## Results

| Model | Accuracy | Precision (weighted) | Recall (weighted) | F1 (weighted) |
|---|---|---|---|---|
| Naive majority-class baseline | 0.313 | – | – | – |
| Logistic Regression | 0.334 | 0.160 | 0.334 | 0.207 |
| Random Forest | 0.331 | 0.276 | 0.331 | 0.292 |

**Feature importance (Random Forest):** Votes (0.361) and Average Cost for two (0.221) and Aggregate rating (0.209) were the strongest predictors — City contributed less (0.123), and service-option flags (table booking, online delivery, delivering now) contributed almost nothing.

Full per-cuisine breakdown is in `sample_output.txt`.

## Challenges & Biases Identified

1. **Severe class imbalance** — "North Indian" alone makes up ~31% of the dataset, so a model that always guesses "North Indian" already scores 31.3% accuracy. Both trained models are evaluated against that baseline rather than in isolation.
2. **`class_weight='balanced'` made things worse, not better** — it was tested on Logistic Regression and dropped accuracy to 0.082 (far below baseline) because the available features only weakly separate cuisines to begin with; forcing class balance amplified noise rather than signal. This is documented in the script rather than silently discarded.
3. **120 cuisines collapsed to 16** — necessary for a reliable train/test split, but it hides fine-grained distinctions (e.g. all "Thai", "Lebanese", "Mediterranean" restaurants fold into "Other").
4. **First-cuisine-only labeling** — a restaurant serving "North Indian, Chinese" is labeled only "North Indian", discarding real multi-cuisine information.
5. **Feature ceiling** — none of the available columns describe the actual food (ingredients, dish names, menu text). Cost, rating, and votes are proxies at best. This caps achievable accuracy; text-based features (restaurant name, menu items) would likely help more than further tuning these numeric features.

## Project Structure

```
cuisine-classification-system/
├── data/
│   └── Dataset.csv              # Restaurant dataset
├── cuisine_classification.py    # Main script: preprocessing, training, evaluation
├── sample_output.txt            # Full captured output from a run
├── requirements.txt
├── .gitignore
└── README.md
```

## How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run training + evaluation
python cuisine_classification.py
```

## Tech Stack

- Python
- pandas, NumPy
- scikit-learn (`LogisticRegression`, `RandomForestClassifier`, `LabelEncoder`, `StandardScaler`, classification metrics)

## Possible Improvements

- Add text-based features from restaurant name or menu descriptions (e.g. TF-IDF).
- Multi-label classification (predict *all* listed cuisines per restaurant, not just the first).
- Try gradient boosting (XGBoost/LightGBM) for a stronger baseline than Random Forest.
- Collect richer features (ingredients, dish tags) if available from a future data source.

## Author

**Jeeva Karnan** — B.Tech, Artificial Intelligence and Data Science
Cognifyz Technologies ML Internship — Task 3: Cuisine Classification

#cognifyz #cognifyzTech #cognifyzTechnologies
