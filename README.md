# Lead Scoring — Conversion Prediction for EdTech

Predicting which leads are most likely to convert into paying customers for an EdTech company (ExtraaLearn), so the sales team can prioritize outreach instead of contacting every lead with equal effort.

## Problem Statement

EdTech companies generate large volumes of leads through multiple channels (website, mobile app, referrals, media campaigns), but sales teams have limited bandwidth to follow up with all of them. This project builds a classification model that scores each lead's likelihood of conversion, allowing the sales team to focus on high-probability leads first.

## Dataset

- **Source:** ExtraaLearn lead data (`ExtraaLearn.csv`)
- **Size:** 4,612 leads, 15 original features
- **Target:** `status` (1 = converted, 0 = not converted)
- **Features include:**
  - Demographics: `age`, `current_occupation`
  - Engagement: `website_visits`, `time_spent_on_website`, `page_views_per_visit`, `last_activity`
  - Acquisition channel: `first_interaction`, `print_media_type1/2`, `digital_media`, `educational_channels`, `referral`
  - Profile: `profile_completed`

## Approach

1. **EDA** — distribution analysis, class balance check, correlation of features with conversion
2. **Preprocessing** — outlier capping on skewed engagement features, categorical encoding, feature scaling (fit on train split only, to avoid leakage)
3. **Class imbalance handling** — SMOTE oversampling on the training set only, applied inside a pipeline to prevent leakage into cross-validation folds
4. **Modeling** — compared Decision Tree, KNN, Random Forest, Gradient Boosting, and XGBoost; tuned each with `GridSearchCV`
5. **Ensembling** — Stacking Classifier combining the best-performing base models
6. **Explainability** — SHAP values to understand which features drive conversion predictions
7. **Evaluation** — Accuracy, Precision, Recall, F1-score, and ROC-AUC (F1/AUC prioritized over accuracy due to class imbalance)

## Results

(post hyperparameter tuning, sorted by F1-score)

| Model | Accuracy | Precision | Recall | F1-score |
|---|---|---|---|---|
| **XGBoost** | 85.26% | 75.34% | 77.46% | **76.39%** |
| Stacking Classifier | 84.10% | 72.10% | 78.87% | 75.34% |
| Gradient Boosting | 84.39% | 75.12% | 73.71% | 74.41% |
| Random Forest | 82.51% | 69.66% | 76.53% | 72.93% |
| Decision Tree | 76.73% | 58.90% | 80.75% | 68.12% |
| KNN | 77.75% | 61.75% | 72.77% | 66.81% |

**XGBoost was selected as the best model**, with the highest F1-score — balancing precision and recall well for the business use case of prioritizing leads without missing too many genuine converters.

> **Note:** These numbers are from an earlier pipeline version. A revised, leak-free version (train/test split performed *before* scaling and outlier capping, SMOTE applied inside a cross-validation pipeline) is in progress — updated metrics will replace these once that rerun is complete.

## Key Insights

- *(e.g., "Leads whose first interaction was the website convert at a notably higher rate than mobile app leads.")*
- *(e.g., "Time spent on website and number of website visits are among the strongest predictors of conversion.")*
- *(e.g., "Leads with a fully completed profile are more likely to convert — suggests profile completion nudges could improve conversion rates.")*

## Tech Stack

`Python` · `pandas` · `numpy` · `scikit-learn` · `XGBoost` · `imbalanced-learn` (SMOTE) · `SHAP` · `matplotlib` · `seaborn` · `plotly`

## Project Structure

```
├── notebooks/
│   └── lead_scoring.ipynb      # Full EDA → modeling → evaluation pipeline
├── requirements.txt
├── README.md
└── LICENSE
```

## How to Run

```bash
git clone https://github.com/Tushar-Bhadouria/Lead-Scoring---Conversion-Prediction-for-EdTech.git
cd Lead-Scoring---Conversion-Prediction-for-EdTech
pip install -r requirements.txt
jupyter notebook notebooks/lead_scoring.ipynb
```

## Future Improvements

- Deploy as a simple Streamlit app for interactive lead scoring
- Add threshold tuning based on sales team capacity constraints
- Feature engineering: engagement composite scores, channel-touchpoint counts

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.
