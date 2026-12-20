# Credit Card Default Risk Prediction

This repository contains the Python code and dataset for my Machine Learning and Predictive Analytics coursework on predicting credit card default using the UCI Default of Credit Card Clients dataset (30,000 rows, 23 features).

## Files in This Repository

- `data/default_credit_card_clients.csv` - Raw UCI dataset
- `src/data_prep.py` - Data loading, duplicate removal, missing code flags, outlier clipping/log transform, and feature engineering
- `src/eda_and_ablation.py` - Summary stats, Spearman/chi-square checks, K-Means/PCA clustering, 5-fold ablation, and plots (`fig1` to `fig3`)
- `src/train_evaluate.py` - Nested 5x3 CV (Logistic Regression, Random Forest, XGBoost, LightGBM, kNN), bootstrap tests, cost threshold tuning, SHAP values, and plots (`fig4` to `fig6`)
- `src/run_all.py` - Main script that runs everything end to end
- `Credit_Default_Risk_Colab.ipynb` - Notebook to run the project in Google Colab
- `requirements.txt` - Python package list

## Setup

Requires Python 3.10 or newer:

```bash
pip install -r requirements.txt
```

## How to Run

Run the full pipeline from the project folder:

```bash
python -m src.run_all
```

Optional flags:

```bash
python -m src.run_all --data data/default_credit_card_clients.csv --figures-dir figures --outputs-dir outputs
```

You can also run the two stages individually:

```bash
python -m src.eda_and_ablation
python -m src.train_evaluate
```

Running the scripts creates the `outputs/` JSON files (`eda_summary.json` and `model_results.json`) and saves `fig1` through `fig6` into `figures/`.
