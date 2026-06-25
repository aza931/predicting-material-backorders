# Workflow Logic

This document explains the modeling and exploratory analysis logic implemented in the project.

## Objective

The goal is to identify items likely to go on backorder from operational data. The dataset is highly imbalanced: positive backorder cases are rare compared with non-backorder cases. The workflow therefore focuses on precision-recall behavior rather than accuracy alone.

## Data Source and Reference

The dataset used for this project was found through the following public GitHub repository:

```text
https://github.com/rodrigosantis1/backorder_prediction
```

That repository states that the original dataset comes from Kaggle's "Can You Predict Product Backorders?" dataset and cites the following article:

```text
R. B. Santis, E. P. Aguiar and L. Goliatt,
"Predicting Material Backorders in Inventory Management using Machine Learning,"
4th IEEE Latin American Conference on Computational Intelligence,
Arequipa, Peru, 2017.
```

The dataset files are not redistributed in this repository. They must be placed locally in the `data/` directory.

## Data Preparation

The pipeline loads all CSV files from the selected data directory and concatenates them into one dataset.

The preparation step applies the following rules:

- The first identifier-like column is removed from the modeling features.
- The target column is resolved from `went_on_backorder` when present, otherwise from the last column.
- Negative numeric values are treated as missing for operational measures where negatives are invalid.
- Yes/No categorical fields are converted to `1` and `0`.
- Rows with missing values are removed after conversion.
- The final dataset is shuffled with a fixed random seed.

The workflow supports class sampling through `--sample-majority` and `--sample-minority`. This keeps local experiments practical while preserving the minority class signal.

## Feature Engineering

The feature engineering step adds two families of variables.

Business features:

- `stock_pressure_3m`: forecasted demand minus current inventory
- `coverage_3m`: current inventory divided by short-term forecast
- `coverage_with_transit_3m`: current inventory plus in-transit stock divided by short-term forecast
- `sales_forecast_gap_3m`: short-term forecast minus recent sales

Residual features:

- Forecast values are compared with past sales windows.
- Minimum bank values are compared with past sales and in-transit quantities.
- Forecast values are compared with in-transit quantities.

Residual coefficients are learned on the non-backorder class. The resulting residuals measure how far an item deviates from a linear relationship.

## Preprocessing

Tree-based models use a compact preprocessing pipeline:

- feature engineering
- most-frequent imputation
- selection of numeric, categorical, business, and residual features

Tree models do not require feature scaling, so scaling is not included in the default model path.

## Models

The available model keys are:

- `decision_tree`
- `extra_trees`
- `random_forest`
- `hist_gradient_boosting`

The default run trains `decision_tree`, because it provides a fast and interpretable baseline for local validation.

Each model is trained through `GridSearchCV` or `RandomizedSearchCV`, depending on the size of the parameter search space. The main scoring target is average precision or precision under a minimum recall constraint.

## Cascade Model

The workflow can run a two-stage cascade after the decision tree is trained.

Stage 1 uses the fitted decision tree as a broad filter. Items predicted as non-backorder are rejected immediately.

Stage 2 trains a balanced ensemble only on the items retained by stage 1. When available, the stage 1 probability score is added as an extra feature.

The final prediction is positive only when both stages predict a positive class. This design is intended to reduce noisy alerts while keeping attention on the operational risk zone.

The stage 2 undersampling strategy is adaptive. It uses a strict ratio when the retained zone is still very imbalanced, and switches to automatic balancing when the retained zone is already enriched in positive examples.

## Evaluation

The workflow reports:

- accuracy
- ROC-AUC
- PR-AUC / average precision
- precision, recall, and F1 for the positive class
- number of predicted positive alerts
- classification reports
- precision-recall tables

Operating point tables are exported to compare thresholds under business constraints such as:

- maximize precision while recall remains above a target
- maximize recall while precision remains above a target

## Exploratory Data Analysis

The project also provides a separate EDA entry point through `eda.py`.

The EDA workflow can generate:

- numerical distribution plots by target class,
- signed log-transformed histograms,
- zoomed histograms on the lower 95% of values,
- categorical and binary feature comparisons against the target,
- correlation heatmaps,
- numerical and categorical summary tables.

The categorical EDA automatically detects binary `0/1` variables, including columns that were originally encoded as `Yes/No`.

The EDA workflow is separate from the model-training workflow and can be launched with:

```powershell
.\.venv\Scripts\python.exe eda.py all --data-dir data --output-dir outputs/eda
```

## Optional Diagnostics

RFECV is available with `--run-rfecv`. It evaluates whether a smaller feature set can preserve or improve model quality.

Learning curves are available with `--run-learning-curves`. They help inspect whether additional data is likely to improve validation performance.

Both diagnostics are disabled by default because they can be significantly slower than the standard workflow.

