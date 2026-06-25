# Predicting Material Backorders

Machine learning project for predicting material backorders from tabular inventory, sales, forecast, and supplier performance data.

The project contains two separate command-line entry points:

- `main.py`: runs the machine learning workflow.
- `eda.py`: runs exploratory data analysis and visualizations.

The code is organized as a Python package under `src/backorder_prediction/`.

## Project Structure

```text
.
├── main.py
├── eda.py
├── README.md
├── requirements.txt
├── data/
│   └── .gitkeep
├── outputs/
│   └── .gitkeep
├── docs/
│   └── workflow_logic.md
└── src/
    └── backorder_prediction/
        ├── __init__.py
        ├── __main__.py
        ├── cli.py
        ├── config.py
        ├── data.py
        ├── diagnostics.py
        ├── evaluation.py
        ├── features.py
        ├── models.py
        ├── reporting.py
        ├── workflow.py
        ├── eda_cli.py
        ├── eda_numeric.py
        └── eda_categorical.py
```

The project root is the folder that contains `main.py`, `eda.py`, `README.md`, `requirements.txt`, `data/`, `outputs/`, and `src/`.

## Dataset

The dataset files are **not included in this repository**.

Place the CSV files locally in the `data/` directory:

```text
data/
  Kaggle_Training_Dataset_v2.csv
  Kaggle_Test_Dataset_v2.csv
```

The `data/.gitkeep` file only keeps the empty `data/` folder visible in Git. It does not force Git to track the CSV files. The CSV files should remain local and should normally be ignored through `.gitignore`.

Recommended `.gitignore` entries:

```gitignore
.venv/
__pycache__/
*.py[cod]

data/*.csv

outputs/*
!outputs/.gitkeep
```

## Dataset Source and Reference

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

The same upstream repository provides a ResearchGate link to the article:

```text
https://www.researchgate.net/publication/319553365_Predicting_Material_Backorders_in_Inventory_Management_using_Machine_Learning
```

### License and redistribution note

The dataset is not redistributed in this repository. Users should obtain the dataset themselves and place the CSV files in `data/`.

The upstream GitHub repository does not appear to provide an explicit license file. Therefore, this project only references the dataset source and related article; it does not copy or redistribute upstream code or dataset files.

## Installation

Run the following commands from the project root.

Create a virtual environment:

```powershell
python -m venv .venv
```

Upgrade `pip` inside the virtual environment:

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
```

Install the project dependencies:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

You do not need to activate the virtual environment if you call its Python executable directly.

With direct virtual-environment Python:

```powershell
.\.venv\Scripts\python.exe main.py --help
```

With activation:

```powershell
.\.venv\Scripts\Activate.ps1
python main.py --help
```

Both approaches are valid.

## Running the Machine Learning Workflow

Run the default workflow:

```powershell
.\.venv\Scripts\python.exe main.py --data-dir data --output-dir outputs
```

Run a shorter smoke test:

```powershell
.\.venv\Scripts\python.exe main.py --data-dir data --output-dir outputs\smoke --sample-majority 5000 --sample-minority 200 --cv-splits 2 --models decision_tree --n-jobs 1
```

Run specific models:

```powershell
.\.venv\Scripts\python.exe main.py --data-dir data --output-dir outputs --models decision_tree extra_trees random_forest hist_gradient_boosting
```

Disable the cascade model:

```powershell
.\.venv\Scripts\python.exe main.py --data-dir data --output-dir outputs --no-cascade
```

Run optional diagnostics:

```powershell
.\.venv\Scripts\python.exe main.py --data-dir data --output-dir outputs --run-rfecv --run-learning-curves
```

## Machine Learning Outputs

The workflow writes reports under the selected output directory, for example:

```text
outputs/
  summary_comparatif.csv
  predictions.csv
  DecisionTree/
    classification_report_default_threshold.csv
    precision_recall_curve.csv
    operating_points.csv
    summary_model.csv
```

Depending on the selected options, additional RFECV and learning-curve files may also be produced.

## Exploratory Data Analysis

The project provides a separate EDA entry point through `eda.py`.

Run numerical EDA:

```powershell
.\.venv\Scripts\python.exe eda.py numeric --data-dir data --output-dir outputs/eda
```

Run categorical and binary EDA:

```powershell
.\.venv\Scripts\python.exe eda.py categorical --data-dir data --output-dir outputs/eda
```

Run all EDA outputs:

```powershell
.\.venv\Scripts\python.exe eda.py all --data-dir data --output-dir outputs/eda
```

Limit the number of generated plots if needed:

```powershell
.\.venv\Scripts\python.exe eda.py numeric --data-dir data --output-dir outputs/eda --max-numeric-plots 5
```

```powershell
.\.venv\Scripts\python.exe eda.py categorical --data-dir data --output-dir outputs/eda --max-categorical-plots 5
```

## EDA Outputs

The EDA workflow writes tables and figures under `outputs/eda/`:

```text
outputs/eda/
  tables/
    eda_column_inventory.csv
    numeric_feature_summary.csv
    numeric_correlations_with_target.csv
    categorical_feature_summary.csv
    categorical_distribution_by_target.csv
  figures/
    numeric/
      distribution_*.png
      correlations_total.png
      correlations_target_0.png
      correlations_target_1.png
    categorical/
      categorical_*.png
      top_binary_features_phi_cramers_v.png
```

The numerical EDA compares feature distributions between the target classes using signed log-transformed histograms and zoomed views on the lower 95% of values.

The categorical EDA automatically detects binary `0/1` columns, including variables that were originally encoded as `Yes/No`, and compares their distributions against the target.

## Main Command-Line Options

Important options for the ML workflow:

```text
--data-dir
--output-dir
--target-column
--sample-majority
--sample-minority
--no-sampling
--test-size
--cv-splits
--random-state
--models
--n-iter
--n-jobs
--no-cascade
--run-rfecv
--run-learning-curves
--no-export
```

Important options for the EDA workflow:

```text
numeric | categorical | all
--data-dir
--output-dir
--target-column
--random-state
--no-balanced-plot-sample
--max-numeric-plots
--max-categorical-plots
```


## Notes

This project is intended for local experimentation and educational use. It focuses on the precision-recall behavior of backorder prediction models because the positive backorder class is highly imbalanced.
