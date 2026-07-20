# Titanic Kaggle Project

This project is an educational R analysis of the Kaggle Titanic competition. The goal is to predict whether a passenger survived using interpretable statistical methods, especially logistic regression.

The project is designed for learning, so it favors clear feature engineering, validation, and explanation over complex leaderboard-focused models.

## Dataset

Source: [Kaggle Titanic - Machine Learning from Disaster](https://www.kaggle.com/competitions/titanic)

The data files are included in `data/`:

- `train.csv`: labeled training data with the `Survived` outcome
- `test.csv`: unlabeled test data for Kaggle submission
- `gender_submission.csv`: Kaggle's example submission file

## Project Structure

```text
Titanic/
├── data/
│   ├── train.csv
│   ├── test.csv
│   └── gender_submission.csv
├── reports/
│   ├── titanic_eda.qmd
│   └── model_comparison.qmd
├── scripts/
│   └── logistic_modeling.R
├── outputs/
│   └── submission_v2.csv
├── README.md
└── .gitignore
```

## Methods Used

### Exploratory Data Analysis

The EDA report studies missing values, survival rates, categorical variables, numeric variables, and simple feature ideas.

Run:

```bash
quarto render reports/titanic_eda.qmd --to pdf
```

### Missing Value Handling

The modeling workflow fills missing `Age` and `Fare` values using medians. For validation, medians are computed only from the training split to avoid data leakage.

### Logistic Regression

The baseline model is:

```r
Survived ~ Sex + Pclass + Age + Fare
```

This keeps the model interpretable and useful for learning probability, coefficients, and classification thresholds.

### Feature Engineering

The improved model adds:

- `FamilySize = SibSp + Parch + 1`
- `IsAlone`
- `HasCabin`
- `Title`, grouped into `Mr`, `Mrs`, `Miss`, `Master`, and `Rare`

The comparison report also evaluates interactions:

- `Sex * Pclass`
- `Sex * Age`

### Train/Validation Split

The project uses an 80/20 stratified train/validation split on `train.csv`. Validation accuracy is used to compare models before creating the Kaggle submission.

### Kaggle Submission

The current submission file is:

```text
outputs/submission_v2.csv
```

Baseline Kaggle public score:

```text
0.75837
```

`submission_v2.csv` is available as the current engineered-feature submission. Its validation accuracy in this local split was about `0.855`; its Kaggle public score should be recorded here after upload.

## How To Run

Install the main R packages if needed:

```r
install.packages(c("tidyverse", "scales", "rmarkdown", "knitr"))
```

Render the EDA report:

```bash
quarto render reports/titanic_eda.qmd --to pdf
```

Render the modeling comparison report:

```bash
quarto render reports/model_comparison.qmd --to pdf
```

Run the modeling script and regenerate the current submission:

```bash
Rscript scripts/logistic_modeling.R
```

The script writes:

```text
outputs/submission_v2.csv
```

## Notes

This project intentionally does not use random forests, XGBoost, neural networks, or complex ensembles. The focus is on beginner-friendly machine learning ideas:

- carefully checking data
- avoiding validation leakage
- building interpretable features
- comparing models fairly
- understanding why performance changes

