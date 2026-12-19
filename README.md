# Task 03: Features and Tuning (Cars MPG Dataset)

Building on my Task 01 and Task 02 projects using the `mpg` cars dataset, this project tests whether **feature engineering** and **hyperparameter tuning** improve my winning **Random Forest** model—evaluated reliably with **5-fold cross-validation**.

## What I Did
- Loaded the public `mpg` dataset using `seaborn` and dropped rows with missing values.
- Evaluated the default **Random Forest Regressor** on the original 6 features (`cylinders`, `displacement`, `horsepower`, `weight`, `acceleration`, `model_year`) using **5-fold cross-validation** (`cv=5`, MAE) instead of a single 80/20 split.
- Engineered **two new features**:
  - `weight_per_hp` = `weight / horsepower` (weight-to-power ratio)
  - `power_per_cyl` = `horsepower / cylinders` (horsepower per cylinder)
- Tuned hyperparameters using **GridSearchCV** with 5-fold cross-validation across `n_estimators`, `max_depth`, and `min_samples_split`.
- Best hyperparameters found: `{'max_depth': 10, 'min_samples_split': 2, 'n_estimators': 200}`.

## Before-and-After Results (5-Fold CV MAE)
| Stage | CV MAE (mpg) |
| Before (Original features + Default RF) | **2.147** |
| After (+2 Engineered features + Tuned RF) | 2.178 |

*(Difference: **-0.031 mpg** — lower MAE is better.)*

## Key Findings & Decisions
- **Cross-validation over a single split:** Using 5-fold CV gives a much more realistic estimate of model error than a single 80/20 split.
- **Honest result:** On this small dataset, adding `weight_per_hp` and `power_per_cyl` with the tested hyperparameter grid slightly *increased* the CV MAE by **0.031 mpg** (from **2.147** to **2.178**). That means the original 6 features with default settings generalized slightly better, and the new ratio features introduced minor noise rather than helping.
- **Metric choice:** Kept **MAE (Mean Absolute Error)** to stay consistent with Tasks 01 and 02 and keep error directly interpretable in `mpg`.

## How to Run
1. Install dependencies:
   ```bash
   pip install numpy pandas seaborn scikit-learn
