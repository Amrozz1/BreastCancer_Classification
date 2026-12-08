# Breast Cancer Survival Classification (k-NN)

Predicting patient status (alive / dead) from clinical features with a k-nearest-neighbours classifier, with a proper train / validation / test split and hyperparameter tuning for *k*.

## Approach

1. Load and scale the features (`StandardScaler`).
2. Split 60 / 20 / 20 into train, validation and test sets (stratified).
3. Try k = 1…20 on the validation set and pick the best (k = 7).
4. Check stability with 5-fold cross-validation (mean accuracy ≈ 0.89).
5. Retrain on train + validation and evaluate once on the test set.

## Results (test set)

| Metric | Score |
|---|---|
| Accuracy | 0.90 |
| Precision | 0.91 |
| Recall | 0.98 |
| F1 | 0.94 |

## Run it

```bash
pip install pandas numpy scikit-learn matplotlib jupyter
jupyter notebook BreastCancer_KNN.ipynb
```

Put `Breast_Cancer_status.csv` in a `data/` folder next to the notebook.

## Tech stack

Python · pandas · scikit-learn · matplotlib
