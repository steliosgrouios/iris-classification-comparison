# Leakage-Free Classifier Comparison on the Iris Dataset

A Python (`scikit-learn`) workflow that compares six classification algorithms on the Iris dataset using a methodologically sound evaluation protocol: leakage-free pipelines, hyperparameter tuning with cross-validation, and nested cross-validation for a fair model comparison.

## Motivation

A first version of this project (an academic assignment) tuned parameters by looking at test-set accuracy and compared models on different random splits. With only 38 test samples, a single misclassification changes accuracy by ~2.6%, so those differences were mostly noise. This repository is a rewrite that fixes the evaluation methodology and reports uncertainty honestly.

## Methodology

1. **One shared stratified split** (75% train / 25% test) for all models, so comparisons are like-for-like.
2. **Pipelines:** scaling (`StandardScaler`) is part of each pipeline for scale-sensitive models (KNN, SVM, Logistic Regression, Gaussian NB), so no information leaks from validation folds.
3. **Hyperparameter tuning** with `GridSearchCV` (5-fold stratified) on the training set only.
4. **Held-out test set** used once per model for the final report (accuracy, macro precision/recall/F1, confusion matrix).
5. **Nested cross-validation** on the full dataset (inner loop: tuning, outer loop: evaluation) to compare models without optimistic bias.

## Models & Search Spaces

| Model | Tuned hyperparameters |
|---|---|
| KNN | `n_neighbors` = 1..20 |
| SVM | kernel (linear, RBF, polynomial deg. 2/3), `C` |
| Logistic Regression | `C`, `l1_ratio` (L2 / Elastic Net / L1) |
| Decision Tree | criterion (gini, entropy), `max_depth` |
| Random Forest | `n_estimators`, `max_depth` |
| Gaussian Naive Bayes | `var_smoothing` |

## Results

Nested 5x5 cross-validation accuracy (seed 42):

| Model | Nested CV accuracy (mean ± std) | Test accuracy |
|---|---|---|
| KNN | 0.9667 ± 0.0298 | 0.9737 |
| Logistic Regression | 0.9667 ± 0.0298 | 0.9211 |
| SVM | 0.9600 ± 0.0133 | 0.9211 |
| Decision Tree | 0.9600 ± 0.0249 | 0.8947 |
| Random Forest | 0.9600 ± 0.0249 | 0.9211 |
| Gaussian NB | 0.9600 ± 0.0249 | 0.9211 |

The full table (including macro metrics and best parameters) is written to `outputs/model_comparison_summary.csv`.

## Key Observations

* **Models are statistically indistinguishable here.** All six reach 96–97% nested CV accuracy, with standard deviations (1.3–3%) larger than the gaps between models. Differences on the 38-sample test set (e.g. KNN 97.4% vs. Decision Tree 89.5%) correspond to 1–3 samples and should not be read as a ranking.
* **Class separability:** *Iris-setosa* is cleanly separated; nearly all errors involve *versicolor* vs. *virginica*, which partially overlap.
* **Feature importance:** petal length and petal width are the most informative features, according to the Random Forest importances.
* **Evaluation matters more than the algorithm:** on a dataset this easy, the choice of evaluation protocol changes the conclusions more than the choice of model.

## Outputs

Running the script creates an `outputs/` folder with:

* confusion matrices for every model (`cm_*.png`)
* KNN cross-validated accuracy curve for k = 1..20 (`knn_cv_accuracy.png`)
* decision tree visualization (`decision_tree.png`)
* Random Forest feature importances and a scatter plot of the top two features
* per-class KDE feature distributions (`kde_distributions.png`)
* `model_comparison_summary.csv`

## Getting Started

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
python iris_classifiers.py
```

Tested with scikit-learn 1.9. The Logistic Regression grid uses `l1_ratio` instead of the deprecated `penalty` argument, so older scikit-learn versions may need a small adjustment.

## Repository Structure

* `iris-classification-comparison.py` — full pipeline: data loading, tuning, evaluation, nested CV, and plots.
* `README.md` — project summary and methodology.

## Limitations & Next Steps

* Iris is small and easy; conclusions about relative model quality do not transfer to harder datasets.
* Natural extensions: repeated CV with a statistical significance test between models, learning curves, and applying the same protocol to a larger real-world dataset.
