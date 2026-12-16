# Multi-Class Classification & Model Comparison on the Iris Dataset

An exploratory machine learning and model comparison workflow in Python (`scikit-learn`, `pandas`, `seaborn`, `matplotlib`) evaluating multiple classification algorithms and parameter configurations on the classic Iris dataset.

## Overview

This project compares several supervised classification approaches across different hyperparameter settings and random train/test splits, using evaluation metrics, confusion matrices, feature distributions, and feature importance analysis to inspect model behavior and trade-offs.

## Models & Experiments Included

* **K-Nearest Neighbors (KNN):** Evaluated across different neighborhood sizes (`k = 3, 5, 7, 8`) and a range of `k` values (`1` to `20`) to observe sensitivity to `k` and accuracy trends.
* **Support Vector Machines (SVM):** Tested with linear, RBF, and polynomial (`degree = 2` and `degree = 3`) kernels, accompanied by classification reports and confusion matrices.
* **Logistic Regression:** Compared standard configuration against L1 (Lasso) and Elastic Net regularization.
* **Decision Trees:** Explored combinations of splitting criteria (`gini`, `entropy`) and tree depth (`max_depth`), along with tree structure visualizations.
* **Random Forest:** Evaluated ensemble performance (`n_estimators = 100` and `500`, across different `random_state` values), confusion matrices, scatter plots, and feature importance rankings.
* **Gaussian Naive Bayes:** Tested across different `random_state` splits with feature KDE distribution plots, confusion matrices, and scatter visualizations.

## Key Observations

* **Class Separability & Feature Role:** *Iris-setosa* is cleanly separated from *Iris-versicolor* and *Iris-virginica*, whereas *versicolor* and *virginica* show partial overlap that drives most misclassifications across models. Petal measurements (`petal length` and `petal width`) carry the highest importance compared to sepal measurements.
* **Split & Parameter Sensitivity:** Variations in `random_state` and model parameters (such as `k`, kernel choice, regularization, depth, and ensemble size) affect exact test metrics, highlighting the importance of inspecting per-class precision, recall, F1-score, and confusion matrices rather than relying on a single score.

## Tools & Libraries

* **Language:** Python
* **Data & Visualization:** `pandas`, `numpy`, `matplotlib`, `seaborn`
* **Modeling & Evaluation:** `scikit-learn` (`KNeighborsClassifier`, `SVC`, `LogisticRegression`, `DecisionTreeClassifier`, `RandomForestClassifier`, `GaussianNB`, `classification_report`, `confusion_matrix`, `accuracy_score`)

## Repository Structure

* machine_learning.ipynb` — Google Colab notebook containing data loading, model training, evaluation outputs, and visualizations.
* `README.md` — Project summary and methodology overview.

## Notes

Developed as an academic Machine Learning assignment/project and organized for portfolio presentation. Future improvements include consolidating repeated cells into modular helper functions, adding cross-validation (`StratifiedKFold`), and summarizing all model metrics in a single comparison table.
