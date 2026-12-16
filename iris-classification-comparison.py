"""Comparison of classifiers on the Iris dataset.

Methodology:
  1. A single stratified train/test split is shared by all models (same data, fair comparison).
  2. Every model is a Pipeline (with StandardScaler where needed), so there is no data leakage.
  3. Hyperparameters are selected with GridSearchCV on the training set ONLY.
  4. The test set is used once, for the final evaluation.
  5. For a more reliable comparison, nested cross-validation is also computed on the full dataset.
"""
import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, plot_tree

OUTPUT_DIR = "outputs"
SEED = 42
TEST_SIZE = 0.25


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
def load_iris_dataframe():
    """Load Iris and return X, y, feature names, class names, and a DataFrame."""
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df["species"] = pd.Categorical.from_codes(iris.target, iris.target_names)
    return iris.data, iris.target, list(iris.feature_names), list(iris.target_names), df


# ---------------------------------------------------------------------------
# Model definitions: (pipeline, hyperparameter grid)
# ---------------------------------------------------------------------------
def build_models():
    scaler = ("scaler", StandardScaler())
    return {
        "KNN": (
            Pipeline([scaler, ("clf", KNeighborsClassifier())]),
            {"clf__n_neighbors": list(range(1, 21))},
        ),
        "SVM": (
            Pipeline([scaler, ("clf", SVC(random_state=SEED))]),
            [
                {"clf__kernel": ["linear", "rbf"], "clf__C": [0.1, 1, 10]},
                {"clf__kernel": ["poly"], "clf__degree": [2, 3], "clf__C": [0.1, 1, 10]},
            ],
        ),
        "Logistic Regression": (
            Pipeline([
                scaler,
                ("clf", LogisticRegression(solver="saga", max_iter=5000, random_state=SEED)),
            ]),
            # l1_ratio=0 -> L2, 1 -> L1, values in between -> Elastic Net
            {"clf__C": [0.1, 1, 10], "clf__l1_ratio": [0, 0.5, 1]},
        ),
        "Decision Tree": (
            Pipeline([("clf", DecisionTreeClassifier(random_state=SEED))]),
            {"clf__criterion": ["gini", "entropy"], "clf__max_depth": [2, 3, 4, 5]},
        ),
        "Random Forest": (
            Pipeline([("clf", RandomForestClassifier(random_state=SEED))]),
            {"clf__n_estimators": [100, 300], "clf__max_depth": [None, 3, 5]},
        ),
        "Gaussian NB": (
            Pipeline([scaler, ("clf", GaussianNB())]),
            {"clf__var_smoothing": [1e-9, 1e-8, 1e-7]},
        ),
    }


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
def evaluate_on_test(name, estimator, X_test, y_test, target_names):
    """Final evaluation on the test set, plus saving the confusion matrix."""
    y_pred = estimator.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="macro", zero_division=0
    )

    print(f"\n--- {name} ---")
    print(f"Test Accuracy: {acc:.4f} | Macro Precision: {prec:.4f} | "
          f"Macro Recall: {rec:.4f} | Macro F1: {f1:.4f}")
    print(classification_report(y_test, y_pred, target_names=target_names, zero_division=0))

    save_confusion_matrix(name, y_test, y_pred, target_names)
    return {
        "Test Accuracy": round(acc, 4),
        "Macro Precision": round(prec, 4),
        "Macro Recall": round(rec, 4),
        "Macro F1": round(f1, 4),
    }


def save_confusion_matrix(name, y_true, y_pred, target_names):
    """Plot and save a confusion matrix heatmap for one model."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(6, 4.5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=target_names, yticklabels=target_names)
    plt.title(f"Confusion Matrix — {name}")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    safe = name.lower().replace(" ", "_")
    plt.savefig(os.path.join(OUTPUT_DIR, f"cm_{safe}.png"), dpi=150)
    plt.close()


def nested_cv_score(pipe, grid, X, y):
    """Nested CV: the inner loop selects parameters, the outer loop evaluates."""
    inner = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED + 1)
    search = GridSearchCV(pipe, grid, cv=inner, scoring="accuracy", n_jobs=-1)
    scores = cross_val_score(search, X, y, cv=outer, scoring="accuracy")
    return scores.mean(), scores.std()


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------
def plot_knn_cv_curve(grid_search):
    """Cross-validated accuracy (not test accuracy) for k = 1..20."""
    res = grid_search.cv_results_
    ks = [p["clf__n_neighbors"] for p in res["params"]]
    plt.figure(figsize=(8, 5))
    plt.errorbar(ks, res["mean_test_score"], yerr=res["std_test_score"],
                 marker="o", capsize=3)
    plt.xticks(ks)
    plt.xlabel("Number of Neighbors (k)")
    plt.ylabel("CV Accuracy (training set)")
    plt.title("KNN Cross-Validated Accuracy Across k")
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "knn_cv_accuracy.png"), dpi=150)
    plt.close()


def plot_decision_tree(best_pipe, feature_names, target_names):
    """Visualize the best decision tree found by the grid search."""
    plt.figure(figsize=(14, 8))
    plot_tree(best_pipe.named_steps["clf"], feature_names=feature_names,
              class_names=target_names, filled=True)
    plt.title("Decision Tree (best model from grid search)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "decision_tree.png"), dpi=150)
    plt.close()


def plot_rf_importances(best_pipe, feature_names):
    """Plot Random Forest feature importances and return the two most important features."""
    rf = best_pipe.named_steps["clf"]
    fi = pd.DataFrame({"Feature": feature_names, "Importance": rf.feature_importances_})
    fi = fi.sort_values("Importance", ascending=False)
    plt.figure(figsize=(8, 5))
    sns.barplot(data=fi, x="Importance", y="Feature", hue="Feature",
                palette="viridis", legend=False)
    plt.title("Feature Importances (Random Forest)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "rf_feature_importances.png"), dpi=150)
    plt.close()
    return fi.iloc[:2]["Feature"].tolist()  # the two most important features


def plot_top_features_scatter(df, top_features):
    """Scatter plot of the two most important features, colored by species."""
    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=df, x=top_features[0], y=top_features[1],
                    hue="species", palette="Set1")
    plt.title(f"{top_features[0]} vs. {top_features[1]} (top RF features)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "top_features_scatter.png"), dpi=150)
    plt.close()


def plot_kde_distributions(X, y, feature_names, target_names):
    """Plot per-class KDE distributions for each feature."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    for i, feature in enumerate(feature_names):
        ax = axes[i // 2, i % 2]
        for j, cls_name in enumerate(target_names):
            sns.kdeplot(X[y == j, i], label=cls_name, ax=ax, fill=True)
        ax.set_title(f"KDE Distribution: {feature}")
        ax.set_xlabel(feature)
        ax.set_ylabel("Density")
        ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "kde_distributions.png"), dpi=150)
    plt.close()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    sns.set_theme(style="whitegrid")
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    X, y, feature_names, target_names, df = load_iris_dataframe()
    print("Dataset loaded successfully. Shape:", X.shape)
    print(df.head())

    # A single split shared by all models
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=SEED, stratify=y
    )

    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []
    fitted = {}

    for name, (pipe, grid) in build_models().items():
        # Hyperparameters are selected with CV on the training set only
        search = GridSearchCV(pipe, grid, cv=inner_cv, scoring="accuracy", n_jobs=-1)
        search.fit(X_train, y_train)
        fitted[name] = search

        print(f"\n=== {name} ===")
        print(f"Best params: {search.best_params_}")
        print(f"Best CV accuracy (train): {search.best_score_:.4f}")

        test_metrics = evaluate_on_test(name, search.best_estimator_, X_test, y_test, target_names)
        nested_mean, nested_std = nested_cv_score(pipe, grid, X, y)

        rows.append({
            "Model": name,
            "Best Params": str(search.best_params_),
            **test_metrics,
            "Nested CV Mean": round(nested_mean, 4),
            "Nested CV Std": round(nested_std, 4),
        })

    summary = pd.DataFrame(rows).sort_values("Nested CV Mean", ascending=False)
    print("\n=== Summary (sorted by nested CV accuracy) ===")
    print(summary.drop(columns="Best Params").to_string(index=False))
    summary.to_csv(os.path.join(OUTPUT_DIR, "model_comparison_summary.csv"), index=False)

    # Plots
    plot_knn_cv_curve(fitted["KNN"])
    plot_decision_tree(fitted["Decision Tree"].best_estimator_, feature_names, target_names)
    top_features = plot_rf_importances(fitted["Random Forest"].best_estimator_, feature_names)
    plot_top_features_scatter(df, top_features)
    plot_kde_distributions(X, y, feature_names, target_names)

    print(f"\nDone. Plots and summary saved in '{OUTPUT_DIR}/'.")


if __name__ == "__main__":
    main()
