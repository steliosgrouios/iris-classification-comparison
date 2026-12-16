import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)

# Set visual style
sns.set_theme(style="whitegrid")
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_iris_dataframe():
    """Load the Iris dataset and return feature matrix X, target y, metadata, and DataFrame."""
    iris = load_iris()
    X = iris.data
    y = iris.target
    df = pd.DataFrame(X, columns=iris.feature_names)
    df["species"] = pd.Categorical.from_codes(y, iris.target_names)
    return X, y, iris.feature_names, iris.target_names, df


def evaluate_model(model, X_train, X_test, y_train, y_test, target_names, model_name, save_cm=False):
    """Fit a classifier, print evaluation metrics, and optionally save a confusion matrix plot."""
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average="macro", zero_division=0
    )

    print(f"\n--- {model_name} ---")
    print(f"Test Accuracy: {acc:.4f} | Macro Precision: {precision:.4f} | Macro Recall: {recall:.4f} | Macro F1: {f1:.4f}")
    print(classification_report(y_test, y_pred, target_names=target_names, zero_division=0))

    cm = confusion_matrix(y_test, y_pred)
    if save_cm:
        plt.figure(figsize=(7, 5))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=target_names,
            yticklabels=target_names,
        )
        plt.title(f"Confusion Matrix — {model_name}")
        plt.xlabel("Predicted Label")
        plt.ylabel("True Label")
        plt.tight_layout()
        safe_name = model_name.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("=", "")
        plt.savefig(os.path.join(OUTPUT_DIR, f"cm_{safe_name}.png"), dpi=150)
        plt.close()

    return {
        "Model": model_name,
        "Test Accuracy": round(acc, 4),
        "Macro Precision": round(precision, 4),
        "Macro Recall": round(recall, 4),
        "Macro F1": round(f1, 4),
    }


def run_knn_experiments(X, y, target_names, test_size=0.25, random_state=20):
    """Evaluate KNN for selected k values and plot accuracy across k = 1..20."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    results = []
    for k in [3, 5, 7, 8]:
        knn = KNeighborsClassifier(n_neighbors=k)
        results.append(
            evaluate_model(knn, X_train, X_test, y_train, y_test, target_names, f"KNN (k={k})")
        )

    k_values = list(range(1, 21))
    accuracies = []
    for k in k_values:
        model = KNeighborsClassifier(n_neighbors=k)
        model.fit(X_train, y_train)
        accuracies.append(accuracy_score(y_test, model.predict(X_test)))

    plt.figure(figsize=(8, 5))
    plt.plot(k_values, accuracies, marker="o", linestyle="-")
    plt.xticks(k_values)
    plt.xlabel("Number of Neighbors (k)")
    plt.ylabel("Accuracy")
    plt.title("KNN Accuracy Across k Values (1 to 20)")
    plt.grid(True, linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "knn_accuracy_k1_20.png"), dpi=150)
    plt.close()

    return results


def run_svm_experiments(X, y, target_names, test_size=0.25, random_state=20):
    """Evaluate SVM with linear, RBF, and polynomial (degree 2 and 3) kernels."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    configs = [
        ("SVM (Linear)", SVC(kernel="linear", random_state=random_state), True),
        ("SVM (RBF)", SVC(kernel="rbf", C=1.0, gamma="scale", random_state=random_state), False),
        ("SVM (Poly deg=2)", SVC(kernel="poly", degree=2, C=1.0, random_state=random_state), False),
        ("SVM (Poly deg=3)", SVC(kernel="poly", degree=3, C=1.0, random_state=random_state), True),
    ]
    return [
        evaluate_model(clf, X_train, X_test, y_train, y_test, target_names, name, save_cm=save_cm)
        for name, clf, save_cm in configs
    ]


def run_logistic_regression_experiments(X, y, target_names, test_size=0.25, random_state=20):
    """Compare standard Logistic Regression with L1 and Elastic Net regularization."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    configs = [
        ("Logistic Regression (Default)", LogisticRegression(max_iter=500, random_state=random_state), False),
        ("Logistic Regression (L1)", LogisticRegression(penalty="l1", solver="liblinear", C=0.5, max_iter=500, random_state=random_state), False),
        ("Logistic Regression (Elastic Net)", LogisticRegression(penalty="elasticnet", solver="saga", l1_ratio=0.5, C=1.0, max_iter=5000, random_state=random_state), True),
    ]
    return [
        evaluate_model(clf, X_train, X_test, y_train, y_test, target_names, name, save_cm=save_cm)
        for name, clf, save_cm in configs
    ]


def run_decision_tree_experiments(X, y, feature_names, target_names, test_size=0.25, random_state=20):
    """Evaluate Decision Trees across criteria and max_depth, saving tree visualization."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    configs = [
        ("Decision Tree (gini, depth=3)", DecisionTreeClassifier(criterion="gini", max_depth=3, random_state=random_state), False),
        ("Decision Tree (entropy, depth=3)", DecisionTreeClassifier(criterion="entropy", max_depth=3, random_state=random_state), False),
        ("Decision Tree (gini, depth=4)", DecisionTreeClassifier(criterion="gini", max_depth=4, random_state=random_state), True),
    ]
    results = []
    for name, clf, save_cm in configs:
        results.append(evaluate_model(clf, X_train, X_test, y_train, y_test, target_names, name, save_cm=save_cm))

    best_tree = DecisionTreeClassifier(criterion="gini", max_depth=3, random_state=random_state).fit(X_train, y_train)
    plt.figure(figsize=(12, 8))
    plot_tree(best_tree, feature_names=feature_names, class_names=target_names, filled=True)
    plt.title("Decision Tree Visualization (Gini, max_depth=3)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "decision_tree.png"), dpi=150)
    plt.close()

    return results


def run_random_forest_experiments(X, y, feature_names, target_names, df, test_size=0.25):
    """Evaluate Random Forest across configurations and save feature importance & scatter plots."""
    results = []
    configs = [
        ("Random Forest (n=100, seed=20)", 100, 20, False),
        ("Random Forest (n=500, seed=20)", 500, 20, False),
        ("Random Forest (n=100, seed=31)", 100, 31, True),
    ]
    last_model = None
    for name, n_est, seed, save_cm in configs:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=seed, stratify=y
        )
        rf = RandomForestClassifier(n_estimators=n_est, random_state=seed)
        results.append(evaluate_model(rf, X_train, X_test, y_train, y_test, target_names, name, save_cm=save_cm))
        last_model = rf

    # Feature importance barplot from the last fitted Random Forest model
    fi_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": last_model.feature_importances_,
    }).sort_values("Importance", ascending=False)

    plt.figure(figsize=(8, 5))
    sns.barplot(data=fi_df, x="Importance", y="Feature", hue="Feature", palette="viridis", legend=False)
    plt.title("Feature Importances (Random Forest)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "rf_feature_importances.png"), dpi=150)
    plt.close()

    # Scatter plot of top two features: petal length vs petal width
    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=df, x=feature_names[2], y=feature_names[3], hue="species", palette="Set1")
    plt.title("Petal Length vs. Petal Width by Species")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "petal_scatter.png"), dpi=150)
    plt.close()

    return results


def run_naive_bayes_experiments(X, y, feature_names, target_names, test_size=0.25):
    """Evaluate Gaussian Naive Bayes across random seeds and save KDE distribution & CM plots."""
    results = []
    for seed in [20, 25, 10]:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=seed, stratify=y
        )
        nb = GaussianNB()
        results.append(
            evaluate_model(nb, X_train, X_test, y_train, y_test, target_names, f"Gaussian NB (seed={seed})", save_cm=(seed == 10))
        )

    # Feature KDE distributions across classes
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

    return results


def print_cross_validation_summary(X, y):
    """Run 5-fold stratified cross-validation across representative baseline models."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models = {
        "KNN (k=7)": KNeighborsClassifier(n_neighbors=7),
        "SVM (RBF)": SVC(kernel="rbf", random_state=42),
        "Logistic Regression": LogisticRegression(max_iter=500, random_state=42),
        "Decision Tree (depth=3)": DecisionTreeClassifier(max_depth=3, random_state=42),
        "Random Forest (n=100)": RandomForestClassifier(n_estimators=100, random_state=42),
        "Gaussian NB": GaussianNB(),
    }
    print("\n=== 5-Fold Stratified Cross-Validation (Accuracy) ===")
    for name, clf in models.items():
        scores = cross_val_score(clf, X, y, cv=cv, scoring="accuracy")
        print(f"{name:25s}: mean = {scores.mean():.4f} (+/- {scores.std():.4f})")


def main():
    X, y, feature_names, target_names, df = load_iris_dataframe()
    print("Dataset loaded successfully. Shape:", X.shape)
    print(df.head())

    all_results = []
    all_results.extend(run_knn_experiments(X, y, target_names))
    all_results.extend(run_svm_experiments(X, y, target_names))
    all_results.extend(run_logistic_regression_experiments(X, y, target_names))
    all_results.extend(run_decision_tree_experiments(X, y, feature_names, target_names))
    all_results.extend(run_random_forest_experiments(X, y, feature_names, target_names, df))
    all_results.extend(run_naive_bayes_experiments(X, y, feature_names, target_names))

    summary_df = pd.DataFrame(all_results)
    print("\n=== Summary Comparison Across All Experiments ===")
    print(summary_df.to_string(index=False))
    summary_df.to_csv(os.path.join(OUTPUT_DIR, "model_comparison_summary.csv"), index=False)

    print_cross_validation_summary(X, y)
    print(f"\nDone. Plots and summary saved in '{OUTPUT_DIR}/'.")


if __name__ == "__main__":
    main()
