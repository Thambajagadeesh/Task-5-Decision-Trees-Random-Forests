import pandas as pd

print("\n========== DATASET EXPLORATION ==========")

df = pd.read_csv("dataset/heart.csv")

print("\nFirst Five Records:")
print(df.head())

print("\nDataset Shape:")
print(df.shape)

print("\nColumn Names:")
print(df.columns.tolist())

print("\nDataset Information:")
df.info()

print("\nStatistical Summary:")
print(df.describe())

print("\nMissing Values:")
print(df.isnull().sum())

print("\nDuplicate Records:")
print(df.duplicated().sum())

print("\nTarget Distribution:")
print(df["target"].value_counts())

print("\nDataset Exploration Completed Successfully!")

print("\n========== DATA PREPROCESSING ==========")

print("Shape Before Cleaning:", df.shape)

duplicate_count = df.duplicated().sum()

df = df.drop_duplicates()

print("\nDuplicates Removed:", duplicate_count)

missing_count = df.isnull().sum().sum()

df = df.dropna()

print("Rows Removed Due to Missing Values:",
      missing_count if missing_count == 0 else
      "Check original missing value summary")

df = df.reset_index(drop=True)

if set(df["target"].unique()) != {0, 1}:
    raise ValueError("Unexpected target values")

print("\nShape After Cleaning:", df.shape)

print("\nRemaining Missing Values:")
print(df.isnull().sum().sum())

print("\nRemaining Duplicate Records:")
print(df.duplicated().sum())

print("\nCleaned Target Distribution:")
print(df["target"].value_counts())

print("\nCleaned Dataset:")
print(df.head())

print("\nData Preprocessing Completed Successfully!")

print("\n========== FEATURE AND TARGET SELECTION ==========")

X = df.drop(columns=["target"])

y = df["target"]

print("\nInput Features:")
print(X.head())

print("\nTarget Variable:")
print(y.head())

print("\nFeature Names:")
print(X.columns.tolist())

print("\nFeature Shape:", X.shape)

print("Target Shape:", y.shape)

print("Number of Features:", X.shape[1])

print("\nTarget Class Distribution:")
print(y.value_counts())

print("\nFeature and Target Selection Completed Successfully!")

from sklearn.model_selection import train_test_split

print("\n========== TRAIN-TEST SPLIT ==========")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Feature Shape:", X_train.shape)
print("Testing Feature Shape:", X_test.shape)

print("\nTraining Target Shape:", y_train.shape)
print("Testing Target Shape:", y_test.shape)

print("\nTraining Class Distribution:")
print(y_train.value_counts())

print("\nTesting Class Distribution:")
print(y_test.value_counts())

print("\nTrain-Test Split Completed Successfully!")

from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

print("\n========== DECISION TREE TRAINING ==========")

dt_model = DecisionTreeClassifier(
    criterion="gini",
    random_state=42
)

dt_model.fit(X_train, y_train)

dt_train_pred = dt_model.predict(X_train)

dt_test_pred = dt_model.predict(X_test)

dt_train_accuracy = accuracy_score(
    y_train, dt_train_pred
)

dt_test_accuracy = accuracy_score(
    y_test, dt_test_pred
)

print("\nDecision Tree Training Accuracy:",
      round(dt_train_accuracy * 100, 2), "%")

print("Decision Tree Testing Accuracy:",
      round(dt_test_accuracy * 100, 2), "%")

print("\nTree Depth:", dt_model.get_depth())

print("Number of Leaves:", dt_model.get_n_leaves())

print("Total Nodes:", dt_model.tree_.node_count)

print("\nDecision Tree Training Completed Successfully!")

import graphviz
import matplotlib.pyplot as plt
from sklearn.tree import export_graphviz, plot_tree

print("\n========== DECISION TREE VISUALIZATION ==========")

dot_data = export_graphviz(
    dt_model,
    out_file=None,
    feature_names=X.columns.tolist(),
    class_names=["No Heart Disease", "Heart Disease"],
    filled=True,
    rounded=True,
    special_characters=True
)

graph = graphviz.Source(dot_data)

graph.render(
    "visualizations/decision_tree",
    format="png",
    cleanup=True
)

graph.render(
    "visualizations/decision_tree",
    format="pdf",
    cleanup=True
)

plt.figure(figsize=(22, 12))

plot_tree(
    dt_model,
    feature_names=X.columns.tolist(),
    class_names=["No Heart Disease", "Heart Disease"],
    filled=True,
    rounded=True,
    max_depth=3,
    fontsize=10
)

plt.title("Decision Tree Classifier - First Three Levels")
plt.tight_layout()

plt.savefig(
    "visualizations/decision_tree_overview.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nDecision Tree Visualization Completed Successfully!")

import pandas as pd
import matplotlib.pyplot as plt

print("\n========== OVERFITTING ANALYSIS ==========")

accuracy_gap = dt_train_accuracy - dt_test_accuracy

print("\nTraining Accuracy:",
      round(dt_train_accuracy * 100, 2), "%")

print("Testing Accuracy:",
      round(dt_test_accuracy * 100, 2), "%")

print("Accuracy Gap:",
      round(accuracy_gap * 100, 2),
      "percentage points")

if accuracy_gap > 0.10:
    print("\nObservation: Possible overfitting detected.")

else:
    print("\nObservation: No large accuracy gap detected.")

overfitting_results = pd.DataFrame({
    "Metric": [
        "Training Accuracy",
        "Testing Accuracy",
        "Accuracy Gap"
    ],
    "Score": [
        dt_train_accuracy,
        dt_test_accuracy,
        accuracy_gap
    ]
})

overfitting_results.to_csv(
    "results/overfitting_analysis.csv",
    index=False
)

plt.figure(figsize=(8, 6))

bars = plt.bar(
    ["Training Accuracy", "Testing Accuracy"],
    [dt_train_accuracy * 100, dt_test_accuracy * 100],
    color=["royalblue", "darkorange"]
)

for bar in bars:
    height = bar.get_height()

    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height + 1,
        f"{height:.2f}%",
        ha="center"
    )

plt.ylabel("Accuracy (%)")
plt.title("Decision Tree - Overfitting Analysis")
plt.ylim(0, 110)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    "visualizations/overfitting_analysis.png",
    dpi=300
)

plt.close()

print("\nOverfitting Analysis Completed Successfully!")

from sklearn.model_selection import (
    cross_val_score,
    StratifiedKFold
)

print("\n========== TREE DEPTH OPTIMIZATION ==========")

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

depth_results = []

for depth in range(1, 16):

    model = DecisionTreeClassifier(
        criterion="gini",
        max_depth=depth,
        random_state=42
    )

    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=cv,
        scoring="accuracy"
    )

    model.fit(X_train, y_train)

    depth_results.append({
        "Max Depth": depth,
        "Training Accuracy": model.score(X_train, y_train),
        "CV Accuracy": scores.mean(),
        "CV Standard Deviation": scores.std()
    })

depth_df = pd.DataFrame(depth_results)

print("\nDepth Optimization Results:")
print(depth_df.to_string(index=False))

best_row = depth_df.loc[
    depth_df["CV Accuracy"].idxmax()
]

best_depth = int(best_row["Max Depth"])

print("\nBest Tree Depth:", best_depth)

optimized_dt_model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=best_depth,
    random_state=42
)

optimized_dt_model.fit(X_train, y_train)

optimized_dt_pred = optimized_dt_model.predict(X_test)

optimized_dt_accuracy = accuracy_score(
    y_test, optimized_dt_pred
)

print("\nOriginal Decision Tree Accuracy:",
      round(dt_test_accuracy * 100, 2), "%")

print("Optimized Decision Tree Accuracy:",
      round(optimized_dt_accuracy * 100, 2), "%")

depth_df.to_csv(
    "results/tree_depth_optimization.csv",
    index=False
)

plt.figure(figsize=(10, 6))

plt.plot(
    depth_df["Max Depth"],
    depth_df["Training Accuracy"],
    marker="o",
    label="Training Accuracy"
)

plt.plot(
    depth_df["Max Depth"],
    depth_df["CV Accuracy"],
    marker="s",
    label="Cross-Validation Accuracy"
)

plt.axvline(
    x=best_depth,
    color="red",
    linestyle="--",
    label=f"Best Depth = {best_depth}"
)

plt.xlabel("Maximum Tree Depth")
plt.ylabel("Accuracy")
plt.title("Decision Tree - Depth Optimization")
plt.xticks(range(1, 16))
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "visualizations/tree_depth_optimization.png",
    dpi=300
)

plt.close()

print("\nTree Depth Optimization Completed Successfully!")

from sklearn.ensemble import RandomForestClassifier

print("\n========== RANDOM FOREST TRAINING ==========")

rf_model = RandomForestClassifier(
    n_estimators=100,
    criterion="gini",
    random_state=42,
    bootstrap=True,
    max_features="sqrt",
    n_jobs=-1
)

rf_model.fit(X_train, y_train)

rf_train_pred = rf_model.predict(X_train)

rf_test_pred = rf_model.predict(X_test)

rf_train_accuracy = accuracy_score(
    y_train, rf_train_pred
)

rf_test_accuracy = accuracy_score(
    y_test, rf_test_pred
)

print("\nRandom Forest Training Accuracy:",
      round(rf_train_accuracy * 100, 2), "%")

print("Random Forest Testing Accuracy:",
      round(rf_test_accuracy * 100, 2), "%")

print("\nNumber of Trees:", len(rf_model.estimators_))

print("Number of Input Features:", rf_model.n_features_in_)

print("Accuracy Gap:",
      round((rf_train_accuracy - rf_test_accuracy) * 100, 2),
      "percentage points")

print("\nRandom Forest Training Completed Successfully!")

import seaborn as sns

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_auc_score
)

print("\n========== MODEL PERFORMANCE COMPARISON ==========")

models = {
    "Decision Tree": dt_model,
    "Optimized Decision Tree": optimized_dt_model,
    "Random Forest": rf_model
}

model_results = []

for name, model in models.items():

    predictions = model.predict(X_test)

    probabilities = model.predict_proba(X_test)[:, 1]

    model_results.append({
        "Model": name,
        "Training Accuracy": model.score(X_train, y_train),
        "Testing Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1-Score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_test, probabilities)
    })

    print(f"\n{name} Classification Report:")

    print(classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=["No Heart Disease", "Heart Disease"],
        zero_division=0
    ))

    cm = confusion_matrix(
        y_test, predictions, labels=[0, 1]
    )

    plt.figure(figsize=(7, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Disease", "Disease"],
        yticklabels=["No Disease", "Disease"]
    )

    plt.title(f"{name} - Confusion Matrix")
    plt.xlabel("Predicted Class")
    plt.ylabel("Actual Class")
    plt.tight_layout()

    filename = name.lower().replace(" ", "_")

    plt.savefig(
        f"visualizations/{filename}_confusion_matrix.png",
        dpi=300
    )

    plt.close()

comparison_df = pd.DataFrame(model_results)

print("\nFinal Model Comparison:")
print(comparison_df.to_string(index=False))

comparison_df.to_csv(
    "results/model_comparison.csv",
    index=False
)

comparison_df.set_index("Model")[
    ["Testing Accuracy", "Precision", "Recall",
     "F1-Score", "ROC-AUC"]
].plot(
    kind="bar",
    figsize=(12, 7)
)

plt.title("Decision Tree vs Random Forest - Model Comparison")
plt.ylabel("Performance Score")
plt.xlabel("Model")
plt.ylim(0, 1.1)
plt.xticks(rotation=0)
plt.legend(loc="lower right")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    "visualizations/model_comparison.png",
    dpi=300
)

plt.close()

print("\nModel Performance Comparison Completed Successfully!")

print("\n========== FEATURE IMPORTANCE ANALYSIS ==========")

feature_importance_df = pd.DataFrame({
    "Feature": X.columns,
    "Decision Tree": dt_model.feature_importances_,
    "Optimized Decision Tree":
        optimized_dt_model.feature_importances_,
    "Random Forest": rf_model.feature_importances_
})

feature_importance_df = feature_importance_df.sort_values(
    by="Random Forest",
    ascending=False
)

print("\nFeature Importance Comparison:")
print(feature_importance_df.to_string(index=False))

print("\nTop 5 Random Forest Features:")

print(
    feature_importance_df[
        ["Feature", "Random Forest"]
    ].head(5).to_string(index=False)
)

feature_importance_df.to_csv(
    "results/feature_importance.csv",
    index=False
)

for name, model in models.items():

    importance = pd.Series(
        model.feature_importances_,
        index=X.columns
    ).sort_values()

    plt.figure(figsize=(10, 7))

    importance.plot(
        kind="barh",
        color="steelblue"
    )

    plt.title(f"{name} - Feature Importance")
    plt.xlabel("Importance Score")
    plt.ylabel("Features")
    plt.grid(axis="x", alpha=0.3)
    plt.tight_layout()

    filename = name.lower().replace(" ", "_")

    plt.savefig(
        f"visualizations/{filename}_feature_importance.png",
        dpi=300
    )

    plt.close()

feature_importance_df.set_index("Feature").plot(
    kind="barh",
    figsize=(12, 9)
)

plt.title("Feature Importance - Model Comparison")
plt.xlabel("Importance Score")
plt.ylabel("Features")
plt.gca().invert_yaxis()
plt.legend()
plt.grid(axis="x", alpha=0.3)
plt.tight_layout()

plt.savefig(
    "visualizations/feature_importance_comparison.png",
    dpi=300
)

plt.close()

print("\nFeature Importance Analysis Completed Successfully!")

from sklearn.model_selection import GridSearchCV

print("\n========== CROSS-VALIDATION ==========")

outer_cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

inner_cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

tuned_tree = GridSearchCV(
    DecisionTreeClassifier(
        criterion="gini",
        random_state=42
    ),
    param_grid={"max_depth": list(range(1, 16))},
    cv=inner_cv,
    scoring="accuracy"
)

cv_models = {
    "Decision Tree": dt_model,
    "Optimized Decision Tree": tuned_tree,
    "Random Forest": rf_model
}

cv_results = []

for name, model in cv_models.items():

    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=outer_cv,
        scoring="accuracy"
    )

    print(f"\n{name}")

    print("Fold Accuracy Scores:", scores)

    print("Mean Accuracy:",
          round(scores.mean() * 100, 2), "%")

    print("Standard Deviation:",
          round(scores.std() * 100, 2), "%")

    cv_results.append({
        "Model": name,
        "Fold 1": scores[0],
        "Fold 2": scores[1],
        "Fold 3": scores[2],
        "Fold 4": scores[3],
        "Fold 5": scores[4],
        "Mean Accuracy": scores.mean(),
        "Standard Deviation": scores.std()
    })

cv_df = pd.DataFrame(cv_results)

cv_df.to_csv(
    "results/cross_validation_results.csv",
    index=False
)

plt.figure(figsize=(10, 6))

plt.bar(
    cv_df["Model"],
    cv_df["Mean Accuracy"],
    yerr=cv_df["Standard Deviation"],
    capsize=7,
    color=["royalblue", "orange", "seagreen"]
)

plt.title("5-Fold Cross-Validation Comparison")
plt.ylabel("Mean Accuracy")
plt.ylim(0, 1.1)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    "visualizations/cross_validation_comparison.png",
    dpi=300
)

plt.close()

print("\nCross-Validation Completed Successfully!")

print("\n========== PROJECT EXECUTION COMPLETED ==========")

from sklearn.model_selection import GridSearchCV

print("\n========== CROSS-VALIDATION ==========")

outer_cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

inner_cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

tuned_tree = GridSearchCV(
    DecisionTreeClassifier(
        criterion="gini",
        random_state=42
    ),
    param_grid={"max_depth": list(range(1, 16))},
    cv=inner_cv,
    scoring="accuracy"
)

cv_models = {
    "Decision Tree": dt_model,
    "Optimized Decision Tree": tuned_tree,
    "Random Forest": rf_model
}

cv_results = []

for name, model in cv_models.items():

    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=outer_cv,
        scoring="accuracy"
    )

    print(f"\n{name}")

    print("Fold Accuracy Scores:", scores)

    print("Mean Accuracy:",
          round(scores.mean() * 100, 2), "%")

    print("Standard Deviation:",
          round(scores.std() * 100, 2), "%")

    cv_results.append({
        "Model": name,
        "Fold 1": scores[0],
        "Fold 2": scores[1],
        "Fold 3": scores[2],
        "Fold 4": scores[3],
        "Fold 5": scores[4],
        "Mean Accuracy": scores.mean(),
        "Standard Deviation": scores.std()
    })

cv_df = pd.DataFrame(cv_results)

cv_df.to_csv(
    "results/cross_validation_results.csv",
    index=False
)

plt.figure(figsize=(10, 6))

plt.bar(
    cv_df["Model"],
    cv_df["Mean Accuracy"],
    yerr=cv_df["Standard Deviation"],
    capsize=7,
    color=["royalblue", "orange", "seagreen"]
)

plt.title("5-Fold Cross-Validation Comparison")
plt.ylabel("Mean Accuracy")
plt.ylim(0, 1.1)
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()

plt.savefig(
    "visualizations/cross_validation_comparison.png",
    dpi=300
)

plt.close()

print("\nCross-Validation Completed Successfully!")

print("\n========== PROJECT EXECUTION COMPLETED ==========")