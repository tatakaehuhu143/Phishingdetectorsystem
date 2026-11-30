
# ==========================================
# 30-FEATURE GROUP CROSS-VALIDATION
# ==========================================

import pandas as pd
import numpy as np

from sklearn.model_selection import GroupKFold
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

print("==========================================")
print("  30-FEATURE GROUP CROSS-VALIDATION")
print("==========================================")

# Load dataset
df = pd.read_csv("cleaned_phishing_dataset.csv")

X = df.drop(columns=["Result"])
y = df["Result"]

unavailable_features = [
    "web_traffic",
    "Page_Rank",
    "Google_Index",
    "Links_pointing_to_page",
    "Statistical_report"
]

# Identify identical feature combinations
groups = pd.util.hash_pandas_object(
    X,
    index=False
)

print("\nTotal records:", len(X))
print("Unique feature combinations:", groups.nunique())

# Five-fold group validation
group_kfold = GroupKFold(n_splits=5)

all_actual = []
all_predictions = []

for fold, (train_index, test_index) in enumerate(
    group_kfold.split(X, y, groups),
    start=1
):

    print(f"\nFOLD {fold}")
    print("------------------------------------------")

    X_train = X.iloc[train_index].copy()
    X_test = X.iloc[test_index].copy()

    y_train = y.iloc[train_index]
    y_test = y.iloc[test_index]

    train_groups = set(groups.iloc[train_index])
    test_groups = set(groups.iloc[test_index])

    shared_groups = train_groups.intersection(test_groups)

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))
    print("Shared combinations:", len(shared_groups))

    # Learn replacement values from training data
    fill_values = X_train.mode().iloc[0]

    # Simulate unavailable live features
    X_train[unavailable_features] = np.nan
    X_test[unavailable_features] = np.nan

    # Apply training-set replacement values
    X_train = X_train.fillna(fill_values)
    X_test = X_test.fillna(fill_values)

    # Train Random Forest
    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced"
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    all_actual.extend(y_test.tolist())
    all_predictions.extend(predictions.tolist())

    print("Fold accuracy:",
          f"{accuracy_score(y_test, predictions) * 100:.2f}%")

    print("Fold balanced accuracy:",
          f"{balanced_accuracy_score(y_test, predictions) * 100:.2f}%")

# Overall evaluation
print("\n==========================================")
print("       OVERALL VALIDATION RESULTS")
print("==========================================")

accuracy = accuracy_score(all_actual, all_predictions)

balanced = balanced_accuracy_score(
    all_actual,
    all_predictions
)

precision = precision_score(
    all_actual,
    all_predictions,
    pos_label=-1,
    zero_division=0
)

recall = recall_score(
    all_actual,
    all_predictions,
    pos_label=-1,
    zero_division=0
)

f1 = f1_score(
    all_actual,
    all_predictions,
    pos_label=-1,
    zero_division=0
)

print(f"Accuracy: {accuracy * 100:.2f}%")
print(f"Balanced Accuracy: {balanced * 100:.2f}%")
print(f"Phishing Precision: {precision * 100:.2f}%")
print(f"Phishing Recall: {recall * 100:.2f}%")
print(f"Phishing F1 Score: {f1 * 100:.2f}%")

print("\nConfusion Matrix:")
print(confusion_matrix(
    all_actual,
    all_predictions,
    labels=[-1, 1]
))

print("\nGROUP VALIDATION COMPLETED!")
