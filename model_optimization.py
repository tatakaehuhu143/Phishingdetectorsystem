
# ==========================================
# RANDOM FOREST MODEL OPTIMIZATION
# ==========================================

import pandas as pd
import joblib

from sklearn.model_selection import (
    train_test_split,
    GridSearchCV,
    StratifiedKFold
)

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
    classification_report
)

print("==========================================")
print("     RANDOM FOREST OPTIMIZATION")
print("==========================================")

# 1. Load dataset
df = pd.read_csv("cleaned_phishing_dataset.csv")

features = [
    "having_IP_Address",
    "URL_Length",
    "Shortining_Service",
    "having_At_Symbol",
    "double_slash_redirecting",
    "Prefix_Suffix",
    "HTTPS_token"
]

X = df[features]
y = df["Result"]

# 2. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 3. Define model
rf = RandomForestClassifier(random_state=42)

# 4. Parameters to test
parameters = {
    "n_estimators": [100, 200, 300],
    "max_depth": [None, 5, 10, 15],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "class_weight": [None, "balanced"]
}

# 5. Cross-validation
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

# 6. Search for best settings
print("\nSearching for the best parameters...")

grid = GridSearchCV(
    estimator=rf,
    param_grid=parameters,
    scoring="balanced_accuracy",
    cv=cv,
    n_jobs=-1,
    verbose=1
)

grid.fit(X_train, y_train)

# 7. Get best model
best_model = grid.best_estimator_

print("\nBest Parameters:")
print(grid.best_params_)

print("\nBest Cross-Validation Balanced Accuracy:")
print(f"{grid.best_score_ * 100:.2f}%")

# 8. Test optimized model
predictions = best_model.predict(X_test)

print("\n==========================================")
print("       OPTIMIZED MODEL RESULTS")
print("==========================================")

print("Accuracy: {:.2f}%".format(
    accuracy_score(y_test, predictions) * 100
))

print("Balanced Accuracy: {:.2f}%".format(
    balanced_accuracy_score(y_test, predictions) * 100
))

print("Phishing Precision: {:.2f}%".format(
    precision_score(y_test, predictions, pos_label=-1) * 100
))

print("Phishing Recall: {:.2f}%".format(
    recall_score(y_test, predictions, pos_label=-1) * 100
))

print("Phishing F1 Score: {:.2f}%".format(
    f1_score(y_test, predictions, pos_label=-1) * 100
))

print("\nClassification Report:")
print(classification_report(
    y_test,
    predictions,
    labels=[-1, 1],
    target_names=["Phishing", "Legitimate"]
))

print("\nConfusion Matrix:")
print(confusion_matrix(
    y_test,
    predictions,
    labels=[-1, 1]
))

# 9. Save optimized model separately
joblib.dump(
    best_model,
    "optimized_url_random_forest_model.pkl"
)

print("\nOptimized model saved!")
print("File: optimized_url_random_forest_model.pkl")

print("\nOPTIMIZATION COMPLETED!")
