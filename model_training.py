
# ==========================================
# 30-FEATURE PHISHING WEBSITE DETECTION
# RANDOM FOREST AND SVM
# ==========================================

import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

print("===================================")
print("   30-FEATURE MODEL TRAINING")
print("===================================")

# ==========================================
# STEP 1: LOAD DATASET
# ==========================================

print("\n[1] LOADING DATASET")

df = pd.read_csv("cleaned_phishing_dataset.csv")

X = df.drop(columns=["Result"])
y = df["Result"]

feature_names = X.columns.tolist()

print("Dataset records:", len(df))
print("Total features:", len(feature_names))

if len(feature_names) != 30:
    raise ValueError("Dataset must contain exactly 30 features.")

# ==========================================
# STEP 2: IDENTIFY UNAVAILABLE FEATURES
# ==========================================

print("\n[2] PREPARING MISSING FEATURES")

unavailable_features = [
    "web_traffic",
    "Page_Rank",
    "Google_Index",
    "Links_pointing_to_page",
    "Statistical_report"
]

for feature in unavailable_features:
    if feature not in X.columns:
        raise ValueError(f"Missing dataset column: {feature}")

# Split first to avoid learning imputation
# values from the test set.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Learn replacement values from training data only.
fill_values = X_train.mode().iloc[0]

# In the actual application, these five features
# are unavailable. Simulate that condition in
# both training and testing.
X_train = X_train.copy()
X_test = X_test.copy()

X_train[unavailable_features] = float("nan")
X_test[unavailable_features] = float("nan")

# Use training-set modes to fill missing values.
X_train = X_train.fillna(fill_values)
X_test = X_test.fillna(fill_values)

print("Unavailable features simulated:", len(unavailable_features))
print("Replacement values learned from training data.")

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))

# ==========================================
# STEP 3: RANDOM FOREST
# ==========================================

print("\n[3] TRAINING RANDOM FOREST")

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    class_weight="balanced"
)

rf_model.fit(X_train, y_train)

rf_predictions = rf_model.predict(X_test)

print("Random Forest completed!")

# ==========================================
# STEP 4: SUPPORT VECTOR MACHINE
# ==========================================

print("\n[4] TRAINING SVM")

svm_model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", SVC(
        kernel="rbf",
        C=1.0,
        class_weight="balanced"
    ))
])

svm_model.fit(X_train, y_train)

svm_predictions = svm_model.predict(X_test)

print("SVM completed!")

# ==========================================
# STEP 5: EVALUATION
# ==========================================

def evaluate_model(name, actual, predicted):

    print("\n===================================")
    print(name.upper())
    print("===================================")

    accuracy = accuracy_score(actual, predicted)

    precision = precision_score(
        actual,
        predicted,
        pos_label=-1,
        zero_division=0
    )

    recall = recall_score(
        actual,
        predicted,
        pos_label=-1,
        zero_division=0
    )

    f1 = f1_score(
        actual,
        predicted,
        pos_label=-1,
        zero_division=0
    )

    print(f"Accuracy:  {accuracy * 100:.2f}%")
    print(f"Precision: {precision * 100:.2f}%")
    print(f"Recall:    {recall * 100:.2f}%")
    print(f"F1-Score:  {f1 * 100:.2f}%")

    print("\nClassification Report:")

    print(classification_report(
        actual,
        predicted,
        labels=[1, -1],
        target_names=[
            "Legitimate",
            "Phishing"
        ],
        zero_division=0
    ))

    print("Confusion Matrix:")
    print(confusion_matrix(
        actual,
        predicted,
        labels=[-1, 1]
    ))

    return {
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1
    }


print("\n[5] EVALUATING MODELS")

rf_results = evaluate_model(
    "Random Forest",
    y_test,
    rf_predictions
)

svm_results = evaluate_model(
    "Support Vector Machine",
    y_test,
    svm_predictions
)

# ==========================================
# STEP 6: MODEL COMPARISON
# ==========================================

print("\n===================================")
print("       MODEL COMPARISON")
print("===================================")

comparison = pd.DataFrame(
    [rf_results, svm_results],
    index=["Random Forest", "SVM"]
)

print(comparison.round(4))

# ==========================================
# STEP 7: SAVE MODELS AND IMPUTATION VALUES
# ==========================================

print("\n[6] SAVING 30-FEATURE MODELS")

rf_bundle = {
    "model": rf_model,
    "feature_names": feature_names,
    "fill_values": fill_values.to_dict(),
    "unavailable_features": unavailable_features
}

svm_bundle = {
    "model": svm_model,
    "feature_names": feature_names,
    "fill_values": fill_values.to_dict(),
    "unavailable_features": unavailable_features
}

joblib.dump(
    rf_bundle,
    "random_forest_30_model.pkl"
)

joblib.dump(
    svm_bundle,
    "svm_30_model.pkl"
)

print("Random Forest 30-feature model saved!")
print("SVM 30-feature model saved!")

print("\n===================================")
print("       TRAINING COMPLETED")
print("===================================")
