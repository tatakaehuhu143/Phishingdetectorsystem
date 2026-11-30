
# ==========================================
# FEATURE ABLATION EXPERIMENT
# WITH AND WITHOUT PREFIX_SUFFIX
# ==========================================

import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# Load cleaned dataset
df = pd.read_csv("cleaned_phishing_dataset.csv")

all_features = [
    "having_IP_Address",
    "URL_Length",
    "Shortining_Service",
    "having_At_Symbol",
    "double_slash_redirecting",
    "Prefix_Suffix",
    "HTTPS_token"
]

# Create two feature sets
feature_sets = {
    "WITH Prefix_Suffix": all_features,
    "WITHOUT Prefix_Suffix": [
        feature for feature in all_features
        if feature != "Prefix_Suffix"
    ]
}

y = df["Result"]

# Use the same training and testing records
train_indices, test_indices = train_test_split(
    df.index,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("==========================================")
print("       FEATURE ABLATION EXPERIMENT")
print("==========================================")

for name, features in feature_sets.items():

    X = df[features]

    X_train = X.loc[train_indices]
    X_test = X.loc[test_indices]

    y_train = y.loc[train_indices]
    y_test = y.loc[test_indices]

    model = RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        class_weight="balanced"
    )

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    print("\n", name)
    print("------------------------------------------")

    print("Features:", len(features))

    print("Accuracy: {:.2f}%".format(
        accuracy_score(y_test, predictions) * 100
    ))

    print("Balanced Accuracy: {:.2f}%".format(
        balanced_accuracy_score(y_test, predictions) * 100
    ))

    print("Phishing Precision: {:.2f}%".format(
        precision_score(
            y_test, predictions, pos_label=-1
        ) * 100
    ))

    print("Phishing Recall: {:.2f}%".format(
        recall_score(
            y_test, predictions, pos_label=-1
        ) * 100
    ))

    print("Phishing F1 Score: {:.2f}%".format(
        f1_score(
            y_test, predictions, pos_label=-1
        ) * 100
    ))

    print("\nConfusion Matrix:")
    print(confusion_matrix(
        y_test,
        predictions,
        labels=[-1, 1]
    ))

print("\nEXPERIMENT COMPLETED!")
