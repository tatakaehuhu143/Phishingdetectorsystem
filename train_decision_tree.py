import pandas as pd
import joblib
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from feature_extraction_30 import FEATURE_NAMES

df = pd.read_csv("phishing.csv")

def norm_key(name):
    return (
        name.lower()
        .replace("registeration", "registration")
        .replace("widnow", "window")
    )

csv_norm_map = {norm_key(col): col for col in df.columns}
rename_map = {}

for feat in FEATURE_NAMES:
    matched_col = csv_norm_map.get(norm_key(feat))
    if matched_col is None:
        raise ValueError(f"Missing column in CSV for feature: {feat}")
    rename_map[matched_col] = feat

df_renamed = df.rename(columns=rename_map)

target_col = "result" if "result" in df_renamed.columns else "Result"
X = df_renamed[FEATURE_NAMES]
y = df_renamed[target_col]

rf_bundle = joblib.load("random_forest_30_model.pkl")
fill_values = rf_bundle.get("fill_values") or X.mean().to_dict()
unavailable_features = rf_bundle.get("unavailable_features", [])

X_filled = X.fillna(fill_values).astype(float)

X_train, X_test, y_train, y_test = train_test_split(
    X_filled, y, test_size=0.2, random_state=42, stratify=y
)

dt_model = DecisionTreeClassifier(max_depth=10, random_state=42)
dt_model.fit(X_train, y_train)

preds = dt_model.predict(X_test)
print(f"Decision Tree Test Accuracy: {accuracy_score(y_test, preds):.4f}")

dt_bundle = {
    "model": dt_model,
    "feature_names": FEATURE_NAMES,
    "fill_values": fill_values,
    "unavailable_features": unavailable_features
}

joblib.dump(dt_bundle, "decision_tree_30_model.pkl")
print("Saved decision_tree_30_model.pkl successfully!")