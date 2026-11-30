
import joblib
import pandas as pd

print("===================================")
print("   CHECKING 30-FEATURE MODEL")
print("===================================")

# Load the original 30-feature model
model = joblib.load("random_forest_model.pkl")

# Load the cleaned dataset
df = pd.read_csv("cleaned_phishing_dataset.csv")

features = df.drop(columns=["Result"]).columns.tolist()

print("\nDataset feature count:", len(features))
print("Model feature count:", model.n_features_in_)

print("\nFeature names:")

for number, feature in enumerate(features, start=1):
    print(f"{number}. {feature}")

if model.n_features_in_ == 30:
    print("\nSUCCESS: Original 30-feature model found!")
else:
    print("\nWARNING: This model does not have 30 features.")
