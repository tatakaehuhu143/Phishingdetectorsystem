
# ==========================================
# ORIGINAL VS CLEANED DATASET COMPARISON
# ==========================================

import pandas as pd

# Load both datasets
original = pd.read_csv("phishing_dataset.csv")
cleaned = pd.read_csv("cleaned_phishing_dataset.csv")

features = [
    "having_IP_Address",
    "URL_Length",
    "Shortining_Service",
    "having_At_Symbol",
    "double_slash_redirecting",
    "Prefix_Suffix",
    "HTTPS_token"
]

datasets = {
    "ORIGINAL DATASET": original,
    "CLEANED DATASET": cleaned
}

for dataset_name, df in datasets.items():

    print("\n==========================================")
    print(dataset_name)
    print("==========================================")

    print("Total records:", len(df))

    for feature in features:

        print(f"\nFEATURE: {feature}")

        result = pd.crosstab(
            df[feature],
            df["Result"]
        )

        print(result)

        percentage = pd.crosstab(
            df[feature],
            df["Result"],
            normalize="index"
        ) * 100

        print("\nPercentage distribution:")
        print(percentage.round(2))

print("\nDATASET COMPARISON COMPLETED!")
