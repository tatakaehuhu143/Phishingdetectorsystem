
# ==========================================
# PHISHING WEBSITE DETECTION
# EXPLORATORY DATA ANALYSIS (EDA)
# ==========================================

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ==========================================
# STEP 1: LOAD CLEANED DATASET
# ==========================================

print("===================================")
print(" EXPLORATORY DATA ANALYSIS (EDA)")
print("===================================")

df = pd.read_csv("cleaned_phishing_dataset.csv")

print("\nDataset successfully loaded!")
print("Dataset Shape:", df.shape)

# ==========================================
# STEP 2: CLASS DISTRIBUTION
# ==========================================

print("\n[1] CLASS DISTRIBUTION")

print(df["Result"].value_counts())

# Display class distribution
plt.figure(figsize=(8, 5))

sns.countplot(
    data=df,
    x="Result"
)

plt.title("Phishing vs Legitimate Website Distribution")
plt.xlabel("Website Classification")
plt.ylabel("Number of Records")

plt.xticks(
    ticks=[0, 1],
    labels=["Phishing (-1)", "Legitimate (1)"]
)

plt.tight_layout()
plt.savefig("class_distribution.png")
plt.show()

# ==========================================
# STEP 3: FEATURE CORRELATION
# ==========================================

print("\n[2] FEATURE CORRELATION")

correlation = df.corr()

plt.figure(figsize=(18, 14))

sns.heatmap(
    correlation,
    cmap="coolwarm",
    center=0,
    linewidths=0.1
)

plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("correlation_heatmap.png")
plt.show()

# ==========================================
# STEP 4: FEATURE DISTRIBUTION
# ==========================================

print("\n[3] FEATURE DISTRIBUTION")

selected_features = [
    "having_IP_Address",
    "URL_Length",
    "Shortining_Service",
    "SSLfinal_State",
    "web_traffic",
    "Google_Index"
]

for feature in selected_features:

    plt.figure(figsize=(7, 4))

    sns.countplot(
        data=df,
        x=feature,
        hue="Result"
    )

    plt.title(f"{feature} Distribution")
    plt.xlabel(feature)
    plt.ylabel("Number of Records")

    plt.tight_layout()

    plt.savefig(f"{feature}_distribution.png")

    plt.show()

# ==========================================
# STEP 5: BASIC STATISTICAL SUMMARY
# ==========================================

print("\n[4] STATISTICAL SUMMARY")

print(df.describe())

# ==========================================
# STEP 6: FINAL EDA SUMMARY
# ==========================================

print("\n===================================")
print("          EDA COMPLETED")
print("===================================")

print("Total Records:", len(df))
print("Total Features:", len(df.columns) - 1)

print("\nGenerated Visualizations:")
print("- class_distribution.png")
print("- correlation_heatmap.png")
print("- Feature distribution charts")

print("\nEDA process completed successfully!")
