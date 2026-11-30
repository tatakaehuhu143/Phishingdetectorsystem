
import pandas as pd

# ==========================================
# PHISHING WEBSITE DETECTION
# DATA CLEANING AND PREPROCESSING
# ==========================================

# STEP 1: LOAD DATASET

df = pd.read_csv("phishing_dataset.csv")

print("===================================")
print("       DATA PREPROCESSING")
print("===================================")

print("\n[1] ORIGINAL DATASET")

print("Total Records:", len(df))
print("Total Columns:", len(df.columns))

# STEP 2: CHECK MISSING VALUES

print("\n[2] MISSING VALUES")

print(df.isnull().sum().sum())

# STEP 3: CHECK DUPLICATE RECORDS

print("\n[3] DUPLICATE RECORDS")

duplicates = df.duplicated().sum()

print("Duplicate Records:", duplicates)

# STEP 4: CHECK CLASS DISTRIBUTION

print("\n[4] CLASS DISTRIBUTION")

print(df["Result"].value_counts())

# STEP 5: CHECK DUPLICATE FEATURES

print("\n[5] DUPLICATE FEATURE COMBINATIONS")

features = df.drop(columns=["Result"])

duplicate_features = features.duplicated().sum()

print("Duplicate Feature Combinations:", duplicate_features)

# STEP 6: CHECK CONFLICTING LABELS

print("\n[6] CONFLICTING LABELS")

label_conflicts = (
    df.groupby(list(features.columns))["Result"]
    .nunique()
    .gt(1)
    .sum()
)

print("Feature Combinations With Conflicting Labels:",
      label_conflicts)

# STEP 7: DATASET SUMMARY

print("\n===================================")
print("       PREPROCESSING SUMMARY")
print("===================================")

print("Total Records:", len(df))
print("Total Features:", len(features.columns))
print("Missing Values:", df.isnull().sum().sum())
print("Duplicate Records:", duplicates)
print("Duplicate Feature Combinations:", duplicate_features)
print("Conflicting Labels:", label_conflicts)

print("\nDataset investigation completed!")
print("===================================")


# ==========================================
# STEP 8: INVESTIGATE CONFLICTING LABELS
# ==========================================

print("\n[8] INVESTIGATING CONFLICTING LABELS")

features = df.drop(columns=["Result"])

# Find feature combinations with different labels
conflicting_groups = (
    df.groupby(list(features.columns))["Result"]
    .filter(lambda x: x.nunique() > 1)
)

# Display the number of conflicting records
print("Total Conflicting Records:", len(conflicting_groups))

# Display examples
conflict_details = (
    df.groupby(list(features.columns))["Result"]
    .agg(["count", "nunique", list])
    .query("nunique > 1")
)

print("\nConflicting Feature Combinations:")
print(conflict_details.head(10))

print("\nTotal Conflicting Combinations:", len(conflict_details))


# ==========================================
# STEP 9: EXPORT CONFLICTING RECORDS
# ==========================================

print("\n[9] EXPORTING CONFLICTING RECORDS")

# Identify feature combinations with multiple labels
conflict_mask = (
    df.groupby(list(features.columns))["Result"]
    .transform("nunique") > 1
)

# Extract all conflicting records
conflicting_records = df[conflict_mask].copy()

# Save conflicting records
conflicting_records.to_csv(
    "conflicting_records.csv",
    index=False
)

print("Conflicting records exported successfully!")
print("Total conflicting records:", len(conflicting_records))

print("\nConflicting Records Preview:")
print(conflicting_records[["Result"]].head(10))


# ==========================================
# STEP 10: ANALYZE CONFLICTING LABELS
# ==========================================

print("\n[10] CONFLICTING LABEL ANALYSIS")

# Group identical features and count each Result label
conflict_analysis = (
    df.groupby(list(features.columns))["Result"]
    .value_counts()
    .unstack(fill_value=0)
)

# Keep only combinations with conflicting labels
conflict_analysis = conflict_analysis[
    (conflict_analysis > 0).sum(axis=1) > 1
]

print("\nConflicting Label Summary:")
print(conflict_analysis.head(10))

print("\nTotal Conflicting Combinations:",
      len(conflict_analysis))

# Count records under each conflicting label
print("\nTotal Records Per Label in Conflicting Groups:")
print(conflict_analysis.sum())
