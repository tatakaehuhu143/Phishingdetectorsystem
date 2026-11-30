
import pandas as pd

# ==========================================
# PHISHING WEBSITE DETECTION
# DATA CLEANING
# ==========================================

print("===================================")
print("       DATA CLEANING PROCESS")
print("===================================")

# STEP 1: LOAD ORIGINAL DATASET

df = pd.read_csv("phishing_dataset.csv")

print("\n[1] ORIGINAL DATASET")
print("Total Records:", len(df))

# STEP 2: CHECK MISSING VALUES

print("\n[2] CHECK MISSING VALUES")

print("Missing Values:", df.isnull().sum().sum())

# STEP 3: REMOVE CONFLICTING FEATURE GROUPS

print("\n[3] REMOVING CONFLICTING LABELS")

features = df.drop(columns=["Result"])

# Identify feature combinations with multiple labels
conflict_mask = (
    df.groupby(list(features.columns))["Result"]
    .transform("nunique") > 1
)

# Count conflicting records
conflicting_count = conflict_mask.sum()

# Keep only records without conflicting labels
df_cleaned = df.loc[~conflict_mask].copy()

print("Conflicting Records Removed:", conflicting_count)
print("Remaining Records:", len(df_cleaned))

# STEP 4: REMOVE EXACT DUPLICATES

print("\n[4] REMOVING EXACT DUPLICATES")

duplicates = df_cleaned.duplicated().sum()

print("Duplicate Records Found:", duplicates)

df_cleaned = df_cleaned.drop_duplicates()

print("Duplicate Records Removed:", duplicates)

# STEP 5: CHECK FINAL DATASET

print("\n[5] FINAL DATASET")

print("Total Records:", len(df_cleaned))
print("Total Features:", len(df_cleaned.columns) - 1)
print("Missing Values:", df_cleaned.isnull().sum().sum())
print("Remaining Duplicates:", df_cleaned.duplicated().sum())

print("\nClassification Distribution:")
print(df_cleaned["Result"].value_counts())

# STEP 6: SAVE CLEANED DATASET

print("\n[6] SAVING CLEANED DATASET")

df_cleaned.to_csv(
    "cleaned_phishing_dataset.csv",
    index=False
)

print("Cleaned dataset saved successfully!")

print("\n===================================")
print("       CLEANING COMPLETED")
print("===================================")
