
# ==========================================
# PHISHING WEBSITE DETECTION
# Dataset: UCI Phishing Websites Dataset
# ==========================================

import pandas as pd
from scipy.io import arff
import os

# ==========================================
# STEP 1: LOAD THE DATASET
# ==========================================

print("===================================")
print("   PHISHING WEBSITE DETECTION")
print("===================================")

print("\n[1] Loading ARFF dataset...")

file_path = "Training Dataset.arff"

if not os.path.exists(file_path):
    print("Error: Training Dataset.arff not found!")
    print("Please place the file inside your project folder.")
    exit()

data, metadata = arff.loadarff(file_path)

# Convert ARFF data into Pandas DataFrame
df = pd.DataFrame(data)

print("Dataset successfully loaded!")

# ==========================================
# STEP 2: CONVERT ARFF TO CSV
# ==========================================

print("\n[2] Converting ARFF to CSV...")

# Decode byte values into normal strings
for column in df.select_dtypes(include="object").columns:
    df[column] = df[column].apply(
        lambda x: x.decode("utf-8")
        if isinstance(x, bytes) else x
    )

# Convert columns into numerical values
for column in df.columns:
    df[column] = pd.to_numeric(df[column], errors="raise")

# Save converted dataset as CSV
df.to_csv("phishing_dataset.csv", index=False)

print("CSV file successfully created!")

# ==========================================
# STEP 3: DISPLAY FIRST 5 RECORDS
# ==========================================

print("\n[3] FIRST 5 RECORDS")
print(df.head())

# ==========================================
# STEP 4: CHECK DATASET SIZE
# ==========================================

print("\n[4] DATASET DIMENSIONS")

rows, columns = df.shape

print("Total Records:", rows)
print("Total Columns:", columns)

# ==========================================
# STEP 5: DISPLAY COLUMN NAMES
# ==========================================

print("\n[5] COLUMN NAMES")

print(df.columns.tolist())

# ==========================================
# STEP 6: DATASET INFORMATION
# ==========================================

print("\n[6] DATASET INFORMATION")

df.info()

# ==========================================
# STEP 7: CHECK MISSING VALUES
# ==========================================

print("\n[7] MISSING VALUES")

print(df.isnull().sum())

total_missing = df.isnull().sum().sum()

print("Total Missing Values:", total_missing)

# ==========================================
# STEP 8: CHECK DUPLICATE RECORDS
# ==========================================

print("\n[8] DUPLICATE RECORDS")

duplicates = df.duplicated().sum()

print("Total Duplicate Records:", duplicates)

# ==========================================
# STEP 9: CHECK CLASS DISTRIBUTION
# ==========================================

print("\n[9] CLASS DISTRIBUTION")

print(df["Result"].value_counts())

# ==========================================
# STEP 10: CHECK DATA TYPES
# ==========================================

print("\n[10] DATA TYPES")

print(df.dtypes)

# ==========================================
# STEP 11: SAVE DATASET
# ==========================================

print("\n[11] SAVING DATASET")

df.to_csv("phishing_dataset.csv", index=False)

print("Dataset saved as phishing_dataset.csv")

# ==========================================
# SUMMARY
# ==========================================

print("\n===================================")
print("          DATASET SUMMARY")
print("===================================")

print("Total Records:", len(df))
print("Total Features:", len(df.columns) - 1)
print("Target Column: Result")
print("Missing Values:", total_missing)
print("Duplicate Records:", duplicates)

print("\nDataset inspection completed!")
print("===================================")
