import pandas as pd
from ucimlrepo import fetch_ucirepo

# fetch dataset
phishing_websites = fetch_ucirepo(id=327)

# data (as pandas dataframes)
X = phishing_websites.data.features
y = phishing_websites.data.targets

# show all columns when printing
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 200)

# metadata and variable information
print("=== METADATA ===")
print(phishing_websites.metadata)
print("\n=== VARIABLES ===")
print(phishing_websites.variables)

# basic size and structure
print("\n=== SHAPE ===")
print("Features:", X.shape, "| Target:", y.shape)

print("\n=== FEATURE NAMES ===")
print(X.columns.tolist())

print("\n=== FIRST 10 ROWS OF FEATURES ===")
print(X.head(10))

print("\n=== FIRST 10 ROWS OF TARGET ===")
print(y.head(10))

print("\n=== COLUMN INFO ===")
X.info()

print("\n=== SUMMARY STATISTICS ===")
print(X.describe())

print("\n=== CLASS BALANCE ===")
print(y.value_counts())

# combine features and target into one table
df = pd.concat([X, y], axis=1)
print("\n=== COMBINED DATAFRAME (first 5 rows) ===")
print(df.head())

# save to CSV so you can open it in Excel
df.to_csv("phishing.csv", index=False)
print("\nSaved to phishing.csv")