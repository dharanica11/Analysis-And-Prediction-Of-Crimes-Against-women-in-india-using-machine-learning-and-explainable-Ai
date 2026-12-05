import pandas as pd

# Load our master dataset
df = pd.read_csv("MASTER_DISTRICT_DATA.csv")

print("Dataset loaded successfully!")
print("Rows:", df.shape[0])
print("Columns:", df.shape[1])

print("\nColumn names:")
print(df.columns.tolist())

print("\nMissing values:")
print(df.isnull().sum())

print("\nYears available:")
print(sorted(df["YEAR"].unique()))

print("\nNumber of states:")
print(df["STATE"].nunique())

print("\nNumber of districts:")
print(df["DISTRICT"].nunique())

print("\nFirst 5 rows:")
print(df.head())