import pandas as pd

print("=" * 70)
print("STEP 4 - CREATING REDUCED ML DATASET")
print("=" * 70)

# ---------------------------------------------------------
# 1. LOAD FEATURE-ENGINEERED DATASET
# ---------------------------------------------------------

input_file = r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)\FEATURE_ENGINEERED_NO_LEAKAGE.csv"

print("\nLoading dataset...")

df = pd.read_csv(input_file)

print("✓ Dataset loaded")
print("Rows:", len(df))
print("Columns:", len(df.columns))


# ---------------------------------------------------------
# 2. SELECT FINAL FEATURES
# ---------------------------------------------------------

selected_features = [
    "STATE",
    "DISTRICT",
    "YEAR",
    "CRUELTY",
    "PREVIOUS_YEAR_CRIME",
    "RAPE",
    "ASSAULT",
    "KIDNAPPING_ABDUCTION",
    "COMMON_CRIME_SCORE",
    "DATA_SOURCE"
]


# ---------------------------------------------------------
# 3. CHECK COLUMNS
# ---------------------------------------------------------

print("\nChecking selected columns...")

for column in selected_features:

    if column in df.columns:
        print("✓", column)

    else:
        print("❌ Missing:", column)


# ---------------------------------------------------------
# 4. CREATE REDUCED DATASET
# ---------------------------------------------------------

reduced_df = df[selected_features].copy()


# ---------------------------------------------------------
# 5. REMOVE MISSING VALUES
# ---------------------------------------------------------

print("\nChecking missing values...")

print(reduced_df.isnull().sum())

reduced_df = reduced_df.dropna()

print("\n✓ Missing values handled")


# ---------------------------------------------------------
# 6. REMOVE DUPLICATES
# ---------------------------------------------------------

before = len(reduced_df)

reduced_df = reduced_df.drop_duplicates()

after = len(reduced_df)

print("\nDuplicates removed:", before - after)


# ---------------------------------------------------------
# 7. DISPLAY DATASET INFORMATION
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("REDUCED DATASET INFORMATION")
print("=" * 70)

print("\nRows:", len(reduced_df))
print("Columns:", len(reduced_df.columns))

print("\nColumns:")

for column in reduced_df.columns:
    print("-", column)


# ---------------------------------------------------------
# 8. DISPLAY FIRST 10 ROWS
# ---------------------------------------------------------

print("\nFirst 10 rows:\n")

print(reduced_df.head(10).to_string(index=False))


# ---------------------------------------------------------
# 9. SAVE REDUCED DATASET
# ---------------------------------------------------------

output_file = r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)\ML\REDUCED_ML_DATASET.csv"

reduced_df.to_csv(
    output_file,
    index=False
)

print("\n✓ Reduced ML dataset saved successfully")

print("\nOutput file:")
print(output_file)


# ---------------------------------------------------------
# 10. FINAL MESSAGE
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("STEP 4 COMPLETED")
print("=" * 70)

print("""
Final selected features:

1. CRUELTY
2. PREVIOUS_YEAR_CRIME
3. RAPE
4. ASSAULT
5. KIDNAPPING_ABDUCTION

Target:

COMMON_CRIME_SCORE

Next step:
ML MODEL TRAINING
""")

input("\nPress Enter to exit...")