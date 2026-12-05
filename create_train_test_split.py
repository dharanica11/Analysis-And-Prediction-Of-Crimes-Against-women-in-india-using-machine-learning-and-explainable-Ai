import pandas as pd
import os

print("=" * 70)
print("STEP 5 - CREATING TRAIN / TEST SPLIT")
print("=" * 70)

# ---------------------------------------------------------
# 1. INPUT FILE
# ---------------------------------------------------------

input_file = r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)\ML\REDUCED_ML_DATASET.csv"

# ---------------------------------------------------------
# 2. OUTPUT FOLDER
# ---------------------------------------------------------

output_folder = r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)\ML\TRAIN_TEST"

os.makedirs(output_folder, exist_ok=True)

# ---------------------------------------------------------
# 3. LOAD DATASET
# ---------------------------------------------------------

print("\nLoading reduced ML dataset...")

df = pd.read_csv(input_file)

print("✓ Dataset loaded successfully")

print("Rows:", len(df))
print("Columns:", len(df.columns))

# ---------------------------------------------------------
# 4. CHECK REQUIRED COLUMNS
# ---------------------------------------------------------

required_columns = [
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

print("\nChecking required columns...")

for column in required_columns:

    if column in df.columns:
        print("✓", column)

    else:
        print("❌ Missing:", column)
        raise ValueError(f"Required column missing: {column}")

# ---------------------------------------------------------
# 5. SORT DATA BY YEAR
# ---------------------------------------------------------

print("\nSorting dataset by year...")

df = df.sort_values(
    by=["YEAR", "STATE", "DISTRICT"]
).reset_index(drop=True)

print("✓ Dataset sorted by year")

# ---------------------------------------------------------
# 6. DEFINE TRAINING AND TESTING YEARS
# ---------------------------------------------------------

TRAIN_END_YEAR = 2017
TEST_START_YEAR = 2018

print("\nTime-based split:")

print("Training years: 2001 -", TRAIN_END_YEAR)
print("Testing years :", TEST_START_YEAR, "- 2021")

# ---------------------------------------------------------
# 7. CREATE TRAINING DATA
# ---------------------------------------------------------

train_df = df[
    df["YEAR"] <= TRAIN_END_YEAR
].copy()

# ---------------------------------------------------------
# 8. CREATE TESTING DATA
# ---------------------------------------------------------

test_df = df[
    df["YEAR"] >= TEST_START_YEAR
].copy()

# ---------------------------------------------------------
# 9. CHECK TRAINING DATA
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("TRAINING DATA")
print("=" * 70)

print("Rows:", len(train_df))

print(
    "Years:",
    train_df["YEAR"].min(),
    "to",
    train_df["YEAR"].max()
)

print("\nTraining rows by year:")

print(
    train_df["YEAR"]
    .value_counts()
    .sort_index()
)

# ---------------------------------------------------------
# 10. CHECK TESTING DATA
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("TESTING DATA")
print("=" * 70)

print("Rows:", len(test_df))

print(
    "Years:",
    test_df["YEAR"].min(),
    "to",
    test_df["YEAR"].max()
)

print("\nTesting rows by year:")

print(
    test_df["YEAR"]
    .value_counts()
    .sort_index()
)

# ---------------------------------------------------------
# 11. CHECK DATA SOURCE
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("DATA SOURCE DISTRIBUTION")
print("=" * 70)

print("\nTraining data:")

print(
    train_df["DATA_SOURCE"]
    .value_counts()
)

print("\nTesting data:")

print(
    test_df["DATA_SOURCE"]
    .value_counts()
)

# ---------------------------------------------------------
# 12. CHECK FOR YEAR OVERLAP
# ---------------------------------------------------------

train_years = set(train_df["YEAR"])
test_years = set(test_df["YEAR"])

overlap = train_years.intersection(test_years)

print("\n" + "=" * 70)
print("CHECKING TRAIN / TEST YEAR OVERLAP")
print("=" * 70)

if len(overlap) == 0:

    print("✓ No year overlap")

else:

    print("❌ Year overlap found:")
    print(overlap)

# ---------------------------------------------------------
# 13. CHECK EMPTY DATA
# ---------------------------------------------------------

if len(train_df) == 0:

    raise ValueError("Training dataset is empty!")

if len(test_df) == 0:

    raise ValueError("Testing dataset is empty!")

print("\n✓ Training dataset is not empty")
print("✓ Testing dataset is not empty")

# ---------------------------------------------------------
# 14. SAVE TRAINING DATA
# ---------------------------------------------------------

train_file = os.path.join(
    output_folder,
    "TRAIN_DATA.csv"
)

train_df.to_csv(
    train_file,
    index=False
)

print("\n✓ Training dataset saved")

print("File:")
print(train_file)

# ---------------------------------------------------------
# 15. SAVE TESTING DATA
# ---------------------------------------------------------

test_file = os.path.join(
    output_folder,
    "TEST_DATA.csv"
)

test_df.to_csv(
    test_file,
    index=False
)

print("\n✓ Testing dataset saved")

print("File:")
print(test_file)

# ---------------------------------------------------------
# 16. FINAL SUMMARY
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("STEP 5 COMPLETED")
print("=" * 70)

print("\nTRAINING DATA")
print("Rows:", len(train_df))
print("Years:", train_df["YEAR"].min(), "-", train_df["YEAR"].max())

print("\nTESTING DATA")
print("Rows:", len(test_df))
print("Years:", test_df["YEAR"].min(), "-", test_df["YEAR"].max())

print("\nTarget:")
print("COMMON_CRIME_SCORE")

print("\nFeatures:")
print("CRUELTY")
print("PREVIOUS_YEAR_CRIME")
print("RAPE")
print("ASSAULT")
print("KIDNAPPING_ABDUCTION")

print("\n✓ Train/Test split created successfully!")
print("\nNext step:")
print("Train and compare 3 ML regression models.")