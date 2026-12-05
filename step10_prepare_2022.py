import pandas as pd
import os

print("=" * 70)
print("STEP 10 - PREPARING REAL 2022 DATA FOR ML ANALYSIS")
print("=" * 70)

# ---------------------------------------------------------
# 1. FILE PATH
# ---------------------------------------------------------

input_file = r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)\CLEAN_2022_STATE_DATA.csv"

output_folder = r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)\ML\STEP10"

output_file = os.path.join(
    output_folder,
    "REAL_2022_STATE_ML_ANALYSIS.csv"
)

# ---------------------------------------------------------
# 2. CHECK FILE
# ---------------------------------------------------------

print("\nChecking 2022 cleaned dataset...")

if not os.path.exists(input_file):
    print("ERROR: 2022 cleaned dataset not found!")
    print("\nPython is looking for:")
    print(input_file)
    input("\nPress Enter to exit...")
    raise SystemExit

print("✓ 2022 dataset found")

# ---------------------------------------------------------
# 3. LOAD DATA
# ---------------------------------------------------------

print("\nLoading 2022 dataset...")

df = pd.read_csv(input_file)

print("✓ Dataset loaded successfully")
print("Rows:", len(df))
print("Columns:", len(df.columns))

print("\nColumns available:")

for i, col in enumerate(df.columns, start=1):
    print(i, ":", col)

# ---------------------------------------------------------
# 4. CHECK REQUIRED COLUMNS
# ---------------------------------------------------------

required_columns = [
    "STATE",
    "TRAFFICKING",
    "MURDER_WITH_RAPE_GANG_RAPE",
    "DOWRY_DEATHS",
    "ABETMENT_TO_SUICIDE",
    "MISCARRIAGE",
    "ACID_ATTACK",
    "ATTEMPT_TO_ACID_ATTACK",
    "CRUELTY",
    "KIDNAPPING_ABDUCTION",
    "SELLING_MINOR_GIRLS",
    "BUYING_MINOR_GIRLS",
    "RAPE",
    "ATTEMPT_RAPE",
    "ASSAULT_MODESTY",
    "INSULT_MODESTY",
    "ASSAULT_DOWRY",
    "DOMESTIC_VIOLENCE",
    "CYBER_CRIME",
    "SEXUAL_VIOLENCE_GIRL_CHILD",
    "INDECENT_REPRESENTATION",
    "TOTAL_CRIME",
    "YEAR"
]

print("\nChecking required columns...")

missing_columns = []

for col in required_columns:

    if col in df.columns:
        print("✓", col)
    else:
        print("✗", col)
        missing_columns.append(col)

if len(missing_columns) > 0:

    print("\nERROR: Some required columns are missing.")

    print("\nMissing columns:")

    for col in missing_columns:
        print("-", col)

    input("\nPress Enter to exit...")
    raise SystemExit

# ---------------------------------------------------------
# 5. SELECT IMPORTANT VARIABLES
# ---------------------------------------------------------

print("\nSelecting variables relevant to our ML analysis...")

analysis_df = df[
    [
        "STATE",
        "YEAR",
        "RAPE",
        "KIDNAPPING_ABDUCTION",
        "CRUELTY",
        "ASSAULT_MODESTY",
        "TOTAL_CRIME"
    ]
].copy()

# Rename ASSAULT_MODESTY to ASSAULT
# so it matches the terminology used in our ML dataset.

analysis_df.rename(
    columns={
        "ASSAULT_MODESTY": "ASSAULT"
    },
    inplace=True
)

print("✓ Variables selected")

# ---------------------------------------------------------
# 6. CHECK MISSING VALUES
# ---------------------------------------------------------

print("\nChecking missing values...")

print(analysis_df.isnull().sum())

if analysis_df.isnull().sum().sum() == 0:

    print("✓ No missing values")

else:

    print("\nMissing values found.")

    # Numeric columns
    numeric_columns = [
        "RAPE",
        "KIDNAPPING_ABDUCTION",
        "CRUELTY",
        "ASSAULT",
        "TOTAL_CRIME"
    ]

    for col in numeric_columns:

        analysis_df[col] = pd.to_numeric(
            analysis_df[col],
            errors="coerce"
        )

    analysis_df[numeric_columns] = (
        analysis_df[numeric_columns]
        .fillna(0)
    )

    print("✓ Missing numeric values handled")

# ---------------------------------------------------------
# 7. CHECK DUPLICATES
# ---------------------------------------------------------

duplicates = analysis_df.duplicated().sum()

print("\nDuplicate rows:", duplicates)

if duplicates > 0:

    analysis_df = analysis_df.drop_duplicates()

    print("✓ Duplicate rows removed")

else:

    print("✓ No duplicate rows")

# ---------------------------------------------------------
# 8. CONVERT NUMERIC COLUMNS
# ---------------------------------------------------------

numeric_columns = [
    "RAPE",
    "KIDNAPPING_ABDUCTION",
    "CRUELTY",
    "ASSAULT",
    "TOTAL_CRIME"
]

for col in numeric_columns:

    analysis_df[col] = pd.to_numeric(
        analysis_df[col],
        errors="coerce"
    )

# ---------------------------------------------------------
# 9. BASIC STATISTICS
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("2022 REAL STATE-LEVEL DATA SUMMARY")
print("=" * 70)

print("\nNumber of states / UTs:")
print(analysis_df["STATE"].nunique())

print("\nYear:")
print(analysis_df["YEAR"].unique())

print("\nAverage values:")

print(
    analysis_df[
        [
            "RAPE",
            "KIDNAPPING_ABDUCTION",
            "CRUELTY",
            "ASSAULT",
            "TOTAL_CRIME"
        ]
    ].mean()
)

# ---------------------------------------------------------
# 10. HIGHEST CRIME STATES
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("TOP 10 STATES / UTs BY TOTAL CRIME")
print("=" * 70)

top_states = (
    analysis_df
    .sort_values(
        by="TOTAL_CRIME",
        ascending=False
    )
    .head(10)
)

print(
    top_states[
        [
            "STATE",
            "TOTAL_CRIME"
        ]
    ].to_string(index=False)
)

# ---------------------------------------------------------
# 11. HIGHEST RAPE STATES
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("TOP 10 STATES / UTs BY RAPE")
print("=" * 70)

top_rape = (
    analysis_df
    .sort_values(
        by="RAPE",
        ascending=False
    )
    .head(10)
)

print(
    top_rape[
        [
            "STATE",
            "RAPE"
        ]
    ].to_string(index=False)
)

# ---------------------------------------------------------
# 12. HIGHEST CRUELTY STATES
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("TOP 10 STATES / UTs BY CRUELTY")
print("=" * 70)

top_cruelty = (
    analysis_df
    .sort_values(
        by="CRUELTY",
        ascending=False
    )
    .head(10)
)

print(
    top_cruelty[
        [
            "STATE",
            "CRUELTY"
        ]
    ].to_string(index=False)
)

# ---------------------------------------------------------
# 13. SAVE DATASET
# ---------------------------------------------------------

os.makedirs(
    output_folder,
    exist_ok=True
)

analysis_df.to_csv(
    output_file,
    index=False
)

print("\n✓ 2022 real state-level analysis dataset saved")

print("\nOutput file:")
print(output_file)

# ---------------------------------------------------------
# 14. FINAL INFORMATION
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("STEP 10 COMPLETED")
print("=" * 70)

print("\nDataset type:")
print("REAL 2022 STATE-LEVEL DATA")

print("\nRows:", len(analysis_df))

print("\nFeatures prepared:")
print("1. RAPE")
print("2. KIDNAPPING_ABDUCTION")
print("3. CRUELTY")
print("4. ASSAULT")

print("\nReference:")
print("TOTAL_CRIME")

print("\nIMPORTANT:")
print("This dataset is kept separate from the district-level ML dataset.")

input("\nPress Enter to exit...")