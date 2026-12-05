import pandas as pd
import os

# ============================================================
# CRIME AGAINST WOMEN PROJECT
# STEP 5 - CLEAN 2022 STATE LEVEL DATA
# ============================================================

print("=" * 70)
print("          CLEANING 2022 CRIME AGAINST WOMEN DATA")
print("=" * 70)


# ============================================================
# 1. FILE LOCATION
# ============================================================

folder = r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)"

file = os.path.join(
    folder,
    "RAW_2022_CRIME_DATA.csv"
)


# ============================================================
# 2. CHECK FILE
# ============================================================

print("\nChecking 2022 CSV file...")

if not os.path.exists(file):

    print("\nERROR!")
    print("RAW_2022_CRIME_DATA.csv was not found.")

    print("\nExpected location:")
    print(file)

    input("\nPress Enter to exit...")
    exit()

print("\n✓ 2022 CSV file found.")


# ============================================================
# 3. READ DATA
# ============================================================

print("\nReading dataset...")

df = pd.read_csv(file)

print("\n✓ Dataset loaded successfully.")

print("\nRows:", len(df))

print("Columns:", len(df.columns))


# ============================================================
# 4. DISPLAY ORIGINAL COLUMNS
# ============================================================

print("\n" + "=" * 70)
print("ORIGINAL COLUMNS")
print("=" * 70)

for i, col in enumerate(df.columns, 1):
    print(i, ":", col)


# ============================================================
# 5. CLEAN COLUMN NAMES
# ============================================================

df.columns = (
    df.columns
    .str.strip()
    .str.upper()
    .str.replace("/", "_", regex=False)
    .str.replace(" ", "_", regex=False)
    .str.replace("&", "AND", regex=False)
)


print("\n" + "=" * 70)
print("CLEANED COLUMN NAMES")
print("=" * 70)

for i, col in enumerate(df.columns, 1):
    print(i, ":", col)


# ============================================================
# 6. RENAME IMPORTANT COLUMNS
# ============================================================

rename_columns = {

    "STATE_UT": "STATE",

    "TRAFFICKING": "TRAFFICKING",

    "MURDER_WITH_RAPE_GANG_RAPE":
        "MURDER_WITH_RAPE_GANG_RAPE",

    "DOWRY_DEATHS":
        "DOWRY_DEATHS",

    "ABETMENT_TO_SUICIDE_OF_WOMEN":
        "ABETMENT_TO_SUICIDE",

    "MISCRARRIAGE":
        "MISCARRIAGE",

    "MISCarriage":
        "MISCARRIAGE",

    "ACID_ATTACK":
        "ACID_ATTACK",

    "ATTEMPT_TO_ACID_ATTACK":
        "ATTEMPT_TO_ACID_ATTACK",

    "CRUELTY_BY_HUSBAND_RELATIVES":
        "CRUELTY",

    "KIDNAPPING_ABDUCTION":
        "KIDNAPPING_ABDUCTION",

    "SELLING_OF_MINOR_GIRLS":
        "SELLING_MINOR_GIRLS",

    "BUYING_OF_MINOR_GIRLS":
        "BUYING_MINOR_GIRLS",

    "RAPE":
        "RAPE",

    "ATTEMPT_TO_COMMIT_RAPE":
        "ATTEMPT_RAPE",

    "ASSAULT_TO_OUTRAGE_HER_MODESTY":
        "ASSAULT_MODESTY",

    "INSULT_TO_THE_MODESTY_OF_WOMEN":
        "INSULT_MODESTY",

    "ASSAULT_DUE_TO_DOWRY":
        "ASSAULT_DOWRY",

    "DOMESTIC_VIOLENCE":
        "DOMESTIC_VIOLENCE",

    "CYBER_CRIMES_COMMITTED_AGAINST_WOMEN":
        "CYBER_CRIME",

    "SEXUAL_VIOLENCE_TOWARDS_GIRL_CHILD":
        "SEXUAL_VIOLENCE_GIRL_CHILD",

    "INDECENT_REPRESENTATION_OF_WOMEN":
        "INDECENT_REPRESENTATION",

    "TOTAL_CRIME_AGAINST_WOMEN_(IPC_ANDSLL)":
        "TOTAL_CRIME"

}


df.rename(
    columns=rename_columns,
    inplace=True
)


# ============================================================
# 7. REMOVE DUPLICATES
# ============================================================

before = len(df)

df = df.drop_duplicates()

after = len(df)

print("\nDuplicates removed:", before - after)


# ============================================================
# 8. HANDLE MISSING VALUES
# ============================================================

print("\nChecking missing values...")

print(df.isnull().sum())


# Fill numeric missing values with 0

numeric_columns = df.select_dtypes(
    include=["int64", "float64"]
).columns

df[numeric_columns] = df[numeric_columns].fillna(0)


# State missing values

if "STATE" in df.columns:

    df["STATE"] = df["STATE"].fillna("UNKNOWN")


# ============================================================
# 9. CONVERT STATE TO STRING
# ============================================================

if "STATE" in df.columns:

    df["STATE"] = (
        df["STATE"]
        .astype(str)
        .str.strip()
    )


# ============================================================
# 10. ADD YEAR
# ============================================================

df["YEAR"] = 2022


# ============================================================
# 11. CHECK DATA
# ============================================================

print("\n" + "=" * 70)
print("CLEANED DATASET INFORMATION")
print("=" * 70)

print("\nRows:", len(df))

print("Columns:", len(df.columns))


print("\nColumn names:")

for col in df.columns:
    print("-", col)


# ============================================================
# 12. CHECK STATE COUNT
# ============================================================

if "STATE" in df.columns:

    print("\nNumber of states / UTs:")

    print(df["STATE"].nunique())


# ============================================================
# 13. DISPLAY FIRST 10 ROWS
# ============================================================

print("\n" + "=" * 70)
print("FIRST 10 CLEANED ROWS")
print("=" * 70)

print(
    df.head(10).to_string()
)


# ============================================================
# 14. SAVE CLEANED DATA
# ============================================================

output_file = os.path.join(
    folder,
    "CLEAN_2022_STATE_DATA.csv"
)

df.to_csv(
    output_file,
    index=False
)


# ============================================================
# 15. FINAL MESSAGE
# ============================================================

print("\n" + "=" * 70)
print("          2022 DATA CLEANING COMPLETED")
print("=" * 70)

print("\n✓ Dataset cleaned")

print("✓ Column names standardized")

print("✓ Duplicate rows removed")

print("✓ Missing values checked")

print("✓ Year column added")

print("✓ Clean CSV created")

print("\nOutput file:")

print(output_file)

print("\nNext step:")
print("Create the combined ML-ready dataset.")

print("=" * 70)

input("\nPress Enter to exit...")