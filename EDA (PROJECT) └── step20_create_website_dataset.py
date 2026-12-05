import os
import pandas as pd

print("=" * 70)
print("STEP 20 - CREATE WEBSITE-READY RISK DATASET")
print("=" * 70)

# ------------------------------------------------------------
# 1. INPUT FILE
# ------------------------------------------------------------

INPUT_FILE = r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)\ML\STEP16\FUTURE_RISK_CATEGORIZATION\FUTURE_RISK_CATEGORIES_2023_2030.csv"

# ------------------------------------------------------------
# 2. OUTPUT FOLDER
# ------------------------------------------------------------

OUTPUT_DIR = r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)\ML\STEP20\WEBSITE_DATA"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ------------------------------------------------------------
# 3. CHECK INPUT
# ------------------------------------------------------------

print("\nChecking input file...")

if not os.path.exists(INPUT_FILE):
    print("X Input file not found.")
    print("\nExpected file:")
    print(INPUT_FILE)
    input("\nPress Enter to exit...")
    raise SystemExit

print("✓ Input file found")

# ------------------------------------------------------------
# 4. LOAD DATA
# ------------------------------------------------------------

print("\nLoading future risk dataset...")

df = pd.read_csv(INPUT_FILE)

print("✓ Dataset loaded")
print("Rows:", len(df))
print("Columns:", len(df.columns))

# ------------------------------------------------------------
# 5. REQUIRED COLUMNS
# ------------------------------------------------------------

required_columns = [
    "STATE",
    "YEAR",
    "PREDICTED_CRIME_SCORE",
    "CRIME_SEVERITY_SCORE",
    "RISK_CATEGORY"
]

print("\nChecking required columns...")

missing_columns = []

for col in required_columns:
    if col in df.columns:
        print("✓", col)
    else:
        print("X Missing:", col)
        missing_columns.append(col)

if missing_columns:
    print("\nRequired columns are missing:")
    print(missing_columns)
    input("\nPress Enter to exit...")
    raise SystemExit

# ------------------------------------------------------------
# 6. SELECT WEBSITE COLUMNS
# ------------------------------------------------------------

website_df = df[required_columns].copy()

# ------------------------------------------------------------
# 7. CLEAN DATA
# ------------------------------------------------------------

website_df["STATE"] = website_df["STATE"].astype(str).str.strip()

website_df["YEAR"] = pd.to_numeric(
    website_df["YEAR"],
    errors="coerce"
)

website_df["PREDICTED_CRIME_SCORE"] = pd.to_numeric(
    website_df["PREDICTED_CRIME_SCORE"],
    errors="coerce"
)

website_df["CRIME_SEVERITY_SCORE"] = pd.to_numeric(
    website_df["CRIME_SEVERITY_SCORE"],
    errors="coerce"
)

website_df["RISK_CATEGORY"] = (
    website_df["RISK_CATEGORY"]
    .astype(str)
    .str.strip()
    .str.upper()
)

website_df = website_df.dropna()

# ------------------------------------------------------------
# 8. SORT DATA
# ------------------------------------------------------------

website_df = website_df.sort_values(
    by=["YEAR", "STATE"]
).reset_index(drop=True)

# ------------------------------------------------------------
# 9. CHECK DUPLICATES
# ------------------------------------------------------------

duplicates = website_df.duplicated(
    subset=["STATE", "YEAR"]
).sum()

print("\nDuplicate state-year records:", duplicates)

if duplicates > 0:
    print("Removing duplicates...")
    website_df = website_df.drop_duplicates(
        subset=["STATE", "YEAR"]
    )

print("✓ Duplicate check completed")

# ------------------------------------------------------------
# 10. DISPLAY SUMMARY
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("WEBSITE DATASET SUMMARY")
print("=" * 70)

print("\nTotal records:", len(website_df))

print("States:", website_df["STATE"].nunique())

print(
    "Years:",
    website_df["YEAR"].min(),
    "-",
    website_df["YEAR"].max()
)

print("\nRisk distribution:")

print(
    website_df["RISK_CATEGORY"]
    .value_counts()
)

print("\nSample records:")

print(
    website_df.head(10).to_string(index=False)
)

# ------------------------------------------------------------
# 11. SAVE DATASET
# ------------------------------------------------------------

OUTPUT_FILE = os.path.join(
    OUTPUT_DIR,
    "WEBSITE_RISK_DATA.csv"
)

website_df.to_csv(
    OUTPUT_FILE,
    index=False
)

print("\n✓ Website-ready dataset created")

print("File:")
print(OUTPUT_FILE)

# ------------------------------------------------------------
# 12. FINAL CHECK
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("STEP 20 COMPLETED")
print("=" * 70)

print("\n✓ Future risk data prepared")
print("✓ Required website columns selected")
print("✓ Missing values checked")
print("✓ Duplicate state-year records checked")
print("✓ Data sorted")
print("✓ Website dataset saved")

print("\nNext step:")
print("Build Flask backend and interactive dashboard.")

input("\nPress Enter to exit...")