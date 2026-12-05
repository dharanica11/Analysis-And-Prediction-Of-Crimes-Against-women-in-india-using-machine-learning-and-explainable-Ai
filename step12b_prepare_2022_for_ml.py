import pandas as pd
import os
import numpy as np

print("=" * 70)
print("STEP 12B - PREPARING REAL 2022 DATA FOR ML")
print("=" * 70)

# ---------------------------------------------------------
# FILE PATHS
# ---------------------------------------------------------

historical_file = (
    r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)"
    r"\COMPLETE_DISTRICT_DATA.csv"
)

real_2022_file = (
    r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)"
    r"\ML\STEP10\REAL_2022_STATE_ML_ANALYSIS.csv"
)

output_dir = (
    r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)"
    r"\ML\STEP12"
)

output_file = os.path.join(
    output_dir,
    "2022_REAL_DATA_PREPARED_FOR_ML.csv"
)

# ---------------------------------------------------------
# CREATE OUTPUT DIRECTORY
# ---------------------------------------------------------

os.makedirs(output_dir, exist_ok=True)

# ---------------------------------------------------------
# CHECK FILES
# ---------------------------------------------------------

print("\nChecking historical dataset...")

if not os.path.exists(historical_file):
    print("ERROR: Historical dataset not found!")
    print(historical_file)
    input("\nPress Enter to exit...")
    raise SystemExit

print("✓ Historical dataset found")

print("\nChecking 2022 real dataset...")

if not os.path.exists(real_2022_file):
    print("ERROR: 2022 real dataset not found!")
    print(real_2022_file)
    input("\nPress Enter to exit...")
    raise SystemExit

print("✓ 2022 real dataset found")

# ---------------------------------------------------------
# LOAD DATA
# ---------------------------------------------------------

print("\nLoading historical dataset...")

historical = pd.read_csv(historical_file)

print("✓ Historical dataset loaded")
print("Rows:", len(historical))
print("Columns:", len(historical.columns))

print("\nLoading 2022 dataset...")

df2022 = pd.read_csv(real_2022_file)

print("✓ 2022 dataset loaded")
print("Rows:", len(df2022))
print("Columns:", len(df2022.columns))

# ---------------------------------------------------------
# STANDARDIZE STATE NAMES
# ---------------------------------------------------------

def clean_state_name(x):
    return (
        str(x)
        .strip()
        .upper()
        .replace("&", "AND")
        .replace(".", "")
        .replace(",", "")
        .replace("  ", " ")
    )

historical["STATE_CLEAN"] = historical["STATE"].apply(clean_state_name)
df2022["STATE_CLEAN"] = df2022["STATE"].apply(clean_state_name)

# ---------------------------------------------------------
# CHECK 2021 DATA
# ---------------------------------------------------------

print("\nExtracting 2021 historical data...")

df2021 = historical[historical["YEAR"] == 2021].copy()

print("2021 rows found:", len(df2021))

if len(df2021) == 0:
    print("ERROR: No 2021 data found.")
    input("\nPress Enter to exit...")
    raise SystemExit

# ---------------------------------------------------------
# REMOVE AGGREGATE ROWS
# ---------------------------------------------------------

aggregate_names = [
    "TOTAL",
    "TOTAL DISTRICT(S)"
]

df2021["DISTRICT_CLEAN"] = (
    df2021["DISTRICT"]
    .astype(str)
    .str.strip()
    .str.upper()
)

aggregate_rows = df2021[
    df2021["DISTRICT_CLEAN"].isin(aggregate_names)
].copy()

print("\nAggregate rows found:", len(aggregate_rows))

# ---------------------------------------------------------
# CREATE STATE-LEVEL 2021 TOTAL
# ---------------------------------------------------------

print("\nCreating 2021 state-level previous crime values...")

# Prefer TOTAL DISTRICT(S) when available.
state_2021 = (
    aggregate_rows[
        aggregate_rows["DISTRICT_CLEAN"] == "TOTAL DISTRICT(S)"
    ][
        ["STATE_CLEAN", "COMMON_CRIME_SCORE"]
    ]
    .drop_duplicates(subset=["STATE_CLEAN"])
    .copy()
)

# If some states do not have TOTAL DISTRICT(S),
# use TOTAL as fallback.
states_already_found = set(state_2021["STATE_CLEAN"])

fallback_2021 = (
    aggregate_rows[
        (aggregate_rows["DISTRICT_CLEAN"] == "TOTAL") &
        (~aggregate_rows["STATE_CLEAN"].isin(states_already_found))
    ][
        ["STATE_CLEAN", "COMMON_CRIME_SCORE"]
    ]
    .drop_duplicates(subset=["STATE_CLEAN"])
    .copy()
)

state_2021 = pd.concat(
    [state_2021, fallback_2021],
    ignore_index=True
)

state_2021.rename(
    columns={
        "COMMON_CRIME_SCORE": "PREVIOUS_YEAR_CRIME"
    },
    inplace=True
)

print("2021 state totals prepared:", len(state_2021))

print("\nSample 2021 state totals:")

print(
    state_2021
    .sort_values("PREVIOUS_YEAR_CRIME", ascending=False)
    .head(10)
    .to_string(index=False)
)

# ---------------------------------------------------------
# CHECK 2022 STATES
# ---------------------------------------------------------

print("\n2022 states:", df2022["STATE_CLEAN"].nunique())

# ---------------------------------------------------------
# MERGE 2021 WITH 2022
# ---------------------------------------------------------

print("\nMatching 2021 state values with 2022 states...")

prepared = df2022.merge(
    state_2021,
    on="STATE_CLEAN",
    how="left"
)

# ---------------------------------------------------------
# CHECK UNMATCHED STATES
# ---------------------------------------------------------

unmatched = prepared[
    prepared["PREVIOUS_YEAR_CRIME"].isna()
]["STATE"].tolist()

if len(unmatched) > 0:

    print("\n⚠ WARNING: Some 2022 states could not be matched:")

    for state in unmatched:
        print("-", state)

else:

    print("✓ All 2022 states matched with 2021 values")

# ---------------------------------------------------------
# REQUIRED FEATURES
# ---------------------------------------------------------

required_columns = [
    "STATE",
    "YEAR",
    "RAPE",
    "KIDNAPPING_ABDUCTION",
    "CRUELTY",
    "ASSAULT",
    "TOTAL_CRIME",
    "PREVIOUS_YEAR_CRIME"
]

print("\nChecking required ML columns...")

for col in required_columns:

    if col in prepared.columns:

        print("✓", col)

    else:

        print("✗", col)

# ---------------------------------------------------------
# REMOVE UNMATCHED RECORDS
# ---------------------------------------------------------

before_rows = len(prepared)

prepared = prepared.dropna(
    subset=[
        "PREVIOUS_YEAR_CRIME"
    ]
).copy()

after_rows = len(prepared)

print("\nRows before removing unmatched states:", before_rows)
print("Rows after:", after_rows)

# ---------------------------------------------------------
# CREATE ML DATASET
# ---------------------------------------------------------

ml_columns = [
    "STATE",
    "YEAR",
    "CRUELTY",
    "PREVIOUS_YEAR_CRIME",
    "RAPE",
    "ASSAULT",
    "KIDNAPPING_ABDUCTION",
    "TOTAL_CRIME"
]

ml_df = prepared[ml_columns].copy()

# ---------------------------------------------------------
# ADD DATA SOURCE
# ---------------------------------------------------------

ml_df["DATA_SOURCE"] = "REAL_2022"

# ---------------------------------------------------------
# SORT
# ---------------------------------------------------------

ml_df = ml_df.sort_values(
    by="TOTAL_CRIME",
    ascending=False
).reset_index(drop=True)

# ---------------------------------------------------------
# CHECK MISSING VALUES
# ---------------------------------------------------------

print("\nChecking missing values...")

print(
    ml_df.isnull().sum()
)

# ---------------------------------------------------------
# FINAL INFORMATION
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("FINAL 2022 ML DATASET")
print("=" * 70)

print("\nRows:", len(ml_df))
print("Columns:", len(ml_df.columns))

print("\nColumns:")

for col in ml_df.columns:
    print("-", col)

print("\nFirst 10 records:")

print(
    ml_df.head(10).to_string(index=False)
)

print("\n2022 REAL TOTAL CRIME statistics:")

print(
    ml_df["TOTAL_CRIME"].describe()
)

print("\n2021 PREVIOUS YEAR CRIME statistics:")

print(
    ml_df["PREVIOUS_YEAR_CRIME"].describe()
)

# ---------------------------------------------------------
# SAVE
# ---------------------------------------------------------

ml_df.to_csv(
    output_file,
    index=False
)

print("\n✓ 2022 ML preparation completed")

print("\nOutput file:")
print(output_file)

print("\nFeatures prepared:")

print("1. CRUELTY")
print("2. PREVIOUS_YEAR_CRIME")
print("3. RAPE")
print("4. ASSAULT")
print("5. KIDNAPPING_ABDUCTION")

print("\nReal target/reference:")
print("TOTAL_CRIME")

print("\nDataset type:")
print("REAL 2022 STATE-LEVEL DATA")

print("\nIMPORTANT:")
print("No synthetic values were created in this step.")

print("\nNext step:")
print("Use the prepared 2022 data with the selected ML model.")

input("\nPress Enter to exit...")