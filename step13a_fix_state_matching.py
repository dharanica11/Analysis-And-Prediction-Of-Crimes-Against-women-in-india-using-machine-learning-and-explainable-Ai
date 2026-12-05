import pandas as pd
import os

print("=" * 70)
print("STEP 13A - FIXING 2021 / 2022 STATE NAME MATCHING")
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
    r"\ML\STEP13\STATE_MATCHING"
)

output_file = os.path.join(
    output_dir,
    "2022_REAL_DATA_WITH_STATE_MATCHING.csv"
)

os.makedirs(output_dir, exist_ok=True)


# ---------------------------------------------------------
# CHECK FILES
# ---------------------------------------------------------

print("\nChecking historical dataset...")

if not os.path.exists(historical_file):
    print("✗ Historical dataset not found:")
    print(historical_file)
    input("\nPress Enter to exit...")
    raise SystemExit

print("✓ Historical dataset found")


print("\nChecking real 2022 dataset...")

if not os.path.exists(real_2022_file):
    print("✗ 2022 dataset not found:")
    print(real_2022_file)
    input("\nPress Enter to exit...")
    raise SystemExit

print("✓ 2022 dataset found")


# ---------------------------------------------------------
# LOAD DATA
# ---------------------------------------------------------

print("\nLoading historical dataset...")

historical_df = pd.read_csv(historical_file)

print("✓ Historical dataset loaded")
print("Rows:", len(historical_df))


print("\nLoading 2022 dataset...")

df2022 = pd.read_csv(real_2022_file)

print("✓ 2022 dataset loaded")
print("Rows:", len(df2022))


# ---------------------------------------------------------
# NORMALIZE STATE NAMES
# ---------------------------------------------------------

def clean_state_name(name):

    name = str(name).strip().upper()

    replacements = {

        # Telangana
        "TELENGANA": "TELANGANA",
        "TELANGANA": "TELANGANA",

        # Delhi
        "DELHI": "DELHI",
        "DELHI UT": "DELHI",

        # Andaman
        "A & N ISLANDS": "ANDAMAN & NICOBAR ISLANDS",
        "A&N ISLANDS": "ANDAMAN & NICOBAR ISLANDS",
        "ANDAMAN & NICOBAR ISLANDS":
            "ANDAMAN & NICOBAR ISLANDS",

        # Daman / Diu
        "D&N HAVELI, DAMAN & DIU":
            "D&N HAVELI, DAMAN & DIU",

        "D & N HAVELI, DAMAN & DIU":
            "D&N HAVELI, DAMAN & DIU",

        "DADRA & NAGAR HAVELI":
            "D&N HAVELI, DAMAN & DIU",

        # Lakshadweep
        "LAKSHWADEEP": "LAKSHADWEEP",
        "LAKSHADWEEP": "LAKSHADWEEP"
    }

    return replacements.get(name, name)


# ---------------------------------------------------------
# CLEAN STATE NAMES
# ---------------------------------------------------------

historical_df["STATE_CLEAN"] = (
    historical_df["STATE"]
    .apply(clean_state_name)
)

df2022["STATE_CLEAN"] = (
    df2022["STATE"]
    .apply(clean_state_name)
)


# ---------------------------------------------------------
# DISPLAY 2022 STATES
# ---------------------------------------------------------

print("\n2022 cleaned state names:")

print(
    df2022[
        ["STATE", "STATE_CLEAN"]
    ].to_string(index=False)
)


# ---------------------------------------------------------
# EXTRACT 2021 DATA
# ---------------------------------------------------------

print("\nExtracting 2021 historical data...")

df2021 = historical_df[
    historical_df["YEAR"] == 2021
].copy()

print("2021 rows:", len(df2021))


# ---------------------------------------------------------
# REMOVE AGGREGATE ROWS
# ---------------------------------------------------------

aggregate_names = [
    "TOTAL",
    "TOTAL DISTRICT(S)",
    "TOTAL DISTRICT",
    "TOTAL DISTRICTS"
]

df2021 = df2021[
    ~df2021["DISTRICT"]
    .astype(str)
    .str.upper()
    .isin(aggregate_names)
].copy()

print(
    "2021 district rows after removing aggregates:",
    len(df2021)
)


# ---------------------------------------------------------
# CREATE STATE TOTALS
# ---------------------------------------------------------

print("\nCreating 2021 state-level crime totals...")

state_2021 = (
    df2021
    .groupby("STATE_CLEAN")["COMMON_CRIME_SCORE"]
    .sum()
    .reset_index()
)

state_2021.rename(
    columns={
        "COMMON_CRIME_SCORE":
        "PREVIOUS_YEAR_CRIME"
    },
    inplace=True
)

print(
    "2021 state totals:",
    len(state_2021)
)


# ---------------------------------------------------------
# MERGE WITH 2022 DATA
# ---------------------------------------------------------

print("\nMatching 2021 values with 2022 states...")

final_df = df2022.merge(
    state_2021,
    on="STATE_CLEAN",
    how="left"
)


# ---------------------------------------------------------
# CHECK MATCHING
# ---------------------------------------------------------

print("\nChecking unmatched states...")

unmatched = final_df[
    final_df["PREVIOUS_YEAR_CRIME"].isna()
]

if len(unmatched) == 0:

    print("✓ ALL 2022 STATES MATCHED!")

else:

    print(
        "⚠ Still unmatched:",
        len(unmatched)
    )

    print(
        unmatched[
            ["STATE", "STATE_CLEAN"]
        ].to_string(index=False)
    )


# ---------------------------------------------------------
# REMOVE INTERNAL MATCHING COLUMN
# ---------------------------------------------------------

final_df.drop(
    columns=["STATE_CLEAN"],
    inplace=True
)


# ---------------------------------------------------------
# ADD DATA SOURCE
# ---------------------------------------------------------

final_df["DATA_SOURCE"] = "REAL_2022"


# ---------------------------------------------------------
# DISPLAY FINAL DATA
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("FINAL 2022 DATA")
print("=" * 70)

print(
    final_df[
        [
            "STATE",
            "YEAR",
            "CRUELTY",
            "PREVIOUS_YEAR_CRIME",
            "RAPE",
            "ASSAULT",
            "KIDNAPPING_ABDUCTION",
            "TOTAL_CRIME"
        ]
    ].to_string(index=False)
)


# ---------------------------------------------------------
# CHECK MISSING VALUES
# ---------------------------------------------------------

print("\nChecking missing previous-year values...")

print(
    final_df[
        [
            "CRUELTY",
            "PREVIOUS_YEAR_CRIME",
            "RAPE",
            "ASSAULT",
            "KIDNAPPING_ABDUCTION",
            "TOTAL_CRIME"
        ]
    ].isnull().sum()
)


# ---------------------------------------------------------
# SAVE
# ---------------------------------------------------------

final_df.to_csv(
    output_file,
    index=False
)

print("\n✓ State-matched 2022 dataset saved")

print("File:")
print(output_file)


# ---------------------------------------------------------
# SUMMARY
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("STEP 13A COMPLETED")
print("=" * 70)

print("\n2022 states:", len(final_df))

print(
    "\nFeatures prepared:"
)

print("1. CRUELTY")
print("2. PREVIOUS_YEAR_CRIME")
print("3. RAPE")
print("4. ASSAULT")
print("5. KIDNAPPING_ABDUCTION")

print("\nActual reference:")
print("TOTAL_CRIME")

print(
    "\n✓ State-name matching completed"
)

print(
    "\nNext step:"
)

print(
    "Train final Linear Regression model "
    "and predict 2022."
)

input("\nPress Enter to exit...")