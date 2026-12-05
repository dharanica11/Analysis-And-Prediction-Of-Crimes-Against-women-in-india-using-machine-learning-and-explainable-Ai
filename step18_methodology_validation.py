import os
import pandas as pd
import numpy as np

print("=" * 75)
print("STEP 18 - METHODOLOGY VALIDATION AND FINAL RESULTS CHECK")
print("=" * 75)

# ============================================================
# 1. FILE PATHS
# ============================================================

FUTURE_FILE = r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)\ML\STEP17\FUTURE_RISK_ANALYSIS\2030_COMPLETE_ANALYSIS.csv"

ALL_FUTURE_FILE = r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)\ML\STEP16\FUTURE_RISK_CATEGORIZATION\FUTURE_RISK_CATEGORIES_2023_2030.csv"

OUTPUT_FOLDER = r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)\ML\STEP18\METHODOLOGY_VALIDATION"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# ============================================================
# 2. CHECK FILES
# ============================================================

print("\nChecking input files...")

if not os.path.exists(FUTURE_FILE):
    print("✗ 2030 analysis file not found!")
    print(FUTURE_FILE)
    input("\nPress Enter to exit...")
    exit()

if not os.path.exists(ALL_FUTURE_FILE):
    print("✗ Complete future dataset not found!")
    print(ALL_FUTURE_FILE)
    input("\nPress Enter to exit...")
    exit()

print("✓ 2030 analysis file found")
print("✓ Complete future prediction file found")

# ============================================================
# 3. LOAD DATA
# ============================================================

print("\nLoading future prediction data...")

future_df = pd.read_csv(ALL_FUTURE_FILE)
df_2030 = pd.read_csv(FUTURE_FILE)

print("✓ Complete future dataset loaded")
print("Rows:", len(future_df))
print("Columns:", len(future_df.columns))

print("\n✓ 2030 dataset loaded")
print("Rows:", len(df_2030))

# ============================================================
# 4. REQUIRED COLUMNS
# ============================================================

required_columns = [
    "STATE",
    "YEAR",
    "CRUELTY",
    "PREVIOUS_YEAR_CRIME",
    "RAPE",
    "ASSAULT",
    "KIDNAPPING_ABDUCTION",
    "PREDICTED_CRIME_SCORE",
    "CRIME_SEVERITY_SCORE",
    "RISK_CATEGORY"
]

print("\nChecking required columns...")

missing_columns = []

for column in required_columns:

    if column in future_df.columns:
        print("✓", column)

    else:
        print("✗ Missing:", column)
        missing_columns.append(column)

if len(missing_columns) > 0:

    print("\n✗ Required columns are missing.")

    input("\nPress Enter to exit...")
    exit()

# ============================================================
# 5. CHECK FUTURE YEARS
# ============================================================

print("\n" + "=" * 75)
print("FUTURE YEAR VALIDATION")
print("=" * 75)

years = sorted(future_df["YEAR"].unique())

print("\nYears available:")
print(years)

expected_years = list(range(2023, 2031))

if years == expected_years:
    print("✓ All years 2023-2030 are available")

else:
    print("⚠ Year sequence needs checking")

# ============================================================
# 6. CHECK STATE COUNT
# ============================================================

state_count = future_df["STATE"].nunique()

print("\nNumber of states:", state_count)

if state_count == 35:
    print("✓ 35 states/UTs available")

else:
    print("⚠ State count:", state_count)

# ============================================================
# 7. CHECK RECORD COUNT
# ============================================================

expected_records = 35 * 8

print("\nExpected records:", expected_records)
print("Actual records:", len(future_df))

if len(future_df) == expected_records:
    print("✓ Complete state-year prediction dataset")

else:
    print("⚠ Record count differs from expected")

# ============================================================
# 8. CHECK MISSING VALUES
# ============================================================

print("\n" + "=" * 75)
print("MISSING VALUE VALIDATION")
print("=" * 75)

feature_columns = [
    "CRUELTY",
    "PREVIOUS_YEAR_CRIME",
    "RAPE",
    "ASSAULT",
    "KIDNAPPING_ABDUCTION"
]

missing_values = future_df[feature_columns].isnull().sum()

print("\nMissing values:")
print(missing_values)

if missing_values.sum() == 0:
    print("✓ No missing future feature values")

else:
    print("⚠ Missing values found")

# ============================================================
# 9. CHECK DUPLICATES
# ============================================================

print("\n" + "=" * 75)
print("DUPLICATE VALIDATION")
print("=" * 75)

duplicates = future_df.duplicated(
    subset=["STATE", "YEAR"]
).sum()

print("\nDuplicate state-year records:", duplicates)

if duplicates == 0:
    print("✓ No duplicate state-year records")

else:
    print("⚠ Duplicate state-year records found")

# ============================================================
# 10. CHECK EACH STATE HAS 8 YEARS
# ============================================================

print("\n" + "=" * 75)
print("STATE-YEAR COMPLETENESS CHECK")
print("=" * 75)

state_year_counts = (
    future_df
    .groupby("STATE")["YEAR"]
    .nunique()
)

incomplete_states = state_year_counts[
    state_year_counts != 8
]

if len(incomplete_states) == 0:

    print("✓ Every state has all 8 future years")

else:

    print("⚠ States with incomplete future years:")
    print(incomplete_states)

# ============================================================
# 11. CHECK RECURSIVE PREVIOUS YEAR FEATURE
# ============================================================

print("\n" + "=" * 75)
print("RECURSIVE PREVIOUS-YEAR FEATURE CHECK")
print("=" * 75)

future_sorted = future_df.sort_values(
    ["STATE", "YEAR"]
).copy()

future_sorted["NEXT_YEAR_PREVIOUS_CHECK"] = (
    future_sorted
    .groupby("STATE")["PREDICTED_CRIME_SCORE"]
    .shift(1)
)

future_sorted["PREVIOUS_YEAR_DIFFERENCE"] = (
    future_sorted["PREVIOUS_YEAR_CRIME"]
    - future_sorted["NEXT_YEAR_PREVIOUS_CHECK"]
)

# 2023 has no previous predicted year inside future dataset,
# because it starts from real 2022 data.
recursive_rows = future_sorted[
    future_sorted["YEAR"] >= 2024
]

max_difference = recursive_rows[
    "PREVIOUS_YEAR_DIFFERENCE"
].abs().max()

print("\nMaximum difference between:")
print("PREVIOUS_YEAR_CRIME")
print("and previous year's predicted crime score:")

print(max_difference)

if pd.isna(max_difference) or max_difference < 0.01:

    print("✓ Recursive previous-year feature is consistent")

else:

    print("⚠ Difference detected")

# ============================================================
# 12. CHECK 2023 STARTING VALUES
# ============================================================

print("\n" + "=" * 75)
print("2023 STARTING FEATURE CHECK")
print("=" * 75)

data_2023 = future_df[
    future_df["YEAR"] == 2023
].copy()

print("\n2023 records:", len(data_2023))

if len(data_2023) == 35:
    print("✓ All 35 states have 2023 predictions")

else:
    print("⚠ 2023 state count differs")

print("\nSample 2023 records:")

print(
    data_2023[
        [
            "STATE",
            "CRUELTY",
            "RAPE",
            "ASSAULT",
            "KIDNAPPING_ABDUCTION",
            "PREVIOUS_YEAR_CRIME",
            "PREDICTED_CRIME_SCORE"
        ]
    ].head(10).to_string(index=False)
)

# ============================================================
# 13. CHECK RISK THRESHOLDS
# ============================================================

print("\n" + "=" * 75)
print("RISK CLASSIFICATION VALIDATION")
print("=" * 75)

def expected_risk(score):

    if score < 30:
        return "LOW"

    elif score < 60:
        return "MODERATE"

    else:
        return "HIGH"


future_sorted["EXPECTED_RISK"] = (
    future_sorted["CRIME_SEVERITY_SCORE"]
    .apply(expected_risk)
)

future_sorted["RISK_MATCH"] = (
    future_sorted["EXPECTED_RISK"]
    == future_sorted["RISK_CATEGORY"]
)

risk_mismatches = (
    future_sorted["RISK_MATCH"] == False
).sum()

print("\nRisk classification mismatches:", risk_mismatches)

if risk_mismatches == 0:

    print("✓ Risk thresholds applied consistently")

else:

    print("⚠ Risk classification mismatch detected")

# ============================================================
# 14. RISK DISTRIBUTION
# ============================================================

print("\nOverall risk distribution:")

risk_distribution = (
    future_df["RISK_CATEGORY"]
    .value_counts()
    .reindex(
        ["LOW", "MODERATE", "HIGH"],
        fill_value=0
    )
)

print(risk_distribution)

# ============================================================
# 15. YEAR-WISE HIGH-RISK TREND
# ============================================================

print("\n" + "=" * 75)
print("HIGH-RISK TREND")
print("=" * 75)

high_risk_trend = (
    future_df[
        future_df["RISK_CATEGORY"] == "HIGH"
    ]
    .groupby("YEAR")
    .size()
    .reset_index(
        name="HIGH_RISK_STATES"
    )
)

print(high_risk_trend.to_string(index=False))

# ============================================================
# 16. 2030 TOP STATES
# ============================================================

print("\n" + "=" * 75)
print("TOP 10 PREDICTED STATES - 2030")
print("=" * 75)

top_2030 = (
    df_2030
    .sort_values(
        "PREDICTED_CRIME_SCORE",
        ascending=False
    )
    .head(10)
)

print(
    top_2030[
        [
            "STATE",
            "PREDICTED_CRIME_SCORE",
            "CRIME_SEVERITY_SCORE",
            "RISK_CATEGORY"
        ]
    ].to_string(index=False)
)

# ============================================================
# 17. FINAL MODEL RESULTS
# ============================================================

print("\n" + "=" * 75)
print("FINAL MODEL RESULTS")
print("=" * 75)

print("\nModel:")
print("Linear Regression")

print("\nHistorical training period:")
print("2001 - 2021")

print("\n2022 validation:")
print("MAE  = 2065.0629")
print("RMSE = 3390.506")
print("R²   = 0.9543")

print("\nFuture prediction:")
print("2023 - 2030")

print("\nStates:")
print("35")

print("\nFuture records:")
print("280")

# ============================================================
# 18. SAVE VALIDATION REPORT
# ============================================================

validation_summary = {
    "MODEL": "Linear Regression",
    "TRAINING_PERIOD": "2001-2021",
    "VALIDATION_YEAR": 2022,
    "MAE_2022": 2065.0629,
    "RMSE_2022": 3390.506,
    "R2_2022": 0.9543,
    "FUTURE_PERIOD": "2023-2030",
    "STATES": 35,
    "FUTURE_RECORDS": 280,
    "LOW_RISK_RECORDS": int(risk_distribution["LOW"]),
    "MODERATE_RISK_RECORDS": int(risk_distribution["MODERATE"]),
    "HIGH_RISK_RECORDS": int(risk_distribution["HIGH"]),
    "RISK_MISMATCHES": int(risk_mismatches),
    "DUPLICATE_STATE_YEAR_RECORDS": int(duplicates),
    "MAX_RECURSIVE_DIFFERENCE": (
        float(max_difference)
        if not pd.isna(max_difference)
        else 0
    )
}

validation_df = pd.DataFrame(
    [validation_summary]
)

validation_df.to_csv(
    os.path.join(
        OUTPUT_FOLDER,
        "FINAL_METHODOLOGY_VALIDATION_REPORT.csv"
    ),
    index=False
)

# ============================================================
# 19. SAVE HIGH-RISK TREND
# ============================================================

high_risk_trend.to_csv(
    os.path.join(
        OUTPUT_FOLDER,
        "HIGH_RISK_TREND_VALIDATION.csv"
    ),
    index=False
)

# ============================================================
# 20. FINAL MESSAGE
# ============================================================

print("\n" + "=" * 75)
print("STEP 18 COMPLETED")
print("=" * 75)

print("\n✓ Dataset structure checked")
print("✓ Future years checked")
print("✓ State coverage checked")
print("✓ Missing values checked")
print("✓ Duplicate records checked")
print("✓ Recursive previous-year feature checked")
print("✓ Risk thresholds checked")
print("✓ 2030 results checked")
print("✓ Final model metrics recorded")

print("\nValidation report saved:")
print(
    os.path.join(
        OUTPUT_FOLDER,
        "FINAL_METHODOLOGY_VALIDATION_REPORT.csv"
    )
)

print("\nOutput folder:")
print(OUTPUT_FOLDER)

input("\nPress Enter to exit...")