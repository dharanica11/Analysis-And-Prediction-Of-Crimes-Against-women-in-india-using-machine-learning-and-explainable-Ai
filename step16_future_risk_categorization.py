import os
import pandas as pd
import numpy as np

# ==============================================================
# STEP 16 - FUTURE RISK CATEGORIZATION
# 2023-2030 LOW / MODERATE / HIGH RISK
# ==============================================================

print("=" * 70)
print("STEP 16 - FUTURE RISK CATEGORIZATION")
print("=" * 70)


# ==============================================================
# 1. FILE PATHS
# ==============================================================

BASE_PATH = r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)\ML"

FUTURE_FILE = os.path.join(
    BASE_PATH,
    "STEP15",
    "FUTURE_PREDICTIONS",
    "FUTURE_PREDICTIONS_2023_2030.csv"
)

REAL_2022_FILE = os.path.join(
    BASE_PATH,
    "STEP13",
    "STATE_MATCHING",
    "2022_REAL_DATA_WITH_STATE_MATCHING.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_PATH,
    "STEP16",
    "FUTURE_RISK_CATEGORIZATION"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

RISK_RESULTS_FILE = os.path.join(
    OUTPUT_DIR,
    "FUTURE_RISK_CATEGORIES_2023_2030.csv"
)

YEAR_SUMMARY_FILE = os.path.join(
    OUTPUT_DIR,
    "YEAR_WISE_RISK_SUMMARY.csv"
)

FINAL_2030_FILE = os.path.join(
    OUTPUT_DIR,
    "FINAL_2030_RISK_CATEGORIES.csv"
)

STATE_SUMMARY_FILE = os.path.join(
    OUTPUT_DIR,
    "STATE_WISE_FUTURE_RISK_SUMMARY.csv"
)


# ==============================================================
# 2. CHECK INPUT FILES
# ==============================================================

print("\nChecking future prediction dataset...")

if not os.path.exists(FUTURE_FILE):
    print("✗ Future prediction dataset not found!")
    print(FUTURE_FILE)
    input("\nPress Enter to exit...")
    raise SystemExit

print("✓ Future prediction dataset found")


print("\nChecking real 2022 reference dataset...")

if not os.path.exists(REAL_2022_FILE):
    print("✗ Real 2022 reference dataset not found!")
    print(REAL_2022_FILE)
    input("\nPress Enter to exit...")
    raise SystemExit

print("✓ Real 2022 reference dataset found")


# ==============================================================
# 3. LOAD DATA
# ==============================================================

print("\nLoading future predictions...")

future_df = pd.read_csv(FUTURE_FILE)

print("✓ Future dataset loaded")
print("Rows:", len(future_df))
print("Columns:", len(future_df.columns))


print("\nLoading real 2022 reference data...")

real_2022 = pd.read_csv(REAL_2022_FILE)

print("✓ 2022 reference dataset loaded")
print("Rows:", len(real_2022))


# ==============================================================
# 4. REQUIRED COLUMNS
# ==============================================================

future_required = [
    "STATE",
    "YEAR",
    "CRUELTY",
    "RAPE",
    "ASSAULT",
    "KIDNAPPING_ABDUCTION",
    "PREDICTED_CRIME_SCORE"
]

reference_required = [
    "CRUELTY",
    "RAPE",
    "ASSAULT",
    "KIDNAPPING_ABDUCTION"
]


print("\nChecking future prediction columns...")

for col in future_required:
    if col not in future_df.columns:
        print("✗ Missing column:", col)
        raise SystemExit

    print("✓", col)


print("\nChecking 2022 reference columns...")

for col in reference_required:
    if col not in real_2022.columns:
        print("✗ Missing column:", col)
        raise SystemExit

    print("✓", col)


# ==============================================================
# 5. CHECK YEARS
# ==============================================================

print("\nChecking future years...")

years = sorted(future_df["YEAR"].unique())

print("Years:", years)

expected_years = list(range(2023, 2031))

if years != expected_years:
    print("⚠ WARNING: Expected years 2023-2030")
else:
    print("✓ All years 2023-2030 available")


# ==============================================================
# 6. PREPARE NUMERIC FEATURES
# ==============================================================

features = [
    "CRUELTY",
    "RAPE",
    "ASSAULT",
    "KIDNAPPING_ABDUCTION"
]

for col in features:
    future_df[col] = pd.to_numeric(
        future_df[col],
        errors="coerce"
    )

    real_2022[col] = pd.to_numeric(
        real_2022[col],
        errors="coerce"
    )


# ==============================================================
# 7. CHECK MISSING VALUES
# ==============================================================

print("\nChecking missing future feature values...")

missing = future_df[features].isnull().sum()

print(missing)

if missing.sum() > 0:

    print("\n⚠ Missing values found")

    future_df = future_df.dropna(
        subset=features
    ).copy()

    print(
        "Rows after removing missing values:",
        len(future_df)
    )

else:
    print("✓ No missing future feature values")


# ==============================================================
# 8. FIND 2022 REFERENCE MAXIMUM VALUES
# ==============================================================

print("\nCalculating 2022 reference maximum values...")

reference_max = {}

for feature in features:

    reference_max[feature] = real_2022[
        feature
    ].max()

    print(
        feature,
        ":",
        reference_max[feature]
    )


# ==============================================================
# 9. CREATE NORMALIZED FEATURE SCORES
# ==============================================================

print("\nCreating future feature severity scores...")

for feature in features:

    score_column = feature + "_SCORE"

    max_value = reference_max[feature]

    if max_value == 0:
        future_df[score_column] = 0

    else:

        future_df[score_column] = (
            future_df[feature] /
            max_value
        ) * 100


# ==============================================================
# 10. CALCULATE CRIME SEVERITY SCORE
# ==============================================================

score_columns = [
    "RAPE_SCORE",
    "KIDNAPPING_ABDUCTION_SCORE",
    "CRUELTY_SCORE",
    "ASSAULT_SCORE"
]

future_df["CRIME_SEVERITY_SCORE"] = (
    future_df[score_columns]
    .mean(axis=1)
)


# ==============================================================
# 11. CREATE RISK CATEGORIES
# ==============================================================

print("\nCreating future risk categories...")

def assign_risk(score):

    if score >= 60:
        return "HIGH"

    elif score >= 30:
        return "MODERATE"

    else:
        return "LOW"


future_df["RISK_CATEGORY"] = (
    future_df["CRIME_SEVERITY_SCORE"]
    .apply(assign_risk)
)


print("✓ Risk categories created")


# ==============================================================
# 12. DISPLAY SAMPLE RESULTS
# ==============================================================

print("\nSample future risk predictions:")

display_columns = [
    "STATE",
    "YEAR",
    "PREDICTED_CRIME_SCORE",
    "CRIME_SEVERITY_SCORE",
    "RISK_CATEGORY"
]

print(
    future_df[
        display_columns
    ].head(20).to_string(index=False)
)


# ==============================================================
# 13. RISK CATEGORY DISTRIBUTION
# ==============================================================

print("\nOverall future risk distribution:")

risk_distribution = (
    future_df["RISK_CATEGORY"]
    .value_counts()
)

print(risk_distribution)


# ==============================================================
# 14. YEAR-WISE RISK SUMMARY
# ==============================================================

print("\nCreating year-wise risk summary...")

year_summary = (
    future_df
    .groupby(
        ["YEAR", "RISK_CATEGORY"]
    )
    .size()
    .unstack(
        fill_value=0
    )
    .reset_index()
)


for category in [
    "LOW",
    "MODERATE",
    "HIGH"
]:

    if category not in year_summary.columns:
        year_summary[category] = 0


year_summary = year_summary[
    [
        "YEAR",
        "LOW",
        "MODERATE",
        "HIGH"
    ]
]


print("\nYear-wise risk distribution:")

print(
    year_summary.to_string(
        index=False
    )
)


# ==============================================================
# 15. FINAL 2030 RISK CATEGORIES
# ==============================================================

print("\nCreating final 2030 risk results...")

final_2030 = future_df[
    future_df["YEAR"] == 2030
].copy()


final_2030 = final_2030.sort_values(
    by="PREDICTED_CRIME_SCORE",
    ascending=False
)


print("\n2030 risk categories:")

print(
    final_2030[
        display_columns
    ].to_string(index=False)
)


# ==============================================================
# 16. STATE-WISE FUTURE RISK SUMMARY
# ==============================================================

print("\nCreating state-wise future risk summary...")

state_summary = (
    future_df
    .groupby("STATE")
    .agg(
        AVERAGE_PREDICTED_CRIME=(
            "PREDICTED_CRIME_SCORE",
            "mean"
        ),
        MAX_PREDICTED_CRIME=(
            "PREDICTED_CRIME_SCORE",
            "max"
        ),
        AVERAGE_SEVERITY_SCORE=(
            "CRIME_SEVERITY_SCORE",
            "mean"
        )
    )
    .reset_index()
)


state_summary["OVERALL_RISK"] = (
    state_summary[
        "AVERAGE_SEVERITY_SCORE"
    ].apply(assign_risk)
)


state_summary = state_summary.sort_values(
    by="MAX_PREDICTED_CRIME",
    ascending=False
)


# ==============================================================
# 17. SAVE COMPLETE RESULTS
# ==============================================================

future_df.to_csv(
    RISK_RESULTS_FILE,
    index=False
)

print(
    "\n✓ Complete future risk results saved"
)

print(
    "File:",
    RISK_RESULTS_FILE
)


year_summary.to_csv(
    YEAR_SUMMARY_FILE,
    index=False
)

print(
    "✓ Year-wise risk summary saved"
)

print(
    "File:",
    YEAR_SUMMARY_FILE
)


final_2030.to_csv(
    FINAL_2030_FILE,
    index=False
)

print(
    "✓ Final 2030 risk categories saved"
)

print(
    "File:",
    FINAL_2030_FILE
)


state_summary.to_csv(
    STATE_SUMMARY_FILE,
    index=False
)

print(
    "✓ State-wise future risk summary saved"
)

print(
    "File:",
    STATE_SUMMARY_FILE
)


# ==============================================================
# 18. FINAL SUMMARY
# ==============================================================

print("\n" + "=" * 70)
print("STEP 16 COMPLETED")
print("=" * 70)

print("\nFuture prediction period:")
print("2023 - 2030")

print(
    "\nTotal future records:",
    len(future_df)
)

print(
    "States:",
    future_df["STATE"].nunique()
)

print(
    "Years:",
    future_df["YEAR"].nunique()
)

print("\nRisk category distribution:")

print(
    future_df[
        "RISK_CATEGORY"
    ].value_counts()
)

print("\nRisk classification thresholds:")

print("LOW      : Severity Score < 30")
print("MODERATE : Severity Score 30 - <60")
print("HIGH     : Severity Score >= 60")

print("\n✓ Future crime predictions converted into risk categories")
print("✓ 2023-2030 risk categories generated")
print("✓ 2030 state-wise risk categories generated")
print("✓ Year-wise risk summary generated")
print("✓ State-wise future risk summary generated")

print("\nNext step:")
print("Analyze future HIGH-RISK states and prepare visualization.")

input("\nPress Enter to exit...")