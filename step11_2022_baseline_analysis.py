import pandas as pd
import numpy as np
import os

print("=" * 70)
print("STEP 11 - 2022 REAL DATA BASELINE ANALYSIS")
print("=" * 70)

# ---------------------------------------------------------
# 1. FILE PATHS
# ---------------------------------------------------------

input_file = r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)\ML\STEP10\REAL_2022_STATE_ML_ANALYSIS.csv"

output_folder = r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)\ML\STEP11"

output_file = os.path.join(
    output_folder,
    "REAL_2022_BASELINE_ANALYSIS.csv"
)

correlation_file = os.path.join(
    output_folder,
    "2022_CORRELATION_RESULTS.csv"
)

# ---------------------------------------------------------
# 2. CHECK FILE
# ---------------------------------------------------------

print("\nChecking 2022 real dataset...")

if not os.path.exists(input_file):
    print("ERROR: Input file not found!")
    print(input_file)
    input("\nPress Enter to exit...")
    raise SystemExit

print("✓ Input file found")

# ---------------------------------------------------------
# 3. LOAD DATA
# ---------------------------------------------------------

print("\nLoading dataset...")

df = pd.read_csv(input_file)

print("✓ Dataset loaded successfully")
print("Rows:", len(df))
print("Columns:", len(df.columns))

# ---------------------------------------------------------
# 4. REQUIRED COLUMNS
# ---------------------------------------------------------

required_columns = [
    "STATE",
    "YEAR",
    "RAPE",
    "KIDNAPPING_ABDUCTION",
    "CRUELTY",
    "ASSAULT",
    "TOTAL_CRIME"
]

print("\nChecking required columns...")

for col in required_columns:

    if col in df.columns:
        print("✓", col)

    else:
        print("✗", col)
        print("\nERROR: Required column missing.")
        input("\nPress Enter to exit...")
        raise SystemExit

# ---------------------------------------------------------
# 5. CHECK DATA
# ---------------------------------------------------------

print("\nChecking missing values...")

print(df[required_columns].isnull().sum())

if df[required_columns].isnull().sum().sum() == 0:
    print("✓ No missing values")

else:
    print("⚠ Missing values found")

    numeric_columns = [
        "RAPE",
        "KIDNAPPING_ABDUCTION",
        "CRUELTY",
        "ASSAULT",
        "TOTAL_CRIME"
    ]

    for col in numeric_columns:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    df[numeric_columns] = (
        df[numeric_columns]
        .fillna(0)
    )

    print("✓ Missing numeric values handled")

# ---------------------------------------------------------
# 6. BASIC INFORMATION
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("2022 DATASET INFORMATION")
print("=" * 70)

print("\nNumber of states / UTs:")
print(df["STATE"].nunique())

print("\nYears:")
print(df["YEAR"].unique())

# ---------------------------------------------------------
# 7. CORRELATION ANALYSIS
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("CORRELATION WITH TOTAL CRIME")
print("=" * 70)

crime_features = [
    "RAPE",
    "KIDNAPPING_ABDUCTION",
    "CRUELTY",
    "ASSAULT"
]

correlation_results = []

for feature in crime_features:

    correlation = df[feature].corr(
        df["TOTAL_CRIME"]
    )

    correlation_results.append({
        "FEATURE": feature,
        "CORRELATION_WITH_TOTAL_CRIME": correlation
    })

correlation_df = pd.DataFrame(
    correlation_results
)

correlation_df = correlation_df.sort_values(
    by="CORRELATION_WITH_TOTAL_CRIME",
    ascending=False
)

print(
    correlation_df.to_string(index=False)
)

# ---------------------------------------------------------
# 8. CREATE STANDARDIZED FEATURE SCORES
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("CREATING 2022 CRIME SEVERITY SCORE")
print("=" * 70)

# We use the four crime indicators.
# Each is converted into a 0-100 relative score.

for feature in crime_features:

    minimum = df[feature].min()
    maximum = df[feature].max()

    if maximum == minimum:

        df[feature + "_SCORE"] = 0

    else:

        df[feature + "_SCORE"] = (
            (df[feature] - minimum)
            /
            (maximum - minimum)
        ) * 100

# Average of four standardized indicators

df["CRIME_SEVERITY_SCORE"] = (
    df["RAPE_SCORE"]
    + df["KIDNAPPING_ABDUCTION_SCORE"]
    + df["CRUELTY_SCORE"]
    + df["ASSAULT_SCORE"]
) / 4

# ---------------------------------------------------------
# 9. CREATE 2022 RISK CATEGORY
# ---------------------------------------------------------

print("\nCreating risk categories...")

def assign_risk(score):

    if score >= 66.67:
        return "HIGH"

    elif score >= 33.33:
        return "MODERATE"

    else:
        return "LOW"


df["RISK_CATEGORY"] = (
    df["CRIME_SEVERITY_SCORE"]
    .apply(assign_risk)
)

print("✓ Risk categories created")

# ---------------------------------------------------------
# 10. TOP 10 STATES
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("TOP 10 STATES BY CRIME SEVERITY")
print("=" * 70)

top_states = (
    df.sort_values(
        by="CRIME_SEVERITY_SCORE",
        ascending=False
    )
    .head(10)
)

print(
    top_states[
        [
            "STATE",
            "TOTAL_CRIME",
            "CRIME_SEVERITY_SCORE",
            "RISK_CATEGORY"
        ]
    ].to_string(index=False)
)

# ---------------------------------------------------------
# 11. LOWEST 10 STATES
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("10 STATES / UTs WITH LOWEST CRIME SEVERITY")
print("=" * 70)

lowest_states = (
    df.sort_values(
        by="CRIME_SEVERITY_SCORE",
        ascending=True
    )
    .head(10)
)

print(
    lowest_states[
        [
            "STATE",
            "TOTAL_CRIME",
            "CRIME_SEVERITY_SCORE",
            "RISK_CATEGORY"
        ]
    ].to_string(index=False)
)

# ---------------------------------------------------------
# 12. RISK DISTRIBUTION
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("2022 RISK CATEGORY DISTRIBUTION")
print("=" * 70)

risk_distribution = (
    df["RISK_CATEGORY"]
    .value_counts()
)

print(risk_distribution)

# ---------------------------------------------------------
# 13. AVERAGE CRIME VALUES
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("2022 AVERAGE CRIME VALUES")
print("=" * 70)

print(
    df[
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
# 14. SAVE CORRELATION RESULTS
# ---------------------------------------------------------

os.makedirs(
    output_folder,
    exist_ok=True
)

correlation_df.to_csv(
    correlation_file,
    index=False
)

print("\n✓ Correlation results saved")

print("File:")
print(correlation_file)

# ---------------------------------------------------------
# 15. SAVE COMPLETE BASELINE DATA
# ---------------------------------------------------------

df.to_csv(
    output_file,
    index=False
)

print("\n✓ 2022 baseline analysis saved")

print("File:")
print(output_file)

# ---------------------------------------------------------
# 16. FINAL SUMMARY
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("STEP 11 COMPLETED")
print("=" * 70)

print("\nDataset:")
print("REAL 2022 STATE-LEVEL DATA")

print("\nStates / UTs:")
print(df["STATE"].nunique())

print("\nFeatures analyzed:")

for feature in crime_features:
    print("✓", feature)

print("\nTarget/reference:")
print("✓ TOTAL_CRIME")

print("\nNew variables:")
print("✓ RAPE_SCORE")
print("✓ KIDNAPPING_ABDUCTION_SCORE")
print("✓ CRUELTY_SCORE")
print("✓ ASSAULT_SCORE")
print("✓ CRIME_SEVERITY_SCORE")
print("✓ RISK_CATEGORY")

print("\nIMPORTANT:")
print(
    "Risk categories are descriptive 2022 state-level categories."
)

print(
    "They are NOT yet the final ML-predicted risk categories."
)

print("\nNext step:")
print("Prepare the final ML model for future prediction.")

input("\nPress Enter to exit...")