import os
import pandas as pd
import matplotlib.pyplot as plt

print("=" * 70)
print("STEP 17 - FUTURE RISK ANALYSIS AND VISUALIZATION")
print("=" * 70)

# ============================================================
# 1. FILE PATHS
# ============================================================

INPUT_FILE = r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)\ML\STEP16\FUTURE_RISK_CATEGORIZATION\FUTURE_RISK_CATEGORIES_2023_2030.csv"

OUTPUT_FOLDER = r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)\ML\STEP17\FUTURE_RISK_ANALYSIS"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

# ============================================================
# 2. CHECK INPUT FILE
# ============================================================

print("\nChecking Step 16 output file...")

if not os.path.exists(INPUT_FILE):
    print("✗ Input file not found!")
    print(INPUT_FILE)
    input("\nPress Enter to exit...")
    exit()

print("✓ Future risk dataset found")

# ============================================================
# 3. LOAD DATA
# ============================================================

print("\nLoading future risk dataset...")

df = pd.read_csv(INPUT_FILE)

print("✓ Dataset loaded")
print("Rows:", len(df))
print("Columns:", len(df.columns))

print("\nColumns available:")
for column in df.columns:
    print("-", column)

# ============================================================
# 4. CHECK REQUIRED COLUMNS
# ============================================================

required_columns = [
    "STATE",
    "YEAR",
    "PREDICTED_CRIME_SCORE",
    "CRIME_SEVERITY_SCORE",
    "RISK_CATEGORY"
]

print("\nChecking required columns...")

for column in required_columns:
    if column in df.columns:
        print("✓", column)
    else:
        print("✗ Missing:", column)
        input("\nPress Enter to exit...")
        exit()

# ============================================================
# 5. BASIC ANALYSIS
# ============================================================

print("\n" + "=" * 70)
print("BASIC FUTURE PREDICTION ANALYSIS")
print("=" * 70)

print("\nYears:")
print(sorted(df["YEAR"].unique()))

print("\nStates:")
print(df["STATE"].nunique())

print("\nTotal records:")
print(len(df))

# ============================================================
# 6. YEAR-WISE CRIME PREDICTION
# ============================================================

year_summary = (
    df.groupby("YEAR")["PREDICTED_CRIME_SCORE"]
    .agg(["mean", "sum", "min", "max"])
    .reset_index()
)

print("\nYear-wise predicted crime:")
print(year_summary.to_string(index=False))

year_summary.to_csv(
    os.path.join(OUTPUT_FOLDER, "YEAR_WISE_CRIME_PREDICTION_SUMMARY.csv"),
    index=False
)

# ============================================================
# 7. RISK CATEGORY DISTRIBUTION
# ============================================================

risk_distribution = (
    df["RISK_CATEGORY"]
    .value_counts()
    .reindex(["LOW", "MODERATE", "HIGH"], fill_value=0)
)

print("\nOverall risk distribution:")
print(risk_distribution)

risk_distribution_df = risk_distribution.reset_index()
risk_distribution_df.columns = ["RISK_CATEGORY", "COUNT"]

risk_distribution_df.to_csv(
    os.path.join(OUTPUT_FOLDER, "OVERALL_RISK_DISTRIBUTION.csv"),
    index=False
)

# ============================================================
# 8. YEAR-WISE RISK DISTRIBUTION
# ============================================================

year_risk = pd.crosstab(
    df["YEAR"],
    df["RISK_CATEGORY"]
)

for category in ["LOW", "MODERATE", "HIGH"]:
    if category not in year_risk.columns:
        year_risk[category] = 0

year_risk = year_risk[["LOW", "MODERATE", "HIGH"]]

print("\nYear-wise risk distribution:")
print(year_risk)

year_risk.to_csv(
    os.path.join(OUTPUT_FOLDER, "YEAR_WISE_RISK_DISTRIBUTION.csv")
)

# ============================================================
# 9. 2030 ANALYSIS
# ============================================================

df_2030 = df[df["YEAR"] == 2030].copy()

df_2030 = df_2030.sort_values(
    "PREDICTED_CRIME_SCORE",
    ascending=False
)

print("\n" + "=" * 70)
print("2030 STATE-WISE PREDICTIONS")
print("=" * 70)

print(
    df_2030[
        [
            "STATE",
            "PREDICTED_CRIME_SCORE",
            "CRIME_SEVERITY_SCORE",
            "RISK_CATEGORY"
        ]
    ].to_string(index=False)
)

df_2030.to_csv(
    os.path.join(OUTPUT_FOLDER, "2030_COMPLETE_ANALYSIS.csv"),
    index=False
)

# ============================================================
# 10. TOP 10 STATES IN 2030
# ============================================================

top_10_2030 = df_2030.head(10)

print("\nTop 10 predicted states for 2030:")
print(
    top_10_2030[
        ["STATE", "PREDICTED_CRIME_SCORE", "RISK_CATEGORY"]
    ].to_string(index=False)
)

top_10_2030.to_csv(
    os.path.join(OUTPUT_FOLDER, "TOP_10_STATES_2030.csv"),
    index=False
)

# ============================================================
# 11. HIGH-RISK STATES IN 2030
# ============================================================

high_risk_2030 = df_2030[
    df_2030["RISK_CATEGORY"] == "HIGH"
].copy()

print("\n2030 HIGH-RISK STATES:")
print(
    high_risk_2030[
        ["STATE", "PREDICTED_CRIME_SCORE", "CRIME_SEVERITY_SCORE"]
    ].to_string(index=False)
)

high_risk_2030.to_csv(
    os.path.join(OUTPUT_FOLDER, "HIGH_RISK_STATES_2030.csv"),
    index=False
)

# ============================================================
# 12. HIGH-RISK STATE COUNT BY YEAR
# ============================================================

high_risk_count = (
    df[df["RISK_CATEGORY"] == "HIGH"]
    .groupby("YEAR")
    .size()
    .reset_index(name="HIGH_RISK_STATE_COUNT")
)

print("\nHigh-risk state count by year:")
print(high_risk_count.to_string(index=False))

high_risk_count.to_csv(
    os.path.join(OUTPUT_FOLDER, "HIGH_RISK_COUNT_BY_YEAR.csv"),
    index=False
)

# ============================================================
# 13. VISUALIZATION 1
# YEAR-WISE PREDICTED CRIME
# ============================================================

plt.figure(figsize=(10, 6))

plt.plot(
    year_summary["YEAR"],
    year_summary["mean"],
    marker="o"
)

plt.title("Average Predicted Crime Score: 2023–2030")
plt.xlabel("Year")
plt.ylabel("Average Predicted Crime Score")
plt.xticks(year_summary["YEAR"])
plt.grid(True)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_FOLDER,
        "01_AVERAGE_PREDICTED_CRIME_2023_2030.png"
    ),
    dpi=300
)

plt.close()

print("\n✓ Visualization 1 saved")

# ============================================================
# 14. VISUALIZATION 2
# RISK DISTRIBUTION
# ============================================================

plt.figure(figsize=(8, 6))

plt.bar(
    risk_distribution.index,
    risk_distribution.values
)

plt.title("Overall Future Risk Distribution (2023–2030)")
plt.xlabel("Risk Category")
plt.ylabel("Number of Records")

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_FOLDER,
        "02_OVERALL_RISK_DISTRIBUTION.png"
    ),
    dpi=300
)

plt.close()

print("✓ Visualization 2 saved")

# ============================================================
# 15. VISUALIZATION 3
# YEAR-WISE RISK CATEGORIES
# ============================================================

plt.figure(figsize=(10, 6))

plt.plot(
    year_risk.index,
    year_risk["LOW"],
    marker="o",
    label="LOW"
)

plt.plot(
    year_risk.index,
    year_risk["MODERATE"],
    marker="o",
    label="MODERATE"
)

plt.plot(
    year_risk.index,
    year_risk["HIGH"],
    marker="o",
    label="HIGH"
)

plt.title("Year-wise Risk Category Distribution")
plt.xlabel("Year")
plt.ylabel("Number of States")
plt.xticks(year_risk.index)
plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_FOLDER,
        "03_YEAR_WISE_RISK_DISTRIBUTION.png"
    ),
    dpi=300
)

plt.close()

print("✓ Visualization 3 saved")

# ============================================================
# 16. VISUALIZATION 4
# TOP 10 STATES IN 2030
# ============================================================

plt.figure(figsize=(10, 7))

plt.barh(
    top_10_2030["STATE"][::-1],
    top_10_2030["PREDICTED_CRIME_SCORE"][::-1]
)

plt.title("Top 10 Predicted Crime States - 2030")
plt.xlabel("Predicted Crime Score")
plt.ylabel("State")

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_FOLDER,
        "04_TOP_10_STATES_2030.png"
    ),
    dpi=300
)

plt.close()

print("✓ Visualization 4 saved")

# ============================================================
# 17. VISUALIZATION 5
# HIGH-RISK STATE COUNT
# ============================================================

plt.figure(figsize=(10, 6))

plt.plot(
    high_risk_count["YEAR"],
    high_risk_count["HIGH_RISK_STATE_COUNT"],
    marker="o"
)

plt.title("Increase in High-Risk States: 2023–2030")
plt.xlabel("Year")
plt.ylabel("Number of High-Risk States")
plt.xticks(high_risk_count["YEAR"])
plt.grid(True)

plt.tight_layout()

plt.savefig(
    os.path.join(
        OUTPUT_FOLDER,
        "05_HIGH_RISK_STATE_TREND.png"
    ),
    dpi=300
)

plt.close()

print("✓ Visualization 5 saved")

# ============================================================
# 18. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 70)
print("STEP 17 COMPLETED")
print("=" * 70)

print("\nFuture period: 2023 - 2030")
print("States:", df["STATE"].nunique())
print("Total records:", len(df))

print("\nOverall risk distribution:")
print(risk_distribution)

print("\n2030 HIGH-RISK STATES:", len(high_risk_2030))

print("\nTop 5 predicted states in 2030:")

for i, row in df_2030.head(5).iterrows():
    print(
        f"{row['STATE']} : "
        f"{row['PREDICTED_CRIME_SCORE']:.2f} "
        f"({row['RISK_CATEGORY']})"
    )

print("\nOutput folder:")
print(OUTPUT_FOLDER)

print("\nGenerated visualizations:")
print("1. Average predicted crime 2023-2030")
print("2. Overall risk distribution")
print("3. Year-wise risk distribution")
print("4. Top 10 states in 2030")
print("5. High-risk state trend")

print("\n✓ Future risk analysis completed")
print("✓ Visualization files generated")

input("\nPress Enter to exit...")