import pandas as pd
import matplotlib.pyplot as plt
import os

print("=" * 70)
print("STEP 4 - EXPLORATORY DATA ANALYSIS")
print("ANALYSIS OF CRIME AGAINST WOMEN")
print("=" * 70)


# ============================================================
# 1. FILE PATH
# ============================================================

input_file = "COMPLETE_DISTRICT_DATA.csv"

output_folder = "EDA_RESULTS"

os.makedirs(output_folder, exist_ok=True)


# ============================================================
# 2. LOAD DATA
# ============================================================

print("\nLoading complete district dataset...")

if not os.path.exists(input_file):
    print("\nERROR: COMPLETE_DISTRICT_DATA.csv not found!")
    print("Expected location:")
    print(os.path.abspath(input_file))
    input("Press Enter to exit...")
    raise SystemExit

df = pd.read_csv(input_file)

print("✓ Dataset loaded successfully")


# ============================================================
# 3. BASIC INFORMATION
# ============================================================

print("\n" + "=" * 70)
print("BASIC DATASET INFORMATION")
print("=" * 70)

print("\nRows:", len(df))
print("Columns:", len(df.columns))

print("\nColumn names:")

for col in df.columns:
    print("-", col)


# ============================================================
# 4. DATA TYPES
# ============================================================

print("\n" + "=" * 70)
print("DATA TYPES")
print("=" * 70)

print(df.dtypes)


# ============================================================
# 5. MISSING VALUES
# ============================================================

print("\n" + "=" * 70)
print("MISSING VALUES")
print("=" * 70)

missing = df.isnull().sum()

print(missing)


# ============================================================
# 6. YEARS
# ============================================================

print("\n" + "=" * 70)
print("YEAR ANALYSIS")
print("=" * 70)

print("\nYears available:")

print(
    sorted(
        df["YEAR"].unique()
    )
)


# ============================================================
# 7. STATES AND DISTRICTS
# ============================================================

print("\nNumber of states:")

print(
    df["STATE"].nunique()
)

print("\nNumber of districts:")

print(
    df["DISTRICT"].nunique()
)


# ============================================================
# 8. CRIME COLUMNS
# ============================================================

crime_columns = [
    "RAPE",
    "KIDNAPPING_ABDUCTION",
    "DOWRY_DEATHS",
    "ASSAULT",
    "INSULT",
    "CRUELTY",
    "IMPORTATION"
]


# ============================================================
# 9. DESCRIPTIVE STATISTICS
# ============================================================

print("\n" + "=" * 70)
print("DESCRIPTIVE STATISTICS")
print("=" * 70)

print(
    df[crime_columns + ["COMMON_CRIME_SCORE"]].describe()
)


# Save statistics

statistics = df[
    crime_columns + ["COMMON_CRIME_SCORE"]
].describe()

statistics.to_csv(
    os.path.join(
        output_folder,
        "descriptive_statistics.csv"
    )
)


# ============================================================
# 10. TOTAL CRIME BY YEAR
# ============================================================

yearly_crime = (
    df.groupby("YEAR")["COMMON_CRIME_SCORE"]
    .sum()
    .reset_index()
)

print("\n" + "=" * 70)
print("TOTAL CRIME SCORE BY YEAR")
print("=" * 70)

print(yearly_crime)


# Save

yearly_crime.to_csv(
    os.path.join(
        output_folder,
        "yearly_crime_trend.csv"
    ),
    index=False
)


# ============================================================
# 11. PLOT YEARLY CRIME TREND
# ============================================================

plt.figure(figsize=(12, 6))

plt.plot(
    yearly_crime["YEAR"],
    yearly_crime["COMMON_CRIME_SCORE"],
    marker="o"
)

plt.title(
    "Year-wise Crime Against Women Trend"
)

plt.xlabel("Year")

plt.ylabel(
    "Total Common Crime Score"
)

plt.grid(True)

plt.tight_layout()

plt.savefig(
    os.path.join(
        output_folder,
        "yearly_crime_trend.png"
    )
)

plt.show()


# ============================================================
# 12. CRIME TYPE TOTALS
# ============================================================

crime_totals = (
    df[crime_columns]
    .sum()
    .sort_values(
        ascending=False
    )
)

print("\n" + "=" * 70)
print("TOTAL CRIME BY CATEGORY")
print("=" * 70)

print(crime_totals)


crime_totals.to_csv(
    os.path.join(
        output_folder,
        "crime_category_totals.csv"
    )
)


# ============================================================
# 13. CRIME CATEGORY BAR CHART
# ============================================================

plt.figure(figsize=(12, 7))

crime_totals.plot(
    kind="bar"
)

plt.title(
    "Total Crimes by Crime Category"
)

plt.xlabel("Crime Category")

plt.ylabel("Total Cases")

plt.xticks(
    rotation=45,
    ha="right"
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        output_folder,
        "crime_category_totals.png"
    )
)

plt.show()


# ============================================================
# 14. HIGHEST CRIME STATES
# ============================================================

state_crime = (
    df.groupby("STATE")["COMMON_CRIME_SCORE"]
    .sum()
    .sort_values(
        ascending=False
    )
)

print("\n" + "=" * 70)
print("TOP 15 STATES BY TOTAL CRIME SCORE")
print("=" * 70)

print(
    state_crime.head(15)
)


state_crime.to_csv(
    os.path.join(
        output_folder,
        "state_crime_totals.csv"
    )
)


# ============================================================
# 15. TOP 15 STATE GRAPH
# ============================================================

plt.figure(figsize=(12, 7))

state_crime.head(15).sort_values().plot(
    kind="barh"
)

plt.title(
    "Top 15 States by Crime Score"
)

plt.xlabel(
    "Total Crime Score"
)

plt.ylabel("State")

plt.tight_layout()

plt.savefig(
    os.path.join(
        output_folder,
        "top_15_states.png"
    )
)

plt.show()


# ============================================================
# 16. HIGHEST CRIME DISTRICTS
# ============================================================

district_crime = (
    df.groupby(
        ["STATE", "DISTRICT"]
    )["COMMON_CRIME_SCORE"]
    .sum()
    .sort_values(
        ascending=False
    )
)

print("\n" + "=" * 70)
print("TOP 20 DISTRICTS BY TOTAL CRIME SCORE")
print("=" * 70)

print(
    district_crime.head(20)
)


district_crime.to_csv(
    os.path.join(
        output_folder,
        "district_crime_totals.csv"
    )
)


# ============================================================
# 17. CORRELATION
# ============================================================

print("\n" + "=" * 70)
print("CORRELATION BETWEEN CRIME TYPES")
print("=" * 70)

correlation = df[
    crime_columns
].corr()

print(correlation.round(2))


correlation.to_csv(
    os.path.join(
        output_folder,
        "crime_correlation.csv"
    )
)


# ============================================================
# 18. CORRELATION HEATMAP
# ============================================================

plt.figure(figsize=(10, 8))

plt.imshow(
    correlation,
    aspect="auto"
)

plt.colorbar()

plt.xticks(
    range(len(correlation.columns)),
    correlation.columns,
    rotation=45,
    ha="right"
)

plt.yticks(
    range(len(correlation.columns)),
    correlation.columns
)

plt.title(
    "Correlation Between Crime Categories"
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        output_folder,
        "crime_correlation_heatmap.png"
    )
)

plt.show()


# ============================================================
# 19. REAL VS SYNTHETIC DATA
# ============================================================

print("\n" + "=" * 70)
print("REAL VS SYNTHETIC DATA")
print("=" * 70)

source_counts = (
    df["DATA_SOURCE"]
    .value_counts()
)

print(source_counts)


source_counts.to_csv(
    os.path.join(
        output_folder,
        "real_vs_synthetic.csv"
    )
)


# ============================================================
# 20. REAL VS SYNTHETIC GRAPH
# ============================================================

plt.figure(figsize=(7, 6))

source_counts.plot(
    kind="bar"
)

plt.title(
    "Real vs Synthetic Dataset Records"
)

plt.xlabel("Data Source")

plt.ylabel("Number of Records")

plt.xticks(
    rotation=0
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        output_folder,
        "real_vs_synthetic.png"
    )
)

plt.show()


# ============================================================
# 21. AVERAGE CRIME SCORE BY YEAR
# ============================================================

average_yearly = (
    df.groupby("YEAR")[
        "COMMON_CRIME_SCORE"
    ]
    .mean()
    .reset_index()
)

print("\n" + "=" * 70)
print("AVERAGE CRIME SCORE BY YEAR")
print("=" * 70)

print(average_yearly)


average_yearly.to_csv(
    os.path.join(
        output_folder,
        "average_crime_by_year.csv"
    ),
    index=False
)


# ============================================================
# 22. HIGHEST SINGLE RECORDS
# ============================================================

print("\n" + "=" * 70)
print("TOP 10 HIGHEST CRIME RECORDS")
print("=" * 70)

top_records = df.sort_values(
    "COMMON_CRIME_SCORE",
    ascending=False
).head(10)

print(
    top_records[
        [
            "STATE",
            "DISTRICT",
            "YEAR",
            "COMMON_CRIME_SCORE",
            "DATA_SOURCE"
        ]
    ]
)


# ============================================================
# 23. SAVE TOP RECORDS
# ============================================================

top_records[
    [
        "STATE",
        "DISTRICT",
        "YEAR",
        "COMMON_CRIME_SCORE",
        "DATA_SOURCE"
    ]
].to_csv(
    os.path.join(
        output_folder,
        "top_10_crime_records.csv"
    ),
    index=False
)


# ============================================================
# 24. FINAL MESSAGE
# ============================================================

print("\n" + "=" * 70)
print("EDA COMPLETED SUCCESSFULLY")
print("=" * 70)

print("\nAll EDA results have been saved inside:")

print(
    os.path.abspath(output_folder)
)

print("\nFiles created:")

for file in os.listdir(output_folder):
    print("✓", file)

print("\nNext step after checking these results:")
print("ML FEATURE ENGINEERING + RISK LABEL CREATION")

print("=" * 70)

input("\nPress Enter to exit...")