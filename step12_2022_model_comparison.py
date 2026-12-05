import pandas as pd
import os

print("=" * 70)
print("STEP 12A - CHECKING 2021 STATE-LEVEL DATA")
print("=" * 70)

input_file = r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)\ML\STEP10\REAL_2022_STATE_ML_ANALYSIS.csv"

historical_file = r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)\COMPLETE_DISTRICT_DATA.csv"

print("\nChecking historical dataset...")

if not os.path.exists(historical_file):
    print("Historical dataset not found:")
    print(historical_file)
    input("\nPress Enter to exit...")
    raise SystemExit

print("✓ Historical dataset found")

df = pd.read_csv(historical_file)

print("\nRows:", len(df))
print("Columns:", len(df.columns))

print("\nColumns available:")
for col in df.columns:
    print("-", col)

print("\nChecking years...")
print(sorted(df["YEAR"].unique()))

print("\nChecking 2021 records...")

df_2021 = df[df["YEAR"] == 2021].copy()

print("2021 rows:", len(df_2021))

if len(df_2021) == 0:
    print("✗ No 2021 records found")
    input("\nPress Enter to exit...")
    raise SystemExit

print("✓ 2021 records found")

print("\nNumber of states:")
print(df_2021["STATE"].nunique())

print("\nNumber of districts:")
print(df_2021["DISTRICT"].nunique())

print("\n2021 records by state:")

state_counts = (
    df_2021
    .groupby("STATE")
    .size()
    .sort_values(ascending=False)
)

print(state_counts.head(20))

print("\nChecking aggregate rows...")

aggregate_values = [
    "TOTAL",
    "TOTAL DISTRICT(S)"
]

aggregate_rows = df_2021[
    df_2021["DISTRICT"]
    .astype(str)
    .str.upper()
    .isin(aggregate_values)
]

print("Aggregate rows:", len(aggregate_rows))

print("\n2021 sample:")

print(
    df_2021[
        [
            "STATE",
            "DISTRICT",
            "YEAR",
            "COMMON_CRIME_SCORE"
        ]
    ].head(20).to_string(index=False)
)

print("\n" + "=" * 70)
print("STEP 12A COMPLETED")
print("=" * 70)

print("\n2021 data is available for further processing.")

input("\nPress Enter to exit...")