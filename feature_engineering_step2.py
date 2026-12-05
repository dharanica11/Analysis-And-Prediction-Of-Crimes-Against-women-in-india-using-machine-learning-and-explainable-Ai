import pandas as pd
import numpy as np

print("=" * 70)
print("STEP 2 - FIXING FEATURE ENGINEERING")
print("=" * 70)

# ---------------------------------------------------------
# 1. LOAD DATA
# ---------------------------------------------------------

file = r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)\COMPLETE_DISTRICT_DATA.csv"

df = pd.read_csv(file)

print("\n✓ Dataset loaded")
print("Rows:", len(df))
print("Columns:", len(df.columns))


# ---------------------------------------------------------
# 2. SORT BY STATE, DISTRICT AND YEAR
# ---------------------------------------------------------

df = df.sort_values(
    by=["STATE", "DISTRICT", "YEAR"]
).reset_index(drop=True)


# ---------------------------------------------------------
# 3. PREVIOUS YEAR CRIME
# ---------------------------------------------------------

df["PREVIOUS_YEAR_CRIME"] = (
    df.groupby(["STATE", "DISTRICT"])["COMMON_CRIME_SCORE"]
    .shift(1)
)

df["PREVIOUS_YEAR_CRIME"] = (
    df["PREVIOUS_YEAR_CRIME"].fillna(0)
)


# ---------------------------------------------------------
# 4. CRIME GROWTH RATE
# ---------------------------------------------------------

previous = (
    df.groupby(["STATE", "DISTRICT"])["COMMON_CRIME_SCORE"]
    .shift(1)
)

df["CRIME_GROWTH_RATE"] = np.where(
    previous > 0,
    (
        (df["COMMON_CRIME_SCORE"] - previous)
        / previous
    ) * 100,
    0
)

df["CRIME_GROWTH_RATE"] = (
    df["CRIME_GROWTH_RATE"]
    .replace([np.inf, -np.inf], 0)
    .fillna(0)
)


# ---------------------------------------------------------
# 5. PREVIOUS 3-YEAR AVERAGE
# ---------------------------------------------------------
# IMPORTANT:
# We shift by 1 BEFORE calculating the rolling average.
#
# Therefore the current year's crime score is NOT included.
# This prevents target leakage.

previous_crime = (
    df.groupby(["STATE", "DISTRICT"])["COMMON_CRIME_SCORE"]
    .shift(1)
)

df["PREVIOUS_3_YEAR_AVG"] = (
    previous_crime
    .groupby(
        [df["STATE"], df["DISTRICT"]]
    )
    .transform(
        lambda x: x.rolling(
            window=3,
            min_periods=1
        ).mean()
    )
)

df["PREVIOUS_3_YEAR_AVG"] = (
    df["PREVIOUS_3_YEAR_AVG"].fillna(0)
)


# ---------------------------------------------------------
# 6. DISPLAY RESULTS
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("NEW FEATURES")
print("=" * 70)

print("""
1. PREVIOUS_YEAR_CRIME
2. CRIME_GROWTH_RATE
3. PREVIOUS_3_YEAR_AVG
""")


# ---------------------------------------------------------
# 7. SHOW SAMPLE
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("SAMPLE RESULT")
print("=" * 70)

sample = df[
    [
        "STATE",
        "DISTRICT",
        "YEAR",
        "COMMON_CRIME_SCORE",
        "PREVIOUS_YEAR_CRIME",
        "CRIME_GROWTH_RATE",
        "PREVIOUS_3_YEAR_AVG"
    ]
].head(20)

print(sample.to_string(index=False))


# ---------------------------------------------------------
# 8. SAVE DATASET
# ---------------------------------------------------------

output = r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)\FEATURE_ENGINEERED_NO_LEAKAGE.csv"

df.to_csv(
    output,
    index=False
)

print("\n" + "=" * 70)
print("STEP 2 COMPLETED")
print("=" * 70)

print("\n✓ Target leakage removed")
print("✓ Previous-year crime feature created")
print("✓ Crime growth feature created")
print("✓ Previous 3-year average created")

print("\nOutput file:")
print(output)

input("\nPress Enter to exit...")