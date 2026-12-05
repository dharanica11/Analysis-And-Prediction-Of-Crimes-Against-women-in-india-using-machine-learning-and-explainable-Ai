import pandas as pd
import numpy as np

print("=" * 60)
print("STEP 1 - CREATING BASIC TIME FEATURES")
print("=" * 60)

# 1. Load your complete dataset
file = r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)\COMPLETE_DISTRICT_DATA.csv"

df = pd.read_csv(file)

print("\n✓ Dataset loaded")
print("Rows:", len(df))
print("Columns:", len(df.columns))


# 2. Sort data district-wise and year-wise
df = df.sort_values(
    by=["STATE", "DISTRICT", "YEAR"]
).reset_index(drop=True)


# 3. FEATURE 1: Previous year's crime
df["PREVIOUS_YEAR_CRIME"] = (
    df.groupby(["STATE", "DISTRICT"])["COMMON_CRIME_SCORE"]
    .shift(1)
)

# For the first available year of each district,
# there is no previous year, so we fill it with 0.
df["PREVIOUS_YEAR_CRIME"] = (
    df["PREVIOUS_YEAR_CRIME"].fillna(0)
)


# 4. FEATURE 2: Crime growth rate
previous = (
    df.groupby(["STATE", "DISTRICT"])["COMMON_CRIME_SCORE"]
    .shift(1)
)

df["CRIME_GROWTH_RATE"] = np.where(
    previous > 0,
    ((df["COMMON_CRIME_SCORE"] - previous) / previous) * 100,
    0
)

df["CRIME_GROWTH_RATE"] = (
    df["CRIME_GROWTH_RATE"]
    .replace([np.inf, -np.inf], 0)
    .fillna(0)
)


# 5. FEATURE 3: Three-year rolling average
df["ROLLING_3_YEAR_AVG"] = (
    df.groupby(["STATE", "DISTRICT"])["COMMON_CRIME_SCORE"]
    .transform(
        lambda x: x.rolling(
            window=3,
            min_periods=1
        ).mean()
    )
)


# 6. Show the new features
print("\n" + "=" * 60)
print("NEW FEATURES CREATED")
print("=" * 60)

print("\n1. PREVIOUS_YEAR_CRIME")
print("2. CRIME_GROWTH_RATE")
print("3. ROLLING_3_YEAR_AVG")


# 7. Display sample
print("\n" + "=" * 60)
print("SAMPLE RESULT")
print("=" * 60)

print(
    df[
        [
            "STATE",
            "DISTRICT",
            "YEAR",
            "COMMON_CRIME_SCORE",
            "PREVIOUS_YEAR_CRIME",
            "CRIME_GROWTH_RATE",
            "ROLLING_3_YEAR_AVG"
        ]
    ].head(15)
)


# 8. Save the new dataset
output = r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)\FEATURE_ENGINEERED_STEP1.csv"

df.to_csv(output, index=False)

print("\n" + "=" * 60)
print("STEP 1 COMPLETED")
print("=" * 60)

print("\n✓ 3 new features created")
print("✓ Dataset saved successfully")

print("\nOutput file:")
print(output)

input("\nPress Enter to exit...")