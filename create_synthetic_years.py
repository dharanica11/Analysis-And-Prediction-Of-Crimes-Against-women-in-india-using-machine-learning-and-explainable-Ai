import pandas as pd
import numpy as np
import os

# ============================================================
# CREATE SYNTHETIC DATA FOR MISSING YEARS
# PROJECT:
# Analysis and Prediction of Crime Against Women Using ML
# ============================================================

print("=" * 70)
print("CREATING SYNTHETIC DATA FOR MISSING YEARS")
print("=" * 70)


# ============================================================
# 1. FILE PATH
# ============================================================

input_file = "MASTER_DISTRICT_DATA.csv"

output_file = "SYNTHETIC_MISSING_YEARS.csv"

combined_file = "COMPLETE_DISTRICT_DATA.csv"


# ============================================================
# 2. CHECK INPUT FILE
# ============================================================

print("\nChecking master dataset...")

if not os.path.exists(input_file):
    print("\nERROR: MASTER_DISTRICT_DATA.csv was not found!")
    print("\nPython is looking here:")
    print(os.path.abspath(input_file))
    input("Press Enter to exit...")
    raise SystemExit

print("✓ Master dataset found")

print("\nLocation:")
print(os.path.abspath(input_file))


# ============================================================
# 3. READ MASTER DATASET
# ============================================================

print("\nReading master dataset...")

df = pd.read_csv(input_file)

print("✓ Dataset loaded")

print("\nRows:", len(df))
print("Columns:", len(df.columns))


# ============================================================
# 4. STANDARDIZE COLUMN NAMES
# ============================================================

df.columns = (
    df.columns
    .str.strip()
    .str.upper()
    .str.replace(" ", "_")
)

print("\nColumns:")
for col in df.columns:
    print("-", col)


# ============================================================
# 5. CRIME COLUMNS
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
# 6. CHECK REQUIRED COLUMNS
# ============================================================

required_columns = [
    "STATE",
    "DISTRICT",
    "YEAR"
] + crime_columns

print("\nChecking required columns...")

for col in required_columns:

    if col in df.columns:
        print("✓", col)

    else:
        print("❌ Missing:", col)


# ============================================================
# 7. CONVERT NUMERIC COLUMNS
# ============================================================

for col in crime_columns:

    df[col] = pd.to_numeric(
        df[col],
        errors="coerce"
    )

df["YEAR"] = pd.to_numeric(
    df["YEAR"],
    errors="coerce"
)


# ============================================================
# 8. REMOVE INVALID ROWS
# ============================================================

df = df.dropna(
    subset=["STATE", "DISTRICT", "YEAR"]
)

# Convert year to integer

df["YEAR"] = df["YEAR"].astype(int)


# ============================================================
# 9. MAKE SURE CRIME VALUES ARE NUMERIC
# ============================================================

for col in crime_columns:

    df[col] = df[col].fillna(0)

    # Crime counts cannot be negative

    df[col] = df[col].clip(lower=0)


# ============================================================
# 10. ADD DATA SOURCE
# ============================================================

df["DATA_SOURCE"] = "REAL"


# ============================================================
# 11. DISPLAY EXISTING YEARS
# ============================================================

existing_years = sorted(
    df["YEAR"].unique()
)

print("\nExisting years:")

for year in existing_years:
    print(year)


# ============================================================
# 12. MISSING YEARS WE WANT TO CREATE
# ============================================================

missing_years = [
    2013,
    2016,
    2017,
    2018,
    2019,
    2020,
    2021
]

print("\nYears to generate synthetically:")

for year in missing_years:
    print(year)


# ============================================================
# 13. CREATE SYNTHETIC DATA
# ============================================================

synthetic_rows = []


# We process every STATE + DISTRICT combination

groups = df.groupby(
    ["STATE", "DISTRICT"]
)


for (state, district), group in groups:

    # Sort by year

    group = group.sort_values("YEAR")

    years_available = group["YEAR"].tolist()


    # --------------------------------------------------------
    # Generate each missing year
    # --------------------------------------------------------

    for target_year in missing_years:

        # If this district already has the year,
        # do not create another row.

        if target_year in years_available:
            continue


        # ----------------------------------------------------
        # Find nearest historical records
        # ----------------------------------------------------

        before = group[
            group["YEAR"] < target_year
        ]

        after = group[
            group["YEAR"] > target_year
        ]


        # ----------------------------------------------------
        # CASE 1:
        # We have data before AND after the missing year
        #
        # Example:
        # 2012 REAL
        # 2013 MISSING
        # 2014 REAL
        #
        # We interpolate between 2012 and 2014.
        # ----------------------------------------------------

        if len(before) > 0 and len(after) > 0:

            previous_row = before.iloc[-1]

            next_row = after.iloc[0]

            previous_year = previous_row["YEAR"]

            next_year = next_row["YEAR"]

            year_position = (
                (target_year - previous_year)
                /
                (next_year - previous_year)
            )

            new_row = {
                "STATE": state,
                "DISTRICT": district,
                "YEAR": target_year
            }

            for col in crime_columns:

                previous_value = previous_row[col]

                next_value = next_row[col]

                value = (
                    previous_value
                    +
                    (
                        next_value
                        -
                        previous_value
                    )
                    * year_position
                )

                # Add very small variation
                # so synthetic values are not
                # identical to simple interpolation.

                variation = np.random.normal(
                    loc=0,
                    scale=max(abs(value) * 0.03, 0.5)
                )

                value = value + variation

                # Crime count cannot be negative

                value = max(0, value)

                new_row[col] = round(value)


        # ----------------------------------------------------
        # CASE 2:
        # No data after the target year
        #
        # Example:
        # 2015 is the latest real district data.
        #
        # We estimate later years using the historical
        # trend of that district.
        # ----------------------------------------------------

        elif len(before) > 0:

            recent_data = before.tail(5)

            new_row = {
                "STATE": state,
                "DISTRICT": district,
                "YEAR": target_year
            }

            for col in crime_columns:

                values = recent_data[col].values

                years = recent_data["YEAR"].values

                # If enough observations exist,
                # estimate a linear trend.

                if len(values) >= 2:

                    try:

                        slope = np.polyfit(
                            years,
                            values,
                            1
                        )[0]

                    except:

                        slope = 0

                else:

                    slope = 0


                last_value = values[-1]

                last_year = years[-1]

                # Trend projection

                value = (
                    last_value
                    +
                    slope
                    *
                    (
                        target_year
                        -
                        last_year
                    )
                )

                # Add limited variation

                variation = np.random.normal(
                    loc=0,
                    scale=max(abs(value) * 0.05, 0.5)
                )

                value = value + variation

                # Avoid negative values

                value = max(0, value)

                new_row[col] = round(value)


        # ----------------------------------------------------
        # CASE 3:
        # No historical data
        # ----------------------------------------------------

        else:

            continue


        # ----------------------------------------------------
        # Calculate crime score
        # ----------------------------------------------------

        new_row["COMMON_CRIME_SCORE"] = sum(
            new_row[col]
            for col in crime_columns
        )


        # Mark clearly as synthetic

        new_row["DATA_SOURCE"] = "SYNTHETIC"


        # Add row

        synthetic_rows.append(new_row)


# ============================================================
# 14. CREATE SYNTHETIC DATAFRAME
# ============================================================

synthetic_df = pd.DataFrame(
    synthetic_rows
)


print("\n" + "=" * 70)

print("SYNTHETIC DATA CREATED")

print("=" * 70)


print("\nSynthetic rows:", len(synthetic_df))


if len(synthetic_df) == 0:

    print("\n❌ No synthetic rows were created.")

    input("Press Enter to exit...")

    raise SystemExit


# ============================================================
# 15. DISPLAY SYNTHETIC YEAR COUNTS
# ============================================================

print("\nSynthetic rows by year:")

print(
    synthetic_df["YEAR"]
    .value_counts()
    .sort_index()
)


# ============================================================
# 16. SAVE SYNTHETIC DATA
# ============================================================

synthetic_df.to_csv(
    output_file,
    index=False
)


print("\n✓ Synthetic dataset saved")

print("\nFile:")

print(
    os.path.abspath(output_file)
)


# ============================================================
# 17. COMBINE REAL + SYNTHETIC
# ============================================================

print("\n" + "=" * 70)

print("CREATING COMPLETE DISTRICT DATASET")

print("=" * 70)


# Make sure both datasets have same columns

all_columns = list(
    dict.fromkeys(
        list(df.columns)
        +
        list(synthetic_df.columns)
    )
)


# Add missing columns

for col in all_columns:

    if col not in df.columns:

        df[col] = np.nan

    if col not in synthetic_df.columns:

        synthetic_df[col] = np.nan


# Arrange columns

df = df[all_columns]

synthetic_df = synthetic_df[all_columns]


# Combine

complete_df = pd.concat(
    [
        df,
        synthetic_df
    ],
    ignore_index=True
)


# ============================================================
# 18. SORT DATASET
# ============================================================

complete_df = complete_df.sort_values(
    [
        "STATE",
        "DISTRICT",
        "YEAR"
    ]
).reset_index(drop=True)


# ============================================================
# 19. REMOVE DUPLICATES
# ============================================================

complete_df = complete_df.drop_duplicates(
    subset=[
        "STATE",
        "DISTRICT",
        "YEAR"
    ],
    keep="first"
)


# ============================================================
# 20. SAVE COMPLETE DATASET
# ============================================================

complete_df.to_csv(
    combined_file,
    index=False
)


# ============================================================
# 21. FINAL REPORT
# ============================================================

print("\n" + "=" * 70)

print("COMPLETE DATASET CREATED SUCCESSFULLY")

print("=" * 70)


print("\nTotal rows:", len(complete_df))

print(
    "Total columns:",
    len(complete_df.columns)
)


print("\nYears available:")

print(
    sorted(
        complete_df["YEAR"].unique()
    )
)


print("\nData source distribution:")

print(
    complete_df["DATA_SOURCE"]
    .value_counts()
)


print("\nRows by year:")

print(
    complete_df["YEAR"]
    .value_counts()
    .sort_index()
)


print("\nFirst 10 rows:")

print(
    complete_df.head(10)
)


print("\nLast 10 rows:")

print(
    complete_df.tail(10)
)


print("\n" + "=" * 70)

print("FILES CREATED")

print("=" * 70)


print("\n1. Synthetic dataset:")

print(
    os.path.abspath(output_file)
)


print("\n2. Complete dataset:")

print(
    os.path.abspath(combined_file)
)


print("\n✓ STEP COMPLETED")

print("=" * 70)

input("\nPress Enter to exit...")