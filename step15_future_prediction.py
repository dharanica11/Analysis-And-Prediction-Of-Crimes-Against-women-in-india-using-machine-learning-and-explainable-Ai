# ================================================================
# STEP 15 - FUTURE CRIME PREDICTION (2023-2030)
# ================================================================

import os
import warnings
import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression

warnings.filterwarnings("ignore")

print("=" * 70)
print("STEP 15 - FUTURE CRIME PREDICTION (2023-2030)")
print("=" * 70)


# ================================================================
# 1. PATHS
# ================================================================

BASE_PATH = r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)"

HISTORICAL_FILE = os.path.join(
    BASE_PATH,
    "ML",
    "STEP8",
    "DISTRICT_ONLY_ML_DATASET.csv"
)

REAL_2022_FILE = os.path.join(
    BASE_PATH,
    "ML",
    "STEP13",
    "STATE_MATCHING",
    "2022_REAL_DATA_WITH_STATE_MATCHING.csv"
)

OUTPUT_DIR = os.path.join(
    BASE_PATH,
    "ML",
    "STEP15",
    "FUTURE_PREDICTIONS"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)


# ================================================================
# 2. CHECK INPUT FILES
# ================================================================

print("\nChecking historical dataset...")

if not os.path.exists(HISTORICAL_FILE):
    print("✗ Historical dataset not found!")
    print(HISTORICAL_FILE)
    input("\nPress Enter to exit...")
    raise SystemExit

print("✓ Historical dataset found")


print("\nChecking real 2022 dataset...")

if not os.path.exists(REAL_2022_FILE):
    print("✗ Real 2022 dataset not found!")
    print(REAL_2022_FILE)
    input("\nPress Enter to exit...")
    raise SystemExit

print("✓ Real 2022 dataset found")


# ================================================================
# 3. LOAD DATA
# ================================================================

print("\nLoading historical dataset...")

historical_df = pd.read_csv(HISTORICAL_FILE)

print("✓ Historical dataset loaded")
print("Rows:", len(historical_df))
print("Columns:", len(historical_df.columns))


print("\nLoading real 2022 dataset...")

future_start_df = pd.read_csv(REAL_2022_FILE)

print("✓ 2022 dataset loaded")
print("Rows:", len(future_start_df))
print("Columns:", len(future_start_df.columns))


# ================================================================
# 4. REQUIRED COLUMNS
# ================================================================

historical_features = [
    "CRUELTY",
    "PREVIOUS_YEAR_CRIME",
    "RAPE",
    "ASSAULT",
    "KIDNAPPING_ABDUCTION"
]

historical_target = "COMMON_CRIME_SCORE"

required_historical = [
    "STATE",
    "DISTRICT",
    "YEAR",
    "CRUELTY",
    "PREVIOUS_YEAR_CRIME",
    "RAPE",
    "ASSAULT",
    "KIDNAPPING_ABDUCTION",
    "COMMON_CRIME_SCORE"
]

required_2022 = [
    "STATE",
    "YEAR",
    "CRUELTY",
    "PREVIOUS_YEAR_CRIME",
    "RAPE",
    "ASSAULT",
    "KIDNAPPING_ABDUCTION",
    "TOTAL_CRIME"
]


print("\nChecking historical columns...")

for col in required_historical:
    if col not in historical_df.columns:
        print("✗ Missing:", col)
        raise SystemExit
    print("✓", col)


print("\nChecking 2022 columns...")

for col in required_2022:
    if col not in future_start_df.columns:
        print("✗ Missing:", col)
        raise SystemExit
    print("✓", col)


# ================================================================
# 5. CLEAN HISTORICAL DATA
# ================================================================

print("\nCleaning historical data...")

historical_df = historical_df.copy()

# Convert numeric columns
numeric_columns = [
    "YEAR",
    "CRUELTY",
    "PREVIOUS_YEAR_CRIME",
    "RAPE",
    "ASSAULT",
    "KIDNAPPING_ABDUCTION",
    "COMMON_CRIME_SCORE"
]

for col in numeric_columns:
    historical_df[col] = pd.to_numeric(
        historical_df[col],
        errors="coerce"
    )


# Remove rows with missing values
historical_df = historical_df.dropna(
    subset=numeric_columns
).copy()


# Remove aggregate rows
aggregate_names = [
    "TOTAL",
    "TOTAL DISTRICT(S)",
    "TOTAL DISTRICTS",
    "TOTAL DISTRICT",
    "TOTAL POLICE DISTRICT(S)"
]

historical_df["DISTRICT_CLEAN"] = (
    historical_df["DISTRICT"]
    .astype(str)
    .str.upper()
    .str.strip()
)

before_rows = len(historical_df)

historical_df = historical_df[
    ~historical_df["DISTRICT_CLEAN"].isin(aggregate_names)
].copy()

after_rows = len(historical_df)

print("Historical rows before aggregate removal:", before_rows)
print("Aggregate rows removed:", before_rows - after_rows)
print("Historical rows remaining:", after_rows)


# ================================================================
# 6. TRAIN FINAL LINEAR REGRESSION MODEL
# ================================================================

print("\nPreparing final training data...")

train_df = historical_df[
    historical_df["YEAR"] <= 2021
].copy()

print("Training period:")
print(
    int(train_df["YEAR"].min()),
    "to",
    int(train_df["YEAR"].max())
)

print("Training rows:", len(train_df))


X_train = train_df[historical_features]

y_train = train_df[historical_target]


print("\nTraining final Linear Regression model...")

final_model = LinearRegression()

final_model.fit(
    X_train,
    y_train
)

print("✓ Final Linear Regression model trained")


# ================================================================
# 7. DISPLAY MODEL COEFFICIENTS
# ================================================================

print("\nFinal model coefficients:")

coefficient_df = pd.DataFrame({
    "FEATURE": historical_features,
    "COEFFICIENT": final_model.coef_,
    "ABSOLUTE_COEFFICIENT": np.abs(final_model.coef_)
})

print(coefficient_df.to_string(index=False))

print("\nIntercept:", final_model.intercept_)


# Save coefficients
coefficient_file = os.path.join(
    OUTPUT_DIR,
    "FINAL_MODEL_COEFFICIENTS.csv"
)

coefficient_df.to_csv(
    coefficient_file,
    index=False
)


# ================================================================
# 8. PREPARE 2022 STARTING DATA
# ================================================================

print("\nPreparing real 2022 starting data...")

future_start_df = future_start_df.copy()

numeric_2022 = [
    "YEAR",
    "CRUELTY",
    "PREVIOUS_YEAR_CRIME",
    "RAPE",
    "ASSAULT",
    "KIDNAPPING_ABDUCTION",
    "TOTAL_CRIME"
]

for col in numeric_2022:
    future_start_df[col] = pd.to_numeric(
        future_start_df[col],
        errors="coerce"
    )


future_start_df = future_start_df[
    future_start_df["YEAR"] == 2022
].copy()


print("2022 states:", len(future_start_df))


# ================================================================
# 9. STATE NAME CLEANING
# ================================================================

def clean_state_name(value):

    value = str(value).upper().strip()

    replacements = {
        "TELENGANA": "TELANGANA",
        "ARUNACHAL PRADESH": "ARUNACHAL PRADESH",
        "LAKSHWADEEP": "LAKSHADWEEP",
        "DELHI": "DELHI",
        "ANDAMAN & NICOBAR ISLANDS":
            "ANDAMAN & NICOBAR ISLANDS"
    }

    return replacements.get(value, value)


future_start_df["STATE_CLEAN"] = (
    future_start_df["STATE"]
    .apply(clean_state_name)
)


historical_df["STATE_CLEAN"] = (
    historical_df["STATE"]
    .apply(clean_state_name)
)


# ================================================================
# 10. CREATE HISTORICAL STATE-LEVEL FEATURE DATA
# ================================================================

print("\nCreating historical state-level feature trends...")

state_history = (
    historical_df
    .groupby(
        ["STATE_CLEAN", "YEAR"],
        as_index=False
    )[
        [
            "CRUELTY",
            "RAPE",
            "ASSAULT",
            "KIDNAPPING_ABDUCTION",
            "COMMON_CRIME_SCORE"
        ]
    ]
    .sum()
)


print("State-year records:", len(state_history))


# ================================================================
# 11. FUNCTION TO FORECAST A FEATURE
# ================================================================

def forecast_feature(
    state_history_df,
    state_name,
    feature_name,
    target_year
):

    state_data = state_history_df[
        state_history_df["STATE_CLEAN"] == state_name
    ].copy()

    if len(state_data) == 0:
        return np.nan

    state_data = state_data[
        state_data["YEAR"] <= 2022
    ].copy()

    # Use the most recent historical years
    # to estimate the future trend.
    recent = state_data.sort_values(
        "YEAR"
    ).tail(8)

    if len(recent) < 2:
        return float(
            state_data[feature_name].iloc[-1]
        )

    X = recent[["YEAR"]]
    y = recent[feature_name]

    trend_model = LinearRegression()

    trend_model.fit(X, y)

    predicted_value = trend_model.predict(
        [[target_year]]
    )[0]

    # Crime counts cannot be negative
    predicted_value = max(
        0,
        predicted_value
    )

    return float(predicted_value)


# ================================================================
# 12. CREATE FUTURE PREDICTIONS
# ================================================================

print("\nGenerating future predictions...")
print("Future period: 2023 - 2030")

future_results = []


for _, state_row in future_start_df.iterrows():

    state_original = state_row["STATE"]
    state_clean = state_row["STATE_CLEAN"]

    # ------------------------------------------------------------
    # Starting values from REAL 2022
    # ------------------------------------------------------------

    previous_crime = state_row[
        "TOTAL_CRIME"
    ]

    previous_year = 2022


    # If previous crime is missing, skip state
    if pd.isna(previous_crime):

        print(
            "⚠ Skipping state:",
            state_original,
            "- missing 2022 TOTAL_CRIME"
        )

        continue


    # ------------------------------------------------------------
    # Forecast 2023-2030
    # ------------------------------------------------------------

    for year in range(2023, 2031):

        # Forecast the four crime features
        future_cruelty = forecast_feature(
            state_history,
            state_clean,
            "CRUELTY",
            year
        )

        future_rape = forecast_feature(
            state_history,
            state_clean,
            "RAPE",
            year
        )

        future_assault = forecast_feature(
            state_history,
            state_clean,
            "ASSAULT",
            year
        )

        future_kidnapping = forecast_feature(
            state_history,
            state_clean,
            "KIDNAPPING_ABDUCTION",
            year
        )


        # --------------------------------------------------------
        # If a feature could not be forecast,
        # use the latest available 2022 value
        # --------------------------------------------------------

        if pd.isna(future_cruelty):
            future_cruelty = state_row["CRUELTY"]

        if pd.isna(future_rape):
            future_rape = state_row["RAPE"]

        if pd.isna(future_assault):
            future_assault = state_row["ASSAULT"]

        if pd.isna(future_kidnapping):
            future_kidnapping = state_row[
                "KIDNAPPING_ABDUCTION"
            ]


        # --------------------------------------------------------
        # Create ML input
        # --------------------------------------------------------

        model_input = pd.DataFrame([{
            "CRUELTY": future_cruelty,
            "PREVIOUS_YEAR_CRIME": previous_crime,
            "RAPE": future_rape,
            "ASSAULT": future_assault,
            "KIDNAPPING_ABDUCTION":
                future_kidnapping
        }])


        # --------------------------------------------------------
        # Predict crime score
        # --------------------------------------------------------

        predicted_crime = final_model.predict(
            model_input
        )[0]

        predicted_crime = max(
            0,
            float(predicted_crime)
        )


        # --------------------------------------------------------
        # Store result
        # --------------------------------------------------------

        future_results.append({
            "STATE": state_original,
            "YEAR": year,
            "CRUELTY": round(
                future_cruelty,
                2
            ),
            "PREVIOUS_YEAR_CRIME": round(
                previous_crime,
                2
            ),
            "RAPE": round(
                future_rape,
                2
            ),
            "ASSAULT": round(
                future_assault,
                2
            ),
            "KIDNAPPING_ABDUCTION": round(
                future_kidnapping,
                2
            ),
            "PREDICTED_CRIME_SCORE": round(
                predicted_crime,
                2
            ),
            "DATA_SOURCE": "ML_FORECAST"
        })


        # --------------------------------------------------------
        # IMPORTANT:
        # The predicted crime becomes the previous-year
        # crime for the next forecast year.
        # --------------------------------------------------------

        previous_crime = predicted_crime
        previous_year = year


# ================================================================
# 13. CREATE RESULT DATAFRAME
# ================================================================

future_df = pd.DataFrame(
    future_results
)


print("\n✓ Future predictions generated")


# ================================================================
# 14. BASIC VALIDATION
# ================================================================

print("\nChecking future prediction dataset...")

print(
    "Rows:",
    len(future_df)
)

print(
    "States:",
    future_df["STATE"].nunique()
)

print(
    "Years:",
    sorted(
        future_df["YEAR"].unique()
    )
)


expected_years = list(
    range(2023, 2031)
)

actual_years = sorted(
    future_df["YEAR"].unique()
)

if actual_years == expected_years:
    print(
        "✓ All years 2023-2030 available"
    )
else:
    print(
        "⚠ Warning: Some future years are missing"
    )


# ================================================================
# 15. DISPLAY SAMPLE RESULTS
# ================================================================

print("\nSample future predictions:")

print(
    future_df.head(20).to_string(
        index=False
    )
)


# ================================================================
# 16. YEAR-WISE SUMMARY
# ================================================================

year_summary = (
    future_df
    .groupby("YEAR")[
        "PREDICTED_CRIME_SCORE"
    ]
    .agg([
        "count",
        "mean",
        "sum",
        "min",
        "max"
    ])
    .reset_index()
)


print("\nYear-wise prediction summary:")

print(
    year_summary.to_string(
        index=False
    )
)


# ================================================================
# 17. STATE-WISE 2030 PREDICTION
# ================================================================

prediction_2030 = future_df[
    future_df["YEAR"] == 2030
].copy()


prediction_2030 = prediction_2030.sort_values(
    "PREDICTED_CRIME_SCORE",
    ascending=False
)


print("\nTop predicted states for 2030:")

print(
    prediction_2030[
        [
            "STATE",
            "YEAR",
            "PREDICTED_CRIME_SCORE"
        ]
    ]
    .head(15)
    .to_string(index=False)
)


# ================================================================
# 18. SAVE COMPLETE FUTURE DATASET
# ================================================================

future_file = os.path.join(
    OUTPUT_DIR,
    "FUTURE_PREDICTIONS_2023_2030.csv"
)

future_df.to_csv(
    future_file,
    index=False
)

print(
    "\n✓ Complete future predictions saved"
)

print(
    "File:",
    future_file
)


# ================================================================
# 19. SAVE YEAR SUMMARY
# ================================================================

year_summary_file = os.path.join(
    OUTPUT_DIR,
    "YEAR_WISE_FUTURE_SUMMARY.csv"
)

year_summary.to_csv(
    year_summary_file,
    index=False
)

print(
    "✓ Year-wise summary saved"
)

print(
    "File:",
    year_summary_file
)


# ================================================================
# 20. SAVE 2030 PREDICTIONS
# ================================================================

prediction_2030_file = os.path.join(
    OUTPUT_DIR,
    "FINAL_2030_PREDICTIONS.csv"
)

prediction_2030.to_csv(
    prediction_2030_file,
    index=False
)

print(
    "✓ 2030 predictions saved"
)

print(
    "File:",
    prediction_2030_file
)


# ================================================================
# 21. SAVE MODEL COEFFICIENTS
# ================================================================

print(
    "\n✓ Model coefficients saved"
)

print(
    "File:",
    coefficient_file
)


# ================================================================
# 22. FINAL SUMMARY
# ================================================================

print("\n" + "=" * 70)
print("STEP 15 COMPLETED")
print("=" * 70)

print(
    "\nFinal model:"
)

print(
    "Linear Regression"
)

print(
    "\nHistorical training period:"
)

print(
    "2001 - 2021"
)

print(
    "\nFuture prediction period:"
)

print(
    "2023 - 2030"
)

print(
    "\nStates predicted:",
    future_df["STATE"].nunique()
)

print(
    "\nTotal future prediction records:",
    len(future_df)
)

print(
    "\nPrediction files:"
)

print(
    "1.",
    future_file
)

print(
    "2.",
    year_summary_file
)

print(
    "3.",
    prediction_2030_file
)

print(
    "\n✓ Future crime prediction completed"
)

print(
    "\nNext step:"
)

print(
    "Create future risk categories (LOW / MODERATE / HIGH)"
)

input("\nPress Enter to exit...")