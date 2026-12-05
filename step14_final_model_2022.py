import os
import pandas as pd
import numpy as np

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


# ==============================================================
# STEP 14 - FINAL LINEAR REGRESSION MODEL + 2022 PREDICTION
# ==============================================================

print("=" * 70)
print("STEP 14 - FINAL LINEAR REGRESSION MODEL AND 2022 PREDICTION")
print("=" * 70)


# --------------------------------------------------------------
# 1. FILE PATHS
# --------------------------------------------------------------

historical_file = (
    r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)"
    r"\ML\STEP13\STATE_MATCHING\2022_REAL_DATA_WITH_STATE_MATCHING.csv"
)

# IMPORTANT:
# The above file contains the prepared 2022 data, NOT the historical
# training data. Therefore we use the original historical dataset below.

historical_training_file = (
    r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)"
    r"\ML\STEP8\DISTRICT_ONLY_ML_DATASET.csv"
)

# If your STEP8 file has a different exact name/path, change only
# historical_training_file above.

output_folder = (
    r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)"
    r"\\ML\STEP14\FINAL_MODEL_2022"
)

os.makedirs(output_folder, exist_ok=True)


# --------------------------------------------------------------
# 2. CHECK FILES
# --------------------------------------------------------------

print("\nChecking historical training dataset...")

if not os.path.exists(historical_training_file):
    print("✗ Historical training dataset not found!")
    print(historical_training_file)
    input("\nPress Enter to exit...")
    raise SystemExit

print("✓ Historical training dataset found")


print("\nChecking state-matched 2022 dataset...")

if not os.path.exists(historical_file):
    print("✗ 2022 state-matched dataset not found!")
    print(historical_file)
    input("\nPress Enter to exit...")
    raise SystemExit

print("✓ 2022 state-matched dataset found")


# --------------------------------------------------------------
# 3. LOAD HISTORICAL TRAINING DATA
# --------------------------------------------------------------

print("\nLoading historical training dataset...")

df = pd.read_csv(historical_training_file)

print("✓ Historical dataset loaded")
print("Rows:", len(df))
print("Columns:", len(df.columns))


# --------------------------------------------------------------
# 4. REQUIRED COLUMNS
# --------------------------------------------------------------

features = [
    "CRUELTY",
    "PREVIOUS_YEAR_CRIME",
    "RAPE",
    "ASSAULT",
    "KIDNAPPING_ABDUCTION"
]

target = "COMMON_CRIME_SCORE"


print("\nChecking required historical columns...")

required_columns = features + [target, "YEAR", "STATE", "DISTRICT"]

for col in required_columns:
    if col in df.columns:
        print("✓", col)
    else:
        print("✗ Missing:", col)
        raise SystemExit


# --------------------------------------------------------------
# 5. REMOVE AGGREGATE ROWS
# --------------------------------------------------------------

print("\nRemoving aggregate rows from historical data...")

aggregate_names = [
    "TOTAL",
    "TOTAL DISTRICT(S)",
    "TOTAL DISTRICTS",
    "TOTAL DISTRICT"
]

before_rows = len(df)

df["DISTRICT_CLEAN"] = (
    df["DISTRICT"]
    .astype(str)
    .str.strip()
    .str.upper()
)

df = df[
    ~df["DISTRICT_CLEAN"].isin(aggregate_names)
].copy()

df.drop(columns=["DISTRICT_CLEAN"], inplace=True)

after_rows = len(df)

print("Original rows:", before_rows)
print("Aggregate rows removed:", before_rows - after_rows)
print("Remaining rows:", after_rows)


# --------------------------------------------------------------
# 6. CREATE TIME-BASED TRAINING DATA
# --------------------------------------------------------------

print("\nCreating final training dataset...")

# Use historical data only up to 2021
train_df = df[df["YEAR"] <= 2021].copy()

print("Training period:")
print(train_df["YEAR"].min(), "to", train_df["YEAR"].max())

print("Training rows:", len(train_df))


# --------------------------------------------------------------
# 7. CHECK MISSING VALUES
# --------------------------------------------------------------

print("\nChecking missing values in training features...")

print(train_df[features + [target]].isnull().sum())


# Remove rows with missing training values.
train_df = train_df.dropna(
    subset=features + [target]
).copy()

print("\n✓ Training missing values handled")
print("Final training rows:", len(train_df))


# --------------------------------------------------------------
# 8. PREPARE X AND Y
# --------------------------------------------------------------

X_train = train_df[features]
y_train = train_df[target]

print("\nTraining feature shape:", X_train.shape)
print("Training target shape:", y_train.shape)


# --------------------------------------------------------------
# 9. TRAIN FINAL LINEAR REGRESSION MODEL
# --------------------------------------------------------------

print("\nTraining final Linear Regression model...")

model = LinearRegression()

model.fit(X_train, y_train)

print("✓ Final Linear Regression model trained")


# --------------------------------------------------------------
# 10. DISPLAY MODEL COEFFICIENTS
# --------------------------------------------------------------

print("\nFinal model coefficients:")

coefficients = pd.DataFrame({
    "FEATURE": features,
    "COEFFICIENT": model.coef_,
    "ABSOLUTE_COEFFICIENT": np.abs(model.coef_)
})

print(coefficients.to_string(index=False))

print("\nIntercept:", model.intercept_)


# --------------------------------------------------------------
# 11. LOAD STATE-MATCHED 2022 DATA
# --------------------------------------------------------------

print("\nLoading state-matched real 2022 dataset...")

df_2022 = pd.read_csv(historical_file)

print("✓ 2022 dataset loaded")
print("Rows:", len(df_2022))
print("Columns:", len(df_2022.columns))


# --------------------------------------------------------------
# 12. CHECK 2022 COLUMNS
# --------------------------------------------------------------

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

print("\nChecking 2022 columns...")

for col in required_2022:
    if col in df_2022.columns:
        print("✓", col)
    else:
        print("✗ Missing:", col)
        raise SystemExit


# --------------------------------------------------------------
# 13. CHECK MISSING PREVIOUS-YEAR VALUE
# --------------------------------------------------------------

print("\nChecking missing 2022 feature values...")

print(df_2022[features].isnull().sum())


# --------------------------------------------------------------
# 14. HANDLE THE ONE UNMATCHED STATE
# --------------------------------------------------------------

missing_rows = df_2022[
    df_2022[features].isnull().any(axis=1)
].copy()

if len(missing_rows) > 0:

    print("\n⚠ Missing feature values found:")

    print(
        missing_rows[
            ["STATE", "YEAR"] + features
        ].to_string(index=False)
    )

    # The only missing value identified in STEP 13 was
    # D&N Haveli, Daman & Diu previous-year crime.
    #
    # We do NOT invent a value.
    # We exclude this state from ML prediction because the
    # selected model requires PREVIOUS_YEAR_CRIME.

    print(
        "\n⚠ These records cannot be predicted because "
        "PREVIOUS_YEAR_CRIME is unavailable."
    )

    df_2022_valid = df_2022.dropna(
        subset=features
    ).copy()

else:

    print("✓ No missing feature values")
    df_2022_valid = df_2022.copy()


# --------------------------------------------------------------
# 15. PREPARE 2022 FEATURES
# --------------------------------------------------------------

X_2022 = df_2022_valid[features]

print("\n2022 prediction feature shape:", X_2022.shape)


# --------------------------------------------------------------
# 16. GENERATE 2022 PREDICTIONS
# --------------------------------------------------------------

print("\nGenerating 2022 crime predictions...")

predictions = model.predict(X_2022)

df_2022_valid["PREDICTED_CRIME_SCORE"] = predictions

print("✓ 2022 predictions generated")


# --------------------------------------------------------------
# 17. PREVENT NEGATIVE PREDICTIONS
# --------------------------------------------------------------

df_2022_valid["PREDICTED_CRIME_SCORE"] = (
    df_2022_valid["PREDICTED_CRIME_SCORE"]
    .clip(lower=0)
)


# --------------------------------------------------------------
# 18. CALCULATE PREDICTION ERROR
# --------------------------------------------------------------

df_2022_valid["ERROR"] = (
    df_2022_valid["TOTAL_CRIME"]
    - df_2022_valid["PREDICTED_CRIME_SCORE"]
)

df_2022_valid["ABSOLUTE_ERROR"] = (
    np.abs(df_2022_valid["ERROR"])
)


# --------------------------------------------------------------
# 19. EVALUATE 2022 PREDICTIONS
# --------------------------------------------------------------

y_actual_2022 = df_2022_valid["TOTAL_CRIME"]
y_pred_2022 = df_2022_valid["PREDICTED_CRIME_SCORE"]

mae_2022 = mean_absolute_error(
    y_actual_2022,
    y_pred_2022
)

rmse_2022 = np.sqrt(
    mean_squared_error(
        y_actual_2022,
        y_pred_2022
    )
)

r2_2022 = r2_score(
    y_actual_2022,
    y_pred_2022
)


# --------------------------------------------------------------
# 20. DISPLAY RESULTS
# --------------------------------------------------------------

print("\n" + "=" * 70)
print("2022 PREDICTION PERFORMANCE")
print("=" * 70)

print("States predicted:", len(df_2022_valid))
print("MAE :", round(mae_2022, 4))
print("RMSE:", round(rmse_2022, 4))
print("R²  :", round(r2_2022, 4))


# --------------------------------------------------------------
# 21. DISPLAY STATE-WISE RESULTS
# --------------------------------------------------------------

print("\n2022 State-wise predictions:")

display_columns = [
    "STATE",
    "TOTAL_CRIME",
    "PREDICTED_CRIME_SCORE",
    "ERROR",
    "ABSOLUTE_ERROR"
]

print(
    df_2022_valid[
        display_columns
    ]
    .sort_values(
        "PREDICTED_CRIME_SCORE",
        ascending=False
    )
    .head(20)
    .to_string(index=False)
)


# --------------------------------------------------------------
# 22. SAVE PREDICTIONS
# --------------------------------------------------------------

prediction_file = os.path.join(
    output_folder,
    "FINAL_2022_PREDICTIONS.csv"
)

df_2022_valid.to_csv(
    prediction_file,
    index=False
)

print("\n✓ Final 2022 predictions saved")
print("File:")
print(prediction_file)


# --------------------------------------------------------------
# 23. SAVE MODEL METRICS
# --------------------------------------------------------------

metrics_df = pd.DataFrame({
    "MODEL": ["Linear Regression"],
    "TRAINING_START_YEAR": [train_df["YEAR"].min()],
    "TRAINING_END_YEAR": [train_df["YEAR"].max()],
    "PREDICTION_YEAR": [2022],
    "PREDICTED_STATES": [len(df_2022_valid)],
    "EXCLUDED_STATES": [len(df_2022) - len(df_2022_valid)],
    "MAE": [mae_2022],
    "RMSE": [rmse_2022],
    "R2_SCORE": [r2_2022]
})

metrics_file = os.path.join(
    output_folder,
    "FINAL_2022_MODEL_METRICS.csv"
)

metrics_df.to_csv(
    metrics_file,
    index=False
)

print("\n✓ Final model metrics saved")
print("File:")
print(metrics_file)


# --------------------------------------------------------------
# 24. SAVE MODEL COEFFICIENTS
# --------------------------------------------------------------

coefficients_file = os.path.join(
    output_folder,
    "FINAL_LINEAR_REGRESSION_COEFFICIENTS.csv"
)

coefficients.to_csv(
    coefficients_file,
    index=False
)

print("\n✓ Model coefficients saved")
print("File:")
print(coefficients_file)


# --------------------------------------------------------------
# 25. FINAL SUMMARY
# --------------------------------------------------------------

print("\n" + "=" * 70)
print("STEP 14 COMPLETED")
print("=" * 70)

print("\nFinal model:")
print("Linear Regression")

print("\nTraining period:")
print(
    train_df["YEAR"].min(),
    "-",
    train_df["YEAR"].max()
)

print("\n2022 states available:")
print(len(df_2022))

print("2022 states predicted:")
print(len(df_2022_valid))

print(
    "2022 states excluded:",
    len(df_2022) - len(df_2022_valid)
)

print("\n2022 MAE:", round(mae_2022, 4))
print("2022 RMSE:", round(rmse_2022, 4))
print("2022 R²:", round(r2_2022, 4))

print("\n✓ Final Linear Regression model completed")
print("✓ Real 2022 prediction completed")
print("✓ 2022 prediction results saved")

print("\nNext step:")
print("Create 2023-2030 future prediction dataset.")


input("\nPress Enter to exit...")