import pandas as pd
import numpy as np
import os

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


print("=" * 70)
print("STEP 13 - FINAL LINEAR REGRESSION MODEL AND 2022 PREDICTION")
print("=" * 70)


# =========================================================
# FILE PATHS
# =========================================================

train_file = (
    r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)"
    r"\ML\STEP8\TRAIN_TEST\TRAIN_DATA.csv"
)

test_2022_file = (
    r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)"
    r"\ML\STEP12\2022_REAL_DATA_PREPARED_FOR_ML.csv"
)

output_dir = (
    r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)"
    r"\ML\STEP13\FINAL_2022_PREDICTION"
)

output_file = os.path.join(
    output_dir,
    "FINAL_2022_PREDICTIONS.csv"
)

metrics_file = os.path.join(
    output_dir,
    "FINAL_2022_PREDICTION_METRICS.csv"
)


# =========================================================
# CREATE OUTPUT DIRECTORY
# =========================================================

os.makedirs(output_dir, exist_ok=True)


# =========================================================
# CHECK FILES
# =========================================================

print("\nChecking training dataset...")

if not os.path.exists(train_file):
    print("✗ Training dataset not found!")
    print(train_file)
    input("\nPress Enter to exit...")
    raise SystemExit

print("✓ Training dataset found")


print("\nChecking prepared 2022 dataset...")

if not os.path.exists(test_2022_file):
    print("✗ Prepared 2022 dataset not found!")
    print(test_2022_file)
    input("\nPress Enter to exit...")
    raise SystemExit

print("✓ Prepared 2022 dataset found")


# =========================================================
# LOAD TRAINING DATA
# =========================================================

print("\nLoading training dataset...")

train_df = pd.read_csv(train_file)

print("✓ Training dataset loaded")
print("Rows:", len(train_df))
print("Columns:", len(train_df.columns))


# =========================================================
# LOAD 2022 DATA
# =========================================================

print("\nLoading real 2022 dataset...")

df2022 = pd.read_csv(test_2022_file)

print("✓ 2022 dataset loaded")
print("Rows:", len(df2022))
print("Columns:", len(df2022.columns))


# =========================================================
# FEATURES AND TARGET
# =========================================================

features = [
    "CRUELTY",
    "PREVIOUS_YEAR_CRIME",
    "RAPE",
    "ASSAULT",
    "KIDNAPPING_ABDUCTION"
]

target = "COMMON_CRIME_SCORE"


print("\nFeatures used:")

for feature in features:
    print("✓", feature)

print("\nHistorical target:")
print("✓", target)


# =========================================================
# CHECK TRAINING COLUMNS
# =========================================================

print("\nChecking training columns...")

for column in features + [target]:

    if column in train_df.columns:
        print("✓", column)
    else:
        print("✗ Missing:", column)
        input("\nPress Enter to exit...")
        raise SystemExit


# =========================================================
# CHECK 2022 COLUMNS
# =========================================================

print("\nChecking 2022 columns...")

for column in features:

    if column in df2022.columns:
        print("✓", column)
    else:
        print("✗ Missing:", column)
        input("\nPress Enter to exit...")
        raise SystemExit


# =========================================================
# PREPARE TRAINING DATA
# =========================================================

X_train = train_df[features]

y_train = train_df[target]


print("\nTraining feature shape:", X_train.shape)
print("Training target shape:", y_train.shape)


# =========================================================
# TRAIN FINAL LINEAR REGRESSION MODEL
# =========================================================

print("\n" + "=" * 70)
print("TRAINING FINAL LINEAR REGRESSION MODEL")
print("=" * 70)

model = LinearRegression()

model.fit(X_train, y_train)

print("✓ Final Linear Regression model trained")


# =========================================================
# MODEL COEFFICIENTS
# =========================================================

print("\nModel coefficients:")

coefficient_df = pd.DataFrame({
    "FEATURE": features,
    "COEFFICIENT": model.coef_
})

print(
    coefficient_df.to_string(index=False)
)

print("\nIntercept:")
print(round(model.intercept_, 6))


# =========================================================
# PREPARE 2022 INPUT
# =========================================================

X_2022 = df2022[features]

print("\n2022 feature shape:", X_2022.shape)


# =========================================================
# PREDICT 2022
# =========================================================

print("\nGenerating 2022 predictions...")

predicted_2022 = model.predict(X_2022)

print("✓ 2022 predictions generated")


# =========================================================
# CREATE RESULT DATAFRAME
# =========================================================

results = df2022.copy()

results["PREDICTED_CRIME_SCORE"] = predicted_2022

# Difference between real 2022 TOTAL_CRIME
# and model prediction
results["ERROR"] = (
    results["TOTAL_CRIME"]
    - results["PREDICTED_CRIME_SCORE"]
)

results["ABSOLUTE_ERROR"] = (
    results["ERROR"].abs()
)

results["PERCENTAGE_ERROR"] = np.where(
    results["TOTAL_CRIME"] != 0,
    (
        results["ABSOLUTE_ERROR"]
        / results["TOTAL_CRIME"]
    ) * 100,
    np.nan
)


# =========================================================
# DISPLAY RESULTS
# =========================================================

print("\n" + "=" * 70)
print("2022 PREDICTION RESULTS")
print("=" * 70)

display_columns = [
    "STATE",
    "TOTAL_CRIME",
    "PREDICTED_CRIME_SCORE",
    "ERROR",
    "ABSOLUTE_ERROR",
    "PERCENTAGE_ERROR"
]

print(
    results[
        display_columns
    ]
    .sort_values(
        "TOTAL_CRIME",
        ascending=False
    )
    .head(20)
    .to_string(index=False)
)


# =========================================================
# CALCULATE 2022 COMPARISON METRICS
# =========================================================

actual_2022 = results["TOTAL_CRIME"]

predicted_2022_values = results[
    "PREDICTED_CRIME_SCORE"
]


mae_2022 = mean_absolute_error(
    actual_2022,
    predicted_2022_values
)

rmse_2022 = np.sqrt(
    mean_squared_error(
        actual_2022,
        predicted_2022_values
    )
)

r2_2022 = r2_score(
    actual_2022,
    predicted_2022_values
)


# =========================================================
# PRINT METRICS
# =========================================================

print("\n" + "=" * 70)
print("2022 ACTUAL VS PREDICTED COMPARISON")
print("=" * 70)

print("MAE :", round(mae_2022, 4))
print("RMSE:", round(rmse_2022, 4))
print("R²  :", round(r2_2022, 4))


# =========================================================
# AVERAGE PERCENTAGE ERROR
# =========================================================

mean_percentage_error = (
    results["PERCENTAGE_ERROR"]
    .replace([np.inf, -np.inf], np.nan)
    .dropna()
    .mean()
)

print(
    "Average Percentage Error:",
    round(mean_percentage_error, 4),
    "%"
)


# =========================================================
# SAVE PREDICTIONS
# =========================================================

results.to_csv(
    output_file,
    index=False
)

print("\n✓ 2022 prediction results saved")

print("File:")
print(output_file)


# =========================================================
# SAVE METRICS
# =========================================================

metrics_df = pd.DataFrame({
    "MODEL": ["FINAL_LINEAR_REGRESSION"],
    "TRAINING_PERIOD": ["2001-2017"],
    "PREDICTION_YEAR": [2022],
    "NUMBER_OF_2022_STATES": [len(results)],
    "MAE": [mae_2022],
    "RMSE": [rmse_2022],
    "R2_SCORE": [r2_2022],
    "AVERAGE_PERCENTAGE_ERROR": [
        mean_percentage_error
    ]
})

metrics_df.to_csv(
    metrics_file,
    index=False
)

print("\n✓ 2022 metrics saved")

print("File:")
print(metrics_file)


# =========================================================
# FINAL SUMMARY
# =========================================================

print("\n" + "=" * 70)
print("STEP 13 COMPLETED")
print("=" * 70)

print("\nModel:")
print("Linear Regression")

print("\nTraining period:")
print("2001 - 2017")

print("\nPrediction year:")
print("2022")

print("\n2022 states predicted:")
print(len(results))

print("\nMAE:")
print(round(mae_2022, 4))

print("\nRMSE:")
print(round(rmse_2022, 4))

print("\nR²:")
print(round(r2_2022, 4))

print("\n✓ Final Linear Regression prediction completed")

print("\nIMPORTANT:")
print(
    "The 2022 prediction is being compared with the "
    "REAL 2022 TOTAL_CRIME reference."
)

print("\nNext step:")
print(
    "Review the 2022 prediction results before "
    "starting future prediction."
)

input("\nPress Enter to exit...")
