import pandas as pd
import numpy as np
import os

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("=" * 70)
print("STEP 7 - VALIDATING LINEAR REGRESSION MODEL")
print("=" * 70)

# ---------------------------------------------------------
# 1. FILE PATHS
# ---------------------------------------------------------

train_file = r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)\ML\TRAIN_TEST\TRAIN_DATA.csv"

test_file = r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)\ML\TRAIN_TEST\TEST_DATA.csv"

output_folder = r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)\ML\VALIDATION"

os.makedirs(output_folder, exist_ok=True)

# ---------------------------------------------------------
# 2. LOAD DATA
# ---------------------------------------------------------

print("\nLoading training data...")

train_df = pd.read_csv(train_file)

print("✓ Training data loaded")
print("Rows:", len(train_df))

print("\nLoading testing data...")

test_df = pd.read_csv(test_file)

print("✓ Testing data loaded")
print("Rows:", len(test_df))

# ---------------------------------------------------------
# 3. FEATURES AND TARGET
# ---------------------------------------------------------

features = [
    "CRUELTY",
    "PREVIOUS_YEAR_CRIME",
    "RAPE",
    "ASSAULT",
    "KIDNAPPING_ABDUCTION"
]

target = "COMMON_CRIME_SCORE"

print("\nFeatures:")

for feature in features:
    print("✓", feature)

print("\nTarget:")
print("✓", target)

# ---------------------------------------------------------
# 4. CREATE TRAINING AND TESTING DATA
# ---------------------------------------------------------

X_train = train_df[features]
y_train = train_df[target]

X_test = test_df[features]
y_test = test_df[target]

# ---------------------------------------------------------
# 5. TRAIN LINEAR REGRESSION
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("TRAINING LINEAR REGRESSION")
print("=" * 70)

model = LinearRegression()

model.fit(X_train, y_train)

print("✓ Linear Regression trained")

# ---------------------------------------------------------
# 6. MAKE TEST PREDICTIONS
# ---------------------------------------------------------

print("\nGenerating predictions on unseen test data...")

y_pred = model.predict(X_test)

print("✓ Predictions generated")

# ---------------------------------------------------------
# 7. CALCULATE METRICS
# ---------------------------------------------------------

mae = mean_absolute_error(y_test, y_pred)

rmse = np.sqrt(
    mean_squared_error(y_test, y_pred)
)

r2 = r2_score(y_test, y_pred)

print("\n" + "=" * 70)
print("MODEL VALIDATION RESULTS")
print("=" * 70)

print("MAE :", round(mae, 4))
print("RMSE:", round(rmse, 4))
print("R²  :", round(r2, 4))

# ---------------------------------------------------------
# 8. CREATE VALIDATION DATAFRAME
# ---------------------------------------------------------

validation_df = test_df[
    [
        "STATE",
        "DISTRICT",
        "YEAR",
        "COMMON_CRIME_SCORE",
        "DATA_SOURCE"
    ]
].copy()

validation_df["PREDICTED_CRIME_SCORE"] = y_pred

# ---------------------------------------------------------
# 9. CALCULATE RESIDUAL / ERROR
# ---------------------------------------------------------

validation_df["ERROR"] = (
    validation_df["COMMON_CRIME_SCORE"]
    - validation_df["PREDICTED_CRIME_SCORE"]
)

validation_df["ABSOLUTE_ERROR"] = (
    validation_df["ERROR"].abs()
)

# ---------------------------------------------------------
# 10. ERROR ANALYSIS
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("ERROR ANALYSIS")
print("=" * 70)

print("\nAverage absolute error:")
print(
    round(
        validation_df["ABSOLUTE_ERROR"].mean(),
        4
    )
)

print("\nMaximum absolute error:")
print(
    round(
        validation_df["ABSOLUTE_ERROR"].max(),
        4
    )
)

print("\nMinimum absolute error:")
print(
    round(
        validation_df["ABSOLUTE_ERROR"].min(),
        4
    )
)

# ---------------------------------------------------------
# 11. LARGEST PREDICTION ERRORS
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("10 LARGEST PREDICTION ERRORS")
print("=" * 70)

largest_errors = validation_df.sort_values(
    by="ABSOLUTE_ERROR",
    ascending=False
).head(10)

print(
    largest_errors[
        [
            "STATE",
            "DISTRICT",
            "YEAR",
            "COMMON_CRIME_SCORE",
            "PREDICTED_CRIME_SCORE",
            "ERROR",
            "ABSOLUTE_ERROR"
        ]
    ].to_string(index=False)
)

# ---------------------------------------------------------
# 12. MODEL COEFFICIENTS
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("LINEAR REGRESSION COEFFICIENTS")
print("=" * 70)

coefficient_df = pd.DataFrame({
    "FEATURE": features,
    "COEFFICIENT": model.coef_
})

coefficient_df["ABSOLUTE_COEFFICIENT"] = (
    coefficient_df["COEFFICIENT"].abs()
)

print(
    coefficient_df.to_string(index=False)
)

print("\nIntercept:")
print(round(model.intercept_, 4))

# ---------------------------------------------------------
# 13. SAVE VALIDATION PREDICTIONS
# ---------------------------------------------------------

prediction_file = os.path.join(
    output_folder,
    "LINEAR_REGRESSION_VALIDATION.csv"
)

validation_df.to_csv(
    prediction_file,
    index=False
)

print("\n✓ Validation predictions saved")

print("File:")
print(prediction_file)

# ---------------------------------------------------------
# 14. SAVE METRICS
# ---------------------------------------------------------

metrics_df = pd.DataFrame({
    "MODEL": ["Linear Regression"],
    "MAE": [mae],
    "RMSE": [rmse],
    "R2_SCORE": [r2]
})

metrics_file = os.path.join(
    output_folder,
    "LINEAR_REGRESSION_VALIDATION_METRICS.csv"
)

metrics_df.to_csv(
    metrics_file,
    index=False
)

print("\n✓ Validation metrics saved")

print("File:")
print(metrics_file)

# ---------------------------------------------------------
# 15. FINAL SUMMARY
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("STEP 7 COMPLETED")
print("=" * 70)

print("\nModel:")
print("Linear Regression")

print("\nTest period:")
print("2018 - 2021")

print("\nMAE:", round(mae, 4))
print("RMSE:", round(rmse, 4))
print("R²:", round(r2, 4))

print("\n✓ Model validation completed")

print("\nNext step:")
print("Review validation results before future prediction.")