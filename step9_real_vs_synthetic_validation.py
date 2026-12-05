import pandas as pd
import numpy as np
import os

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("=" * 70)
print("STEP 9 - REAL vs SYNTHETIC MODEL VALIDATION")
print("=" * 70)

# ---------------------------------------------------------
# 1. FILE PATHS
# ---------------------------------------------------------

input_file = r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)\ML\STEP8\DISTRICT_ONLY_ML_DATASET.csv"

output_folder = r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)\ML\STEP9"

os.makedirs(output_folder, exist_ok=True)

# ---------------------------------------------------------
# 2. LOAD DATA
# ---------------------------------------------------------

print("\nLoading district-only ML dataset...")

df = pd.read_csv(input_file)

print("✓ Dataset loaded successfully")
print("Rows:", len(df))
print("Columns:", len(df.columns))

# ---------------------------------------------------------
# 3. CHECK REQUIRED COLUMNS
# ---------------------------------------------------------

required_columns = [
    "STATE",
    "DISTRICT",
    "YEAR",
    "CRUELTY",
    "PREVIOUS_YEAR_CRIME",
    "RAPE",
    "ASSAULT",
    "KIDNAPPING_ABDUCTION",
    "COMMON_CRIME_SCORE",
    "DATA_SOURCE"
]

print("\nChecking required columns...")

for column in required_columns:

    if column in df.columns:
        print("✓", column)
    else:
        print("✗ Missing:", column)
        raise ValueError(
            f"Required column '{column}' not found."
        )

# ---------------------------------------------------------
# 4. CHECK DATA SOURCE
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("DATA SOURCE DISTRIBUTION")
print("=" * 70)

print(
    df["DATA_SOURCE"].value_counts()
)

# ---------------------------------------------------------
# 5. CREATE TIME-BASED TRAIN / TEST DATA
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("CREATING TIME-BASED TRAIN / TEST DATA")
print("=" * 70)

df = df.sort_values(
    by=["YEAR", "STATE", "DISTRICT"]
).reset_index(drop=True)

# Training = 2001-2017
train_df = df[
    df["YEAR"] <= 2017
].copy()

# Testing = 2018-2021
test_df = df[
    df["YEAR"] >= 2018
].copy()

print("\nTraining data:")
print("Rows:", len(train_df))
print(
    "Years:",
    train_df["YEAR"].min(),
    "to",
    train_df["YEAR"].max()
)

print("\nTesting data:")
print("Rows:", len(test_df))
print(
    "Years:",
    test_df["YEAR"].min(),
    "to",
    test_df["YEAR"].max()
)

# ---------------------------------------------------------
# 6. TRAINING DATA SOURCE DISTRIBUTION
# ---------------------------------------------------------

print("\nTraining DATA_SOURCE distribution:")

print(
    train_df["DATA_SOURCE"].value_counts()
)

# ---------------------------------------------------------
# 7. TESTING DATA SOURCE DISTRIBUTION
# ---------------------------------------------------------

print("\nTesting DATA_SOURCE distribution:")

print(
    test_df["DATA_SOURCE"].value_counts()
)

# ---------------------------------------------------------
# 8. FEATURES AND TARGET
# ---------------------------------------------------------

features = [
    "CRUELTY",
    "PREVIOUS_YEAR_CRIME",
    "RAPE",
    "ASSAULT",
    "KIDNAPPING_ABDUCTION"
]

target = "COMMON_CRIME_SCORE"

print("\n" + "=" * 70)
print("FEATURES AND TARGET")
print("=" * 70)

print("\nFeatures:")

for feature in features:
    print("✓", feature)

print("\nTarget:")
print("✓", target)

# ---------------------------------------------------------
# 9. CREATE X AND Y
# ---------------------------------------------------------

X_train = train_df[features]
y_train = train_df[target]

X_test = test_df[features]
y_test = test_df[target]

print("\nTraining feature shape:", X_train.shape)
print("Training target shape:", y_train.shape)

print("Testing feature shape:", X_test.shape)
print("Testing target shape:", y_test.shape)

# ---------------------------------------------------------
# 10. FUNCTION TO CALCULATE METRICS
# ---------------------------------------------------------

def calculate_metrics(actual, predicted):

    mae = mean_absolute_error(
        actual,
        predicted
    )

    rmse = np.sqrt(
        mean_squared_error(
            actual,
            predicted
        )
    )

    # R2 needs at least 2 observations
    if len(actual) >= 2:
        r2 = r2_score(
            actual,
            predicted
        )
    else:
        r2 = np.nan

    return mae, rmse, r2


# ---------------------------------------------------------
# 11. DEFINE THREE MODELS
# ---------------------------------------------------------

models = {

    "Linear Regression":
        LinearRegression(),

    "Random Forest":
        RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        ),

    "Gradient Boosting":
        GradientBoostingRegressor(
            n_estimators=100,
            random_state=42
        )
}

# ---------------------------------------------------------
# 12. TRAIN AND EVALUATE MODELS
# ---------------------------------------------------------

all_results = []

prediction_results = []

for model_name, model in models.items():

    print("\n" + "=" * 70)
    print("TRAINING:", model_name)
    print("=" * 70)

    # Train
    model.fit(
        X_train,
        y_train
    )

    print("✓ Model trained")

    # Predict
    predictions = model.predict(
        X_test
    )

    print("✓ Test predictions generated")

    # -----------------------------------------------------
    # Overall test performance
    # -----------------------------------------------------

    overall_mae, overall_rmse, overall_r2 = calculate_metrics(
        y_test,
        predictions
    )

    print("\nOverall Test Performance")

    print(
        "MAE :",
        round(overall_mae, 4)
    )

    print(
        "RMSE:",
        round(overall_rmse, 4)
    )

    print(
        "R²  :",
        round(overall_r2, 4)
    )

    # -----------------------------------------------------
    # REAL test records
    # -----------------------------------------------------

    real_mask = (
        test_df["DATA_SOURCE"]
        .astype(str)
        .str.upper()
        == "REAL"
    )

    real_actual = y_test[real_mask]
    real_predictions = predictions[real_mask]

    print("\nREAL test records:", len(real_actual))

    if len(real_actual) > 0:

        real_mae, real_rmse, real_r2 = calculate_metrics(
            real_actual,
            real_predictions
        )

        print(
            "REAL MAE :",
            round(real_mae, 4)
        )

        print(
            "REAL RMSE:",
            round(real_rmse, 4)
        )

        print(
            "REAL R²  :",
            round(real_r2, 4)
        )

    else:

        real_mae = np.nan
        real_rmse = np.nan
        real_r2 = np.nan

        print(
            "⚠ No REAL records in test data."
        )

    # -----------------------------------------------------
    # SYNTHETIC test records
    # -----------------------------------------------------

    synthetic_mask = (
        test_df["DATA_SOURCE"]
        .astype(str)
        .str.upper()
        == "SYNTHETIC"
    )

    synthetic_actual = y_test[synthetic_mask]
    synthetic_predictions = predictions[synthetic_mask]

    print(
        "\nSYNTHETIC test records:",
        len(synthetic_actual)
    )

    if len(synthetic_actual) > 0:

        synthetic_mae, synthetic_rmse, synthetic_r2 = calculate_metrics(
            synthetic_actual,
            synthetic_predictions
        )

        print(
            "SYNTHETIC MAE :",
            round(synthetic_mae, 4)
        )

        print(
            "SYNTHETIC RMSE:",
            round(synthetic_rmse, 4)
        )

        print(
            "SYNTHETIC R²  :",
            round(synthetic_r2, 4)
        )

    else:

        synthetic_mae = np.nan
        synthetic_rmse = np.nan
        synthetic_r2 = np.nan

        print(
            "⚠ No SYNTHETIC records in test data."
        )

    # -----------------------------------------------------
    # Store model results
    # -----------------------------------------------------

    all_results.append({

        "MODEL": model_name,

        "OVERALL_MAE":
            overall_mae,

        "OVERALL_RMSE":
            overall_rmse,

        "OVERALL_R2":
            overall_r2,

        "REAL_ROWS":
            len(real_actual),

        "REAL_MAE":
            real_mae,

        "REAL_RMSE":
            real_rmse,

        "REAL_R2":
            real_r2,

        "SYNTHETIC_ROWS":
            len(synthetic_actual),

        "SYNTHETIC_MAE":
            synthetic_mae,

        "SYNTHETIC_RMSE":
            synthetic_rmse,

        "SYNTHETIC_R2":
            synthetic_r2
    })

    # -----------------------------------------------------
    # Store individual predictions
    # -----------------------------------------------------

    model_predictions = test_df[
        [
            "STATE",
            "DISTRICT",
            "YEAR",
            "COMMON_CRIME_SCORE",
            "DATA_SOURCE"
        ]
    ].copy()

    model_predictions[
        "PREDICTED_CRIME_SCORE"
    ] = predictions

    model_predictions[
        "ABSOLUTE_ERROR"
    ] = (
        model_predictions["COMMON_CRIME_SCORE"]
        -
        model_predictions["PREDICTED_CRIME_SCORE"]
    ).abs()

    model_predictions[
        "MODEL"
    ] = model_name

    prediction_results.append(
        model_predictions
    )

# ---------------------------------------------------------
# 13. CREATE RESULTS DATAFRAME
# ---------------------------------------------------------

results_df = pd.DataFrame(
    all_results
)

print("\n" + "=" * 70)
print("FINAL REAL vs SYNTHETIC COMPARISON")
print("=" * 70)

print(
    results_df.to_string(
        index=False
    )
)

# ---------------------------------------------------------
# 14. FIND BEST MODEL
# ---------------------------------------------------------

best_model_row = results_df.loc[
    results_df["OVERALL_RMSE"].idxmin()
]

print("\n" + "=" * 70)
print("BEST MODEL BASED ON OVERALL RMSE")
print("=" * 70)

print(
    "Model:",
    best_model_row["MODEL"]
)

print(
    "Overall MAE:",
    round(
        best_model_row["OVERALL_MAE"],
        4
    )
)

print(
    "Overall RMSE:",
    round(
        best_model_row["OVERALL_RMSE"],
        4
    )
)

print(
    "Overall R²:",
    round(
        best_model_row["OVERALL_R2"],
        4
    )
)

# ---------------------------------------------------------
# 15. SAVE COMPARISON RESULTS
# ---------------------------------------------------------

comparison_file = os.path.join(
    output_folder,
    "REAL_VS_SYNTHETIC_MODEL_RESULTS.csv"
)

results_df.to_csv(
    comparison_file,
    index=False
)

print("\n✓ Real vs Synthetic results saved")

print("File:")
print(comparison_file)

# ---------------------------------------------------------
# 16. SAVE ALL PREDICTIONS
# ---------------------------------------------------------

all_predictions_df = pd.concat(
    prediction_results,
    ignore_index=True
)

predictions_file = os.path.join(
    output_folder,
    "STEP9_ALL_MODEL_PREDICTIONS.csv"
)

all_predictions_df.to_csv(
    predictions_file,
    index=False
)

print("\n✓ All model predictions saved")

print("File:")
print(predictions_file)

# ---------------------------------------------------------
# 17. SAVE REAL TEST RECORDS
# ---------------------------------------------------------

real_test_df = test_df[
    test_df["DATA_SOURCE"]
    .astype(str)
    .str.upper()
    == "REAL"
].copy()

real_test_file = os.path.join(
    output_folder,
    "REAL_TEST_RECORDS.csv"
)

real_test_df.to_csv(
    real_test_file,
    index=False
)

print("\n✓ REAL test records saved")

print("File:")
print(real_test_file)

# ---------------------------------------------------------
# 18. SAVE SYNTHETIC TEST RECORDS
# ---------------------------------------------------------

synthetic_test_df = test_df[
    test_df["DATA_SOURCE"]
    .astype(str)
    .str.upper()
    == "SYNTHETIC"
].copy()

synthetic_test_file = os.path.join(
    output_folder,
    "SYNTHETIC_TEST_RECORDS.csv"
)

synthetic_test_df.to_csv(
    synthetic_test_file,
    index=False
)

print("\n✓ SYNTHETIC test records saved")

print("File:")
print(synthetic_test_file)

# ---------------------------------------------------------
# 19. FINAL SUMMARY
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("STEP 9 COMPLETED")
print("=" * 70)

print("\nTraining period:")
print("2001 - 2017")

print("\nTesting period:")
print("2018 - 2021")

print("\nTotal test records:")
print(len(test_df))

print("\nREAL test records:")
print(len(real_test_df))

print("\nSYNTHETIC test records:")
print(len(synthetic_test_df))

print("\nBest model:")
print(best_model_row["MODEL"])

print("\nOverall RMSE:")
print(
    round(
        best_model_row["OVERALL_RMSE"],
        4
    )
)

print("\n✓ Real vs Synthetic validation completed")

print("\nNext step:")
print("Review the REAL vs SYNTHETIC results before final model selection.")