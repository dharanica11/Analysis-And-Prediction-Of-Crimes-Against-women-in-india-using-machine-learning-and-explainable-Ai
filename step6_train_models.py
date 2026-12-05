import pandas as pd
import numpy as np
import os

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("=" * 70)
print("STEP 6 - TRAINING AND COMPARING 3 ML MODELS")
print("=" * 70)

# ---------------------------------------------------------
# 1. FILE PATHS
# ---------------------------------------------------------

train_file = r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)\ML\TRAIN_TEST\TRAIN_DATA.csv"

test_file = r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)\ML\TRAIN_TEST\TEST_DATA.csv"

output_folder = r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)\ML\MODEL_RESULTS"

os.makedirs(output_folder, exist_ok=True)

# ---------------------------------------------------------
# 2. LOAD TRAINING DATA
# ---------------------------------------------------------

print("\nLoading training data...")

train_df = pd.read_csv(train_file)

print("✓ Training data loaded")
print("Training rows:", len(train_df))

# ---------------------------------------------------------
# 3. LOAD TESTING DATA
# ---------------------------------------------------------

print("\nLoading testing data...")

test_df = pd.read_csv(test_file)

print("✓ Testing data loaded")
print("Testing rows:", len(test_df))

# ---------------------------------------------------------
# 4. DEFINE FEATURES AND TARGET
# ---------------------------------------------------------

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

print("\nTarget:")
print("✓", target)

# ---------------------------------------------------------
# 5. CREATE X AND y
# ---------------------------------------------------------

X_train = train_df[features]
y_train = train_df[target]

X_test = test_df[features]
y_test = test_df[target]

print("\nTraining features shape:", X_train.shape)
print("Training target shape:", y_train.shape)

print("Testing features shape:", X_test.shape)
print("Testing target shape:", y_test.shape)

# ---------------------------------------------------------
# 6. CREATE THE 3 MODELS
# ---------------------------------------------------------

models = {

    "Linear Regression":
        LinearRegression(),

    "Random Forest":
        RandomForestRegressor(
            n_estimators=200,
            random_state=42,
            n_jobs=-1
        ),

    "Gradient Boosting":
        GradientBoostingRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=3,
            random_state=42
        )
}

# ---------------------------------------------------------
# 7. TRAIN AND TEST MODELS
# ---------------------------------------------------------

results = []

predictions = {}

print("\n" + "=" * 70)
print("MODEL TRAINING")
print("=" * 70)

for model_name, model in models.items():

    print("\nTraining:", model_name)

    # Train model
    model.fit(X_train, y_train)

    print("✓ Model trained")

    # Predict test data
    y_pred = model.predict(X_test)

    predictions[model_name] = y_pred

    print("✓ Test predictions generated")

    # -----------------------------------------------------
    # Calculate evaluation metrics
    # -----------------------------------------------------

    mae = mean_absolute_error(y_test, y_pred)

    rmse = np.sqrt(
        mean_squared_error(y_test, y_pred)
    )

    r2 = r2_score(y_test, y_pred)

    results.append({
        "MODEL": model_name,
        "MAE": mae,
        "RMSE": rmse,
        "R2_SCORE": r2
    })

    print("MAE :", round(mae, 4))
    print("RMSE:", round(rmse, 4))
    print("R²  :", round(r2, 4))

# ---------------------------------------------------------
# 8. CREATE MODEL COMPARISON TABLE
# ---------------------------------------------------------

results_df = pd.DataFrame(results)

print("\n" + "=" * 70)
print("MODEL COMPARISON")
print("=" * 70)

print(
    results_df.to_string(index=False)
)

# ---------------------------------------------------------
# 9. IDENTIFY BEST MODEL
# ---------------------------------------------------------

# Lower RMSE is better
best_model_row = results_df.loc[
    results_df["RMSE"].idxmin()
]

best_model = best_model_row["MODEL"]

print("\n" + "=" * 70)
print("BEST MODEL")
print("=" * 70)

print("Best model based on lowest RMSE:")
print(best_model)

# ---------------------------------------------------------
# 10. SAVE RESULTS
# ---------------------------------------------------------

results_file = os.path.join(
    output_folder,
    "MODEL_COMPARISON_RESULTS.csv"
)

results_df.to_csv(
    results_file,
    index=False
)

print("\n✓ Model comparison saved")

print("File:")
print(results_file)

# ---------------------------------------------------------
# 11. SAVE TEST PREDICTIONS
# ---------------------------------------------------------

prediction_df = test_df[
    [
        "STATE",
        "DISTRICT",
        "YEAR",
        "COMMON_CRIME_SCORE",
        "DATA_SOURCE"
    ]
].copy()

prediction_df["LINEAR_REGRESSION_PREDICTION"] = predictions[
    "Linear Regression"
]

prediction_df["RANDOM_FOREST_PREDICTION"] = predictions[
    "Random Forest"
]

prediction_df["GRADIENT_BOOSTING_PREDICTION"] = predictions[
    "Gradient Boosting"
]

prediction_file = os.path.join(
    output_folder,
    "TEST_PREDICTIONS.csv"
)

prediction_df.to_csv(
    prediction_file,
    index=False
)

print("\n✓ Test predictions saved")

print("File:")
print(prediction_file)

# ---------------------------------------------------------
# 12. FINAL SUMMARY
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("STEP 6 COMPLETED")
print("=" * 70)

print("\nModels trained:")
print("1. Linear Regression")
print("2. Random Forest Regression")
print("3. Gradient Boosting Regression")

print("\nEvaluation metrics:")
print("1. MAE")
print("2. RMSE")
print("3. R² Score")

print("\nBest model:")
print(best_model)

print("\n✓ All 3 models trained and tested successfully!")

print("\nNext step:")
print("Analyze model performance and select the final model.")