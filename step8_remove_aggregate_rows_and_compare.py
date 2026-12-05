import pandas as pd
import numpy as np
import os

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

print("=" * 70)
print("STEP 8 - REMOVE AGGREGATE ROWS AND RE-EVALUATE 3 ML MODELS")
print("=" * 70)

# ---------------------------------------------------------
# 1. FILE PATH
# ---------------------------------------------------------

input_file = r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)\ML\REDUCED_ML_DATASET.csv"

# If the above file does not exist, use the actual path:
# C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)\ML\REDUCED_ML_DATASET.csv

output_folder = r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)\ML\STEP8"

os.makedirs(output_folder, exist_ok=True)

# ---------------------------------------------------------
# 2. LOAD DATA
# ---------------------------------------------------------

print("\nLoading reduced ML dataset...")

df = pd.read_csv(input_file)

print("✓ Dataset loaded")
print("Rows:", len(df))
print("Columns:", len(df.columns))

# ---------------------------------------------------------
# 3. CHECK AGGREGATE ROWS
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("CHECKING AGGREGATE ROWS")
print("=" * 70)

aggregate_keywords = [
    "TOTAL",
    "TOTAL DISTRICT",
    "TOTAL DISTRICT(S)",
    "DISTRICT TOTAL"
]

state_text = df["STATE"].astype(str).str.upper().str.strip()
district_text = df["DISTRICT"].astype(str).str.upper().str.strip()

aggregate_mask = (
    district_text.str.contains(
        "TOTAL",
        case=False,
        na=False
    )
    |
    state_text.str.contains(
        "TOTAL",
        case=False,
        na=False
    )
)

aggregate_rows = df[aggregate_mask].copy()

print("\nAggregate rows found:", len(aggregate_rows))

if len(aggregate_rows) > 0:
    print("\nExamples of aggregate rows:")

    print(
        aggregate_rows[
            ["STATE", "DISTRICT", "YEAR"]
        ].head(20).to_string(index=False)
    )

# ---------------------------------------------------------
# 4. REMOVE AGGREGATE ROWS
# ---------------------------------------------------------

clean_df = df[~aggregate_mask].copy()

print("\n" + "=" * 70)
print("AFTER REMOVING AGGREGATE ROWS")
print("=" * 70)

print("Original rows:", len(df))
print("Aggregate rows removed:", len(aggregate_rows))
print("Remaining rows:", len(clean_df))

# ---------------------------------------------------------
# 5. SAVE CLEAN DISTRICT DATA
# ---------------------------------------------------------

clean_file = os.path.join(
    output_folder,
    "DISTRICT_ONLY_ML_DATASET.csv"
)

clean_df.to_csv(
    clean_file,
    index=False
)

print("\n✓ District-only dataset saved")
print("File:")
print(clean_file)

# ---------------------------------------------------------
# 6. TRAIN / TEST SPLIT
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("CREATING TIME-BASED TRAIN / TEST SPLIT")
print("=" * 70)

clean_df = clean_df.sort_values(
    by=["YEAR", "STATE", "DISTRICT"]
).reset_index(drop=True)

train_df = clean_df[
    clean_df["YEAR"] <= 2017
].copy()

test_df = clean_df[
    clean_df["YEAR"] >= 2018
].copy()

print("\nTraining years:")
print(train_df["YEAR"].min(), "-", train_df["YEAR"].max())

print("Training rows:", len(train_df))

print("\nTesting years:")
print(test_df["YEAR"].min(), "-", test_df["YEAR"].max())

print("Testing rows:", len(test_df))

# ---------------------------------------------------------
# 7. FEATURES AND TARGET
# ---------------------------------------------------------

features = [
    "CRUELTY",
    "PREVIOUS_YEAR_CRIME",
    "RAPE",
    "ASSAULT",
    "KIDNAPPING_ABDUCTION"
]

target = "COMMON_CRIME_SCORE"

X_train = train_df[features]
y_train = train_df[target]

X_test = test_df[features]
y_test = test_df[target]

print("\nFeatures used:")

for feature in features:
    print("✓", feature)

print("\nTarget:")
print("✓", target)

# ---------------------------------------------------------
# 8. FUNCTION FOR MODEL EVALUATION
# ---------------------------------------------------------

def evaluate_model(model, model_name):

    print("\n" + "-" * 60)
    print("Training:", model_name)
    print("-" * 60)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            predictions
        )
    )

    r2 = r2_score(
        y_test,
        predictions
    )

    print("✓ Model trained")
    print("MAE :", round(mae, 4))
    print("RMSE:", round(rmse, 4))
    print("R²  :", round(r2, 4))

    return {
        "MODEL": model_name,
        "MAE": mae,
        "RMSE": rmse,
        "R2_SCORE": r2
    }

# ---------------------------------------------------------
# 9. TRAIN 3 MODELS
# ---------------------------------------------------------

results = []

# Linear Regression
linear_model = LinearRegression()

results.append(
    evaluate_model(
        linear_model,
        "Linear Regression"
    )
)

# Random Forest
random_forest = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

results.append(
    evaluate_model(
        random_forest,
        "Random Forest"
    )
)

# Gradient Boosting
gradient_boosting = GradientBoostingRegressor(
    n_estimators=100,
    random_state=42
)

results.append(
    evaluate_model(
        gradient_boosting,
        "Gradient Boosting"
    )
)

# ---------------------------------------------------------
# 10. MODEL COMPARISON
# ---------------------------------------------------------

results_df = pd.DataFrame(results)

print("\n" + "=" * 70)
print("MODEL COMPARISON - DISTRICT ONLY")
print("=" * 70)

print(
    results_df.to_string(index=False)
)

# ---------------------------------------------------------
# 11. FIND BEST MODEL
# ---------------------------------------------------------

best_model = results_df.loc[
    results_df["RMSE"].idxmin()
]

print("\n" + "=" * 70)
print("BEST MODEL")
print("=" * 70)

print("Model:", best_model["MODEL"])
print("MAE :", round(best_model["MAE"], 4))
print("RMSE:", round(best_model["RMSE"], 4))
print("R²  :", round(best_model["R2_SCORE"], 4))

# ---------------------------------------------------------
# 12. SAVE MODEL COMPARISON
# ---------------------------------------------------------

comparison_file = os.path.join(
    output_folder,
    "STEP8_MODEL_COMPARISON.csv"
)

results_df.to_csv(
    comparison_file,
    index=False
)

print("\n✓ Model comparison saved")

print("File:")
print(comparison_file)

# ---------------------------------------------------------
# 13. FINAL SUMMARY
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("STEP 8 COMPLETED")
print("=" * 70)

print("\nOriginal rows:", len(df))
print("Aggregate rows removed:", len(aggregate_rows))
print("District-only rows:", len(clean_df))

print("\nTraining rows:", len(train_df))
print("Testing rows:", len(test_df))

print("\nBest model:")
print(best_model["MODEL"])

print("\n✓ Aggregate-row check completed")
print("✓ District-only dataset created")
print("✓ Train/Test split created")
print("✓ 3 models trained")
print("✓ Models compared")

print("\nNext step:")
print("Review the new model results before final model selection.")