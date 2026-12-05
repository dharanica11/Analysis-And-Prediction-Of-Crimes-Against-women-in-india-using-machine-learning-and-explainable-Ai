import os
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

print("=" * 70)
print("STEP 19 - MODEL EXPLAINABILITY AND FEATURE IMPORTANCE")
print("=" * 70)

# ------------------------------------------------------------
# 1. FIND THE HISTORICAL TRAINING DATASET
# ------------------------------------------------------------

possible_files = [
    r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)\MASTER_DISTRICT_DATA.csv",
    r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)\ML\MASTER_DISTRICT_DATA.csv",
    r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)\MASTER_DISTRICT_DATA_WITH_FEATURES.csv",
    r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)\ML\STEP8\TRAIN_TEST\TRAIN_DATA.csv",
    r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)\ML\STEP14\TRAIN_DATA.csv",
    r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)\ML\STEP13\TRAIN_DATA.csv"
]

print("\nChecking historical training dataset...")

historical_file = None

for file in possible_files:
    if os.path.exists(file):
        historical_file = file
        break

if historical_file is None:
    print("X Historical training dataset not found.")
    print("\nWe need to locate the exact historical CSV.")
    input("\nPress Enter to exit...")
    raise SystemExit

print("✓ Historical dataset found")
print("File:", historical_file)

# ------------------------------------------------------------
# 2. LOAD DATA
# ------------------------------------------------------------

print("\nLoading historical dataset...")

df = pd.read_csv(historical_file)

print("✓ Historical dataset loaded")
print("Rows:", len(df))
print("Columns:", len(df.columns))

# ------------------------------------------------------------
# 3. REQUIRED FEATURES
# ------------------------------------------------------------

features = [
    "CRUELTY",
    "PREVIOUS_YEAR_CRIME",
    "RAPE",
    "ASSAULT",
    "KIDNAPPING_ABDUCTION"
]

target = "COMMON_CRIME_SCORE"

print("\nChecking required columns...")

missing_columns = []

for col in features + [target]:
    if col in df.columns:
        print("✓", col)
    else:
        print("X Missing:", col)
        missing_columns.append(col)

if missing_columns:
    print("\nRequired columns are missing.")
    print("Missing:", missing_columns)
    input("\nPress Enter to exit...")
    raise SystemExit

# ------------------------------------------------------------
# 4. PREPARE MODEL DATA
# ------------------------------------------------------------

print("\nPreparing explainability dataset...")

model_df = df[features + [target]].copy()

model_df = model_df.dropna()

print("Final explainability rows:", len(model_df))

X = model_df[features]
y = model_df[target]

# ------------------------------------------------------------
# 5. TRAIN LINEAR REGRESSION
# ------------------------------------------------------------

print("\nTraining Linear Regression model...")

model = LinearRegression()

model.fit(X, y)

print("✓ Linear Regression trained")

# ------------------------------------------------------------
# 6. ORIGINAL COEFFICIENTS
# ------------------------------------------------------------

original_coefficients = pd.DataFrame({
    "FEATURE": features,
    "COEFFICIENT": model.coef_,
    "ABSOLUTE_COEFFICIENT": abs(model.coef_)
})

print("\nOriginal model coefficients:")
print(original_coefficients.to_string(index=False))

print("\nIntercept:", model.intercept_)

# ------------------------------------------------------------
# 7. STANDARDIZE FEATURES
# ------------------------------------------------------------

print("\nStandardizing features...")

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

standardized_model = LinearRegression()

standardized_model.fit(X_scaled, y)

standardized_coefficients = pd.DataFrame({
    "FEATURE": features,
    "STANDARDIZED_COEFFICIENT": standardized_model.coef_,
    "ABSOLUTE_STANDARDIZED_COEFFICIENT":
        abs(standardized_model.coef_)
})

standardized_coefficients = standardized_coefficients.sort_values(
    by="ABSOLUTE_STANDARDIZED_COEFFICIENT",
    ascending=False
)

# ------------------------------------------------------------
# 8. FEATURE IMPORTANCE PERCENTAGE
# ------------------------------------------------------------

total_importance = standardized_coefficients[
    "ABSOLUTE_STANDARDIZED_COEFFICIENT"
].sum()

standardized_coefficients["IMPORTANCE_PERCENTAGE"] = (
    standardized_coefficients[
        "ABSOLUTE_STANDARDIZED_COEFFICIENT"
    ] / total_importance
) * 100

print("\nStandardized feature importance:")
print(
    standardized_coefficients.to_string(index=False)
)

# ------------------------------------------------------------
# 9. SAVE RESULTS
# ------------------------------------------------------------

OUTPUT_DIR = (
    r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)"
    r"\ML\STEP19\EXPLAINABILITY"
)

os.makedirs(OUTPUT_DIR, exist_ok=True)

original_file = os.path.join(
    OUTPUT_DIR,
    "ORIGINAL_LINEAR_REGRESSION_COEFFICIENTS.csv"
)

standardized_file = os.path.join(
    OUTPUT_DIR,
    "STANDARDIZED_FEATURE_IMPORTANCE.csv"
)

original_coefficients.to_csv(
    original_file,
    index=False
)

standardized_coefficients.to_csv(
    standardized_file,
    index=False
)

print("\n✓ Original coefficients saved")
print("File:", original_file)

print("\n✓ Standardized feature importance saved")
print("File:", standardized_file)

# ------------------------------------------------------------
# 10. FINAL RESULT
# ------------------------------------------------------------

top_feature = standardized_coefficients.iloc[0]["FEATURE"]

print("\n" + "=" * 70)
print("STEP 19 COMPLETED")
print("=" * 70)

print("\nTop standardized feature:")
print(top_feature)

print("\nFeature importance ranking:")

for i, row in standardized_coefficients.reset_index(drop=True).iterrows():

    print(
        f"{i + 1}. {row['FEATURE']} : "
        f"{row['IMPORTANCE_PERCENTAGE']:.2f}%"
    )

print("\n✓ Model coefficients analyzed")
print("✓ Features standardized")
print("✓ Feature importance calculated")
print("✓ Explainability results saved")

input("\nPress Enter to exit...")