import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor

print("=" * 70)
print("STEP 3 - FEATURE SELECTION")
print("=" * 70)

# ---------------------------------------------------------
# 1. LOAD CORRECTED DATASET
# ---------------------------------------------------------

file = r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)\FEATURE_ENGINEERED_NO_LEAKAGE.csv"

print("\nLoading dataset...")

df = pd.read_csv(file)

print("✓ Dataset loaded")
print("Rows:", len(df))
print("Columns:", len(df.columns))


# ---------------------------------------------------------
# 2. FEATURES
# ---------------------------------------------------------

features = [
    "RAPE",
    "KIDNAPPING_ABDUCTION",
    "DOWRY_DEATHS",
    "ASSAULT",
    "INSULT",
    "CRUELTY",
    "IMPORTATION",
    "PREVIOUS_YEAR_CRIME",
    "CRIME_GROWTH_RATE",
    "PREVIOUS_3_YEAR_AVG"
]

target = "COMMON_CRIME_SCORE"


# ---------------------------------------------------------
# 3. CHECK FEATURES
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("CHECKING FEATURES")
print("=" * 70)

for feature in features:

    if feature in df.columns:
        print("✓", feature)

    else:
        print("❌ Missing:", feature)


# ---------------------------------------------------------
# 4. CORRELATION ANALYSIS
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("CORRELATION WITH CRIME SCORE")
print("=" * 70)

correlation = (
    df[features + [target]]
    .corr()[target]
    .drop(target)
    .sort_values(ascending=False)
)

print("\n")

print(correlation.to_string())


# ---------------------------------------------------------
# 5. RANDOM FOREST FEATURE IMPORTANCE
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("RANDOM FOREST FEATURE IMPORTANCE")
print("=" * 70)

X = df[features].copy()
y = df[target].copy()

# Handle infinite values
X = X.replace([np.inf, -np.inf], np.nan)

# Handle missing values
X = X.fillna(0)

print("\nTraining Random Forest...")

model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

model.fit(X, y)

print("✓ Random Forest trained")


# ---------------------------------------------------------
# 6. IMPORTANCE TABLE
# ---------------------------------------------------------

importance = pd.DataFrame({

    "FEATURE": features,

    "IMPORTANCE": model.feature_importances_

})

importance = importance.sort_values(
    by="IMPORTANCE",
    ascending=False
)

print("\nFeature importance ranking:\n")

print(
    importance.to_string(index=False)
)


# ---------------------------------------------------------
# 7. COMBINE RESULTS
# ---------------------------------------------------------

correlation_df = correlation.reset_index()

correlation_df.columns = [
    "FEATURE",
    "CORRELATION"
]

results = importance.merge(
    correlation_df,
    on="FEATURE"
)

results["ABS_CORRELATION"] = (
    results["CORRELATION"].abs()
)

results = results.sort_values(
    by="IMPORTANCE",
    ascending=False
)


# ---------------------------------------------------------
# 8. SAVE RESULTS
# ---------------------------------------------------------

output = r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)\FEATURE_SELECTION_RESULTS.csv"

results.to_csv(
    output,
    index=False
)

print("\n✓ Feature selection results saved")

print(output)


# ---------------------------------------------------------
# 9. PRINT FINAL SUMMARY
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("FEATURE SELECTION SUMMARY")
print("=" * 70)

print("""
We have measured:

1. Correlation with crime score
2. Random Forest feature importance

NO FEATURES HAVE BEEN DELETED YET.

We will decide the final features after examining
these results.
""")


print("\n" + "=" * 70)
print("STEP 3 COMPLETED")
print("=" * 70)

input("\nPress Enter to exit...")