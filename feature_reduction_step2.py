import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestRegressor

print("=" * 70)
print("STEP 2 - FEATURE REDUCTION ANALYSIS")
print("=" * 70)

# ---------------------------------------------------------
# 1. LOAD FEATURE-ENGINEERED DATASET
# ---------------------------------------------------------

file = r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)\FEATURE_ENGINEERED_STEP1.csv"

print("\nLoading dataset...")

df = pd.read_csv(file)

print("✓ Dataset loaded successfully")
print("Rows:", len(df))
print("Columns:", len(df.columns))


# ---------------------------------------------------------
# 2. FEATURES WE WANT TO ANALYSE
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
    "ROLLING_3_YEAR_AVG"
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
print("CORRELATION WITH COMMON CRIME SCORE")
print("=" * 70)

correlation = (
    df[features + [target]]
    .corr()[target]
    .drop(target)
    .sort_values(ascending=False)
)

print("\nFeature correlation with target:\n")

print(correlation)


# ---------------------------------------------------------
# 5. RANDOM FOREST FEATURE IMPORTANCE
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("RANDOM FOREST FEATURE IMPORTANCE")
print("=" * 70)

X = df[features].copy()
y = df[target].copy()

# Replace infinite values
X = X.replace([np.inf, -np.inf], np.nan)

# Fill missing values
X = X.fillna(0)

# Create Random Forest model
model = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

print("\nTraining Random Forest...")

model.fit(X, y)

print("✓ Random Forest trained")


# ---------------------------------------------------------
# 6. FEATURE IMPORTANCE TABLE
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

print(importance.to_string(index=False))


# ---------------------------------------------------------
# 7. SAVE FEATURE IMPORTANCE
# ---------------------------------------------------------

importance_file = r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)\FEATURE_IMPORTANCE.csv"

importance.to_csv(
    importance_file,
    index=False
)

print("\n✓ Feature importance saved")

print(importance_file)


# ---------------------------------------------------------
# 8. CORRELATION TABLE SAVE
# ---------------------------------------------------------

correlation_file = r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)\FEATURE_CORRELATION.csv"

correlation_df = correlation.reset_index()

correlation_df.columns = [
    "FEATURE",
    "CORRELATION_WITH_CRIME"
]

correlation_df.to_csv(
    correlation_file,
    index=False
)

print("\n✓ Correlation results saved")

print(correlation_file)


# ---------------------------------------------------------
# 9. FEATURE IMPORTANCE GRAPH
# ---------------------------------------------------------

plt.figure(figsize=(10, 6))

plt.barh(
    importance["FEATURE"],
    importance["IMPORTANCE"]
)

plt.xlabel("Feature Importance")

plt.ylabel("Features")

plt.title(
    "Feature Importance for Crime Prediction"
)

plt.gca().invert_yaxis()

plt.tight_layout()

graph_file = r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)\FEATURE_IMPORTANCE_GRAPH.png"

plt.savefig(graph_file)

plt.show()

print("\n✓ Feature importance graph saved")

print(graph_file)


# ---------------------------------------------------------
# 10. FINAL MESSAGE
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("FEATURE REDUCTION ANALYSIS COMPLETED")
print("=" * 70)

print("""
We have NOT removed any features yet.

We have identified:

1. Correlation of each feature with crime score
2. Random Forest feature importance
3. Feature ranking

Next step:
We will use these results to decide which features
should be retained for the ML models.
""")

input("\nPress Enter to exit...")