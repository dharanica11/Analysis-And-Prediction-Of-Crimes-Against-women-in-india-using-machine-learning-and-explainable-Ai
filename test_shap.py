import pandas as pd

# --------------------------------------------------
# VERIFIED MODEL
# --------------------------------------------------

features = [
    "CRUELTY",
    "PREVIOUS_YEAR_CRIME",
    "RAPE",
    "ASSAULT",
    "KIDNAPPING_ABDUCTION"
]

coefficients = {
    "CRUELTY": 0.944011,
    "PREVIOUS_YEAR_CRIME": 0.114036,
    "RAPE": 0.893822,
    "ASSAULT": 1.012122,
    "KIDNAPPING_ABDUCTION": 0.892976
}

intercept = 6.243433361391283


# --------------------------------------------------
# LOAD 2022 DATA
# --------------------------------------------------

file_path = (
    r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)"
    r"\ML\STEP14\FINAL_MODEL_2022\FINAL_2022_PREDICTIONS.csv"
)

df = pd.read_csv(file_path)


# --------------------------------------------------
# SELECT ANDHRA PRADESH
# --------------------------------------------------

row = df[
    df["STATE"].astype(str).str.strip().str.lower()
    == "andhra pradesh"
].iloc[0]

X = pd.DataFrame(
    [[row[f] for f in features]],
    columns=features
)


# --------------------------------------------------
# MODEL PREDICTION
# --------------------------------------------------

prediction = (
    intercept
    + sum(
        coefficients[f] * X.iloc[0][f]
        for f in features
    )
)

print("\n====================================")
print("SHAP MODEL VERIFICATION")
print("====================================")

print("State:", row["STATE"])
print("Year:", row["YEAR"])

print("\nModel Prediction:", prediction)
print("Saved Prediction:", row["PREDICTED_CRIME_SCORE"])
print(
    "Difference:",
    prediction - row["PREDICTED_CRIME_SCORE"]
)


# --------------------------------------------------
# BACKGROUND DATA
# --------------------------------------------------

background = pd.DataFrame(
    [[df[f].mean() for f in features]],
    columns=features
)

background_values = background.iloc[0]


# --------------------------------------------------
# SHAP VALUES FOR LINEAR MODEL
# --------------------------------------------------

shap_values = {}

for feature in features:

    shap_values[feature] = (
        coefficients[feature]
        * (
            X.iloc[0][feature]
            - background_values[feature]
        )
    )


# --------------------------------------------------
# BASE VALUE
# --------------------------------------------------

base_value = intercept + sum(
    coefficients[f] * background_values[f]
    for f in features
)


# --------------------------------------------------
# DISPLAY SHAP VALUES
# --------------------------------------------------

print("\n====================================")
print("SHAP VALUES")
print("====================================")

for feature in features:
    print(
        f"{feature}: "
        f"{shap_values[feature]:.6f}"
    )


# --------------------------------------------------
# BASE VALUE
# --------------------------------------------------

print("\n====================================")
print("BASE VALUE")
print("====================================")

print(base_value)


# --------------------------------------------------
# SHAP TOTAL
# --------------------------------------------------

shap_total = (
    base_value
    + sum(shap_values.values())
)

print("\n====================================")
print("SHAP TOTAL")
print("====================================")

print(shap_total)

print("\nModel prediction:", prediction)

print(
    "Difference:",
    shap_total - prediction
)