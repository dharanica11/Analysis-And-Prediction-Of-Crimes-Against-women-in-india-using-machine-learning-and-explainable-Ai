
import pandas as pd
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
STATE_CSV_PATH = PROJECT_ROOT / "CLEAN_2022_STATE_DATA.csv"

print("=" * 60)
print("STATE DATASET DIAGNOSTIC")
print("=" * 60)

print("\nFile path:", STATE_CSV_PATH)
print("File exists:", STATE_CSV_PATH.exists())

if STATE_CSV_PATH.exists():
    try:
        state_df = pd.read_csv(STATE_CSV_PATH)

        print("\nDataset shape:", state_df.shape)
        print("\nColumn names:")
        print(state_df.columns.tolist())

        print("\nFirst 3 rows:")
        print(state_df.head(3).to_string())

        print("\nData types:")
        print(state_df.dtypes.to_string())

    except Exception as e:
        print("\nError reading CSV:", e)

else:
    print("\nCSV file not found!")
    print("Check whether STATE_2022_CLEANED.csv")
    print("exists in your main EDA (PROJECT) folder.")