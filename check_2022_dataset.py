import pandas as pd
import os
import glob

print("=" * 70)
print("        CHECKING 2022 CRIME AGAINST WOMEN DATASET")
print("=" * 70)

# ------------------------------------------------------------
# 1. FIND THE EXCEL FILE AUTOMATICALLY
# ------------------------------------------------------------

folder = r"C:\Users\Dharanica Lakshmi S\Downloads\EDA (PROJECT)"

print("\nSearching for Excel files...")

excel_files = glob.glob(os.path.join(folder, "*.xlsx"))

if len(excel_files) == 0:
    print("\nERROR: No Excel file found!")
    print("Make sure the downloaded 2022 Excel file is inside:")
    print(folder)
    input("\nPress Enter to exit...")
    exit()

print("\nExcel files found:")

for i, f in enumerate(excel_files, 1):
    size_kb = os.path.getsize(f) / 1024

    print(f"{i}. {os.path.basename(f)}")
    print(f"   Size: {size_kb:.2f} KB")

# ------------------------------------------------------------
# 2. SELECT THE 2022 FILE
# ------------------------------------------------------------

# We select the largest Excel file.
# This avoids filename/path problems.

file = max(excel_files, key=os.path.getsize)

print("\n" + "=" * 70)
print("SELECTED FILE")
print("=" * 70)

print("\nFile:")
print(os.path.basename(file))

print("\nLocation:")
print(file)

size = os.path.getsize(file)

print("\nFile size:")
print(f"{size / 1024:.2f} KB")

# ------------------------------------------------------------
# 3. CHECK WHETHER FILE IS EMPTY
# ------------------------------------------------------------

if size == 0:
    print("\nERROR: The Excel file is 0 KB.")
    print("Please download the file again.")
    input("\nPress Enter to exit...")
    exit()

print("\n✓ File is not empty.")

# ------------------------------------------------------------
# 4. READ EXCEL FILE
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("READING 2022 DATASET")
print("=" * 70)

try:

    df = pd.read_excel(
        file,
        engine="openpyxl"
    )

    print("\n✓ Excel file loaded successfully!")

except Exception as e:

    print("\nERROR while reading Excel file:")
    print(e)

    print("\nTry installing openpyxl using:")
    print("python -m pip install openpyxl")

    input("\nPress Enter to exit...")
    exit()

# ------------------------------------------------------------
# 5. BASIC INFORMATION
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("DATASET INFORMATION")
print("=" * 70)

print("\nRows:")
print(df.shape[0])

print("\nColumns:")
print(df.shape[1])

# ------------------------------------------------------------
# 6. COLUMN NAMES
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("COLUMN NAMES")
print("=" * 70)

for i, col in enumerate(df.columns, 1):
    print(f"{i}. {col}")

# ------------------------------------------------------------
# 7. FIRST 10 ROWS
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("FIRST 10 ROWS")
print("=" * 70)

print(df.head(10).to_string())

# ------------------------------------------------------------
# 8. MISSING VALUES
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("MISSING VALUES")
print("=" * 70)

print(df.isnull().sum())

# ------------------------------------------------------------
# 9. DATA TYPES
# ------------------------------------------------------------

print("\n" + "=" * 70)
print("DATA TYPES")
print("=" * 70)

print(df.dtypes)

# ------------------------------------------------------------
# 10. SAVE A CSV COPY
# ------------------------------------------------------------

output_file = os.path.join(
    folder,
    "RAW_2022_CRIME_DATA.csv"
)

df.to_csv(
    output_file,
    index=False
)

print("\n" + "=" * 70)
print("SUCCESS")
print("=" * 70)

print("\n2022 dataset successfully read!")

print("\nCSV copy created:")
print(output_file)

print("\nNow we have:")
print("✓ Historical district dataset")
print("✓ 2022 state-level dataset")

print("\nNext step:")
print("Clean and standardize the 2022 dataset.")

print("=" * 70)

input("\nPress Enter to exit...")