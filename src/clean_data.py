
import pandas as pd

# Load original NASA dataset
df = pd.read_csv("data/raw/exoplanets.csv")

print("Original dataset:", df.shape)

# Select important columns
features = [
    "pl_name",
    "pl_rade",
    "pl_bmasse",
    "pl_orbper",
    "pl_eqt"
]

df = df[features].copy()

# Remove duplicate planets
df = df.drop_duplicates(subset="pl_name")

# Convert numerical columns
numeric_columns = [
    "pl_rade",
    "pl_bmasse",
    "pl_orbper",
    "pl_eqt"
]

for col in numeric_columns:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Replace invalid physical measurements with missing values
for col in numeric_columns:
    df.loc[df[col] <= 0, col] = float("nan")

# Remove rows with no usable numerical measurements
df = df.dropna(subset=numeric_columns, how="all")

print("Cleaned dataset:", df.shape)

print("\nMissing values after cleaning:")
print(df.isnull().sum())

# Save cleaned data
df.to_csv("data/processed/cleaned_exoplanets.csv", index=False)

print("\nCleaned dataset saved successfully!")
