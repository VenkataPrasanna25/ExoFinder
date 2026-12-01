
import pandas as pd

# Load cleaned dataset
df = pd.read_csv("data/processed/cleaned_exoplanets.csv")

# Convert orbital period from days to years
df["orbital_period_years"] = df["pl_orbper"] / 365.25

# Calculate density relative to Earth
df["relative_density"] = df["pl_bmasse"] / (df["pl_rade"] ** 3)

# Display new features
print("Updated Dataset:")
print(df.head())

print("\nNew Feature Statistics:")
print(df[["orbital_period_years", "relative_density"]].describe())

# Save feature-engineered dataset
df.to_csv(
    "data/processed/feature_engineered.csv",
    index=False
)

print("\nFeature engineering completed successfully!")
