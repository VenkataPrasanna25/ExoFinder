
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("data/processed/feature_engineered.csv")

sns.set_theme(style="whitegrid")

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# 1. Radius distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["pl_rade"].dropna(), bins=30)
plt.title("Exoplanet Radius Distribution")
plt.xlabel("Radius (Earth Radii)")
plt.ylabel("Number of Planets")
plt.show()

# 2. Mass distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["pl_bmasse"].dropna(), bins=30)
plt.title("Exoplanet Mass Distribution")
plt.xlabel("Mass (Earth Masses)")
plt.ylabel("Number of Planets")
plt.show()

# 3. Orbital period
plt.figure(figsize=(8, 5))
sns.histplot(df["orbital_period_years"].dropna(), bins=30)
plt.title("Orbital Period Distribution")
plt.xlabel("Orbital Period (Years)")
plt.ylabel("Number of Planets")
plt.show()

# 4. Temperature distribution
plt.figure(figsize=(8, 5))
sns.histplot(df["pl_eqt"].dropna(), bins=30)
plt.title("Exoplanet Temperature Distribution")
plt.xlabel("Temperature (Kelvin)")
plt.ylabel("Number of Planets")
plt.show()

# 5. Correlation heatmap
columns = [
    "pl_rade",
    "pl_bmasse",
    "pl_orbper",
    "pl_eqt",
    "orbital_period_years",
    "relative_density"
]

correlation = df[columns].corr()

plt.figure(figsize=(10, 7))
sns.heatmap(correlation, annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Exoplanet Feature Correlation")
plt.show()

print("All visualizations completed!")
