import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
df = pd.read_csv("data/raw/exoplanets.csv")

print("Dataset Shape:", df.shape)

print("\nFirst 5 Rows:")
print(df.head())

print("\nColumn Names:")
print(df.columns.tolist())
print("\nMissing Values:")
print(df.isnull().sum().sort_values(ascending=False).head(20))
features = [
    "pl_name",
    "pl_rade",
    "pl_bmasse",
    "pl_orbper",
    "pl_eqt"
]

print(df[features].describe())
plt.figure(figsize=(8, 5))

sns.histplot(df["pl_rade"].dropna(), bins=30)

plt.title("Distribution of Exoplanet Radii")
plt.xlabel("Planet Radius (Earth Radii)")
plt.ylabel("Number of Planets")

plt.show()