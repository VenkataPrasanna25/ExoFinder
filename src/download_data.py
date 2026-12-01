
import pandas as pd

# NASA Exoplanet Archive TAP query
url = (
    "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?"
    "query=select+*+from+pscomppars"
    "&format=csv"
)

print("Downloading exoplanet data...")

df = pd.read_csv(url)

print("Download completed!")

print("Dataset shape:", df.shape)

print(df.head())

# Save raw dataset
df.to_csv("data/raw/exoplanets.csv", index=False)

print("Dataset saved successfully!")