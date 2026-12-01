
import pandas as pd
from urllib.parse import quote

# NASA Kepler KOI DR25 dataset
query = """
SELECT
    kepid,
    kepoi_name,
    koi_disposition,
    koi_period,
    koi_duration,
    koi_depth,
    koi_prad,
    koi_steff,
    koi_slogg,
    koi_kepmag
FROM q1_q17_dr25_koi
WHERE koi_disposition IN ('CANDIDATE', 'FALSE POSITIVE')
"""

url = (
    "https://exoplanetarchive.ipac.caltech.edu/TAP/sync?"
    f"query={quote(query)}&format=csv"
)

print("Downloading labelled NASA dataset...")

df = pd.read_csv(url)

print("\nDownload successful!")
print("Dataset shape:", df.shape)

print("\nClassification counts:")
print(df["koi_disposition"].value_counts())

print("\nFirst five records:")
print(df.head())

# Save dataset
df.to_csv("data/raw/koi_training_data.csv", index=False)

print("\nKOI dataset saved successfully!")
