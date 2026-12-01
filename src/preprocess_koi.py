
import pandas as pd

# Load NASA KOI dataset
df = pd.read_csv("data/raw/koi_training_data.csv")

print("Original dataset shape:", df.shape)

# Select useful numerical features
features = [
    "koi_period",
    "koi_duration",
    "koi_depth",
    "koi_prad",
    "koi_steff",
    "koi_slogg",
    "koi_kepmag"
]

target = "koi_disposition"

# Keep required columns
df = df[features + [target]].copy()

# Replace infinite values
df = df.replace([float("inf"), float("-inf")], float("nan"))

# Remove rows without classification labels
df = df.dropna(subset=[target])

# Convert target into numerical labels
df["target"] = df[target].map({
    "CANDIDATE": 1,
    "FALSE POSITIVE": 0
})

# Save processed dataset
df.to_csv("data/processed/koi_processed.csv", index=False)

print("\nProcessed dataset shape:", df.shape)

print("\nTarget distribution:")
print(df["target"].value_counts())

print("\nPreprocessing completed successfully!")
