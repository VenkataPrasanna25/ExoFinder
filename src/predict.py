
import joblib
import pandas as pd

# Load trained model
model = joblib.load("models/exoplanet_model.pkl")

# Sample planetary observation
new_data = pd.DataFrame([{
    "koi_period": 10.5,
    "koi_duration": 3.2,
    "koi_depth": 500,
    "koi_prad": 1.5,
    "koi_steff": 5500,
    "koi_slogg": 4.4,
    "koi_kepmag": 12.5
}])

# Predict
prediction = model.predict(new_data)[0]

probabilities = model.predict_proba(new_data)[0]

print("\nEXOFINDER PREDICTION")
print("--------------------")

if prediction == 1:
    print("Result: Planet Candidate")
else:
    print("Result: False Positive")

print("\nPrediction probabilities:")

for label, probability in zip(
    model.classes_,
    probabilities
):
    name = "Candidate" if label == 1 else "False Positive"
    print(f"{name}: {probability * 100:.2f}%")
