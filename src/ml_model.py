
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

import matplotlib.pyplot as plt

# Load processed dataset
df = pd.read_csv("data/processed/koi_processed.csv")

# Select input features
features = [
    "koi_period",
    "koi_duration",
    "koi_depth",
    "koi_prad",
    "koi_steff",
    "koi_slogg",
    "koi_kepmag"
]

X = df[features]
y = df["target"]

# Split data into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training records:", len(X_train))
print("Testing records:", len(X_test))

# Create machine learning pipeline
model = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("classifier", RandomForestClassifier(
        n_estimators=200,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    ))
])

# Train model
print("\nTraining Random Forest model...")

model.fit(X_train, y_train)

print("Training completed!")

# Make predictions
predictions = model.predict(X_test)

# Evaluate model
accuracy = accuracy_score(y_test, predictions)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")

report = classification_report(
    y_test,
    predictions,
    target_names=["False Positive", "Candidate"],
    output_dict=True
)

print(classification_report(
    y_test,
    predictions,
    target_names=["False Positive", "Candidate"]
))

# Save evaluation results
joblib.dump(
    {
        "accuracy": accuracy,
        "report": report
    },
    "models/evaluation_results.pkl"
)

print("\nEvaluation results saved successfully!")

# Confusion matrix
cm = confusion_matrix(y_test, predictions)
joblib.dump(
    cm,
    "models/confusion_matrix.pkl"
)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["False Positive", "Candidate"]
)

display.plot(cmap="Blues")
plt.title("Exoplanet Classification - Confusion Matrix")
plt.show()

# Save trained model
joblib.dump(model, "models/exoplanet_model.pkl")

print("\nModel saved successfully!")
