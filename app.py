
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent

# Page configuration
st.set_page_config(
    page_title="ExoFinder",
    page_icon="🪐",
    layout="wide"
)

# Load model
model = joblib.load(BASE_DIR / "models" / "exoplanet_model.pkl")
evaluation = joblib.load(
    BASE_DIR / "models" / "evaluation_results.pkl"
)
cm = joblib.load(
    BASE_DIR / "models" / "confusion_matrix.pkl"
)
# Load NASA data
df = pd.read_csv(
    BASE_DIR / "data" / "processed" / "feature_engineered.csv"
)
st.write("Dataset columns:", df.columns.tolist())

# Application title
st.title("🪐 ExoFinder")
st.subheader("AI-Powered Exoplanet Analysis System")

st.write(
    "Explore exoplanet data and classify Kepler observations "
    "using Machine Learning."
)

st.divider()
# Dashboard Metrics

st.header("📡 Exoplanet Dataset Overview")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Total Exoplanets",
        f"{len(df):,}"
    )

with col2:
    st.metric(
        "Average Planet Radius",
        f"{df['pl_rade'].mean():.2f} R⊕"
    )

with col3:
    st.metric(
        "Median Orbital Period",
        f"{df['pl_orbper'].median():.2f} Days"
    )
# Dashboard metrics
col1, col2, col3 = st.columns(3)

col1.metric("Confirmed Exoplanets", f"{len(df):,}")
col2.metric("ML Algorithm", "Random Forest")
col3.metric("Planetary Dataset", "NASA")

st.divider()

# Prediction section
st.header("🔭 Exoplanet Classification")

st.write("Enter the observation measurements below.")

with st.form("prediction_form"):

    col1, col2 = st.columns(2)

    with col1:
        period = st.number_input(
            "Orbital Period (days)",
            min_value=0.001,
            value=10.5
        )

        duration = st.number_input(
            "Transit Duration (hours)",
            min_value=0.001,
            value=3.2
        )

        depth = st.number_input(
            "Transit Depth (ppm)",
            min_value=0.001,
            value=500.0
        )

        radius = st.number_input(
            "Planet Radius (Earth Radii)",
            min_value=0.001,
            value=1.5
        )

    with col2:
        temperature = st.number_input(
            "Stellar Temperature (K)",
            min_value=1.0,
            value=5500.0
        )

        gravity = st.number_input(
            "Stellar Surface Gravity (log g)",
            value=4.4
        )

        magnitude = st.number_input(
            "Kepler Magnitude",
            value=12.5
        )

    submitted = st.form_submit_button(
        "Analyze Observation",
        use_container_width=True
    )

if submitted:

    input_data = pd.DataFrame([{
        "koi_period": period,
        "koi_duration": duration,
        "koi_depth": depth,
        "koi_prad": radius,
        "koi_steff": temperature,
        "koi_slogg": gravity,
        "koi_kepmag": magnitude
    }])

    prediction = model.predict(input_data)[0]
    probabilities = model.predict_proba(input_data)[0]

    st.divider()
    st.subheader("Prediction Results")

    if prediction == 1:
        st.success("Planet Candidate")
    else:
        st.warning("False Positive")

    for label, probability in zip(
        model.classes_, probabilities
    ):
        name = "Candidate" if label == 1 else "False Positive"

        st.write(f"**{name}: {probability * 100:.2f}%**")
        st.progress(float(probability))

    st.caption(
        "Predictions are model estimates, not scientific confirmation."
    )

# Data visualization
st.divider()
st.header("📊 Exoplanet Data Analysis")

if "pl_rade" in df.columns:

    fig, ax = plt.subplots(figsize=(9, 4))

    ax.hist(df["pl_rade"].dropna(), bins=30)

    ax.set_title("Exoplanet Radius Distribution")
    ax.set_xlabel("Radius (Earth Radii)")
    ax.set_ylabel("Number of Planets")

    st.pyplot(fig)
    plt.close(fig)

# Footer
st.divider()

st.caption(
    "ExoFinder | AI & Machine Learning Project | "
    "Data source: NASA Exoplanet Archive"
)
st.header("🔭 Exoplanet Classification")

st.write("Enter planetary observation measurements.")

col1, col2 = st.columns(2)

with col1:
    koi_period = st.number_input(
        "Orbital Period (days)", value=10.5
    )
    koi_duration = st.number_input(
        "Transit Duration (hours)", value=3.2
    )
    koi_depth = st.number_input(
        "Transit Depth (ppm)", value=500.0
    )
    koi_prad = st.number_input(
        "Planet Radius (Earth Radii)", value=1.5
    )

with col2:
    koi_steff = st.number_input(
        "Stellar Temperature (K)", value=5500.0
    )
    koi_slogg = st.number_input(
        "Stellar Surface Gravity (log g)", value=4.4
    )
    koi_kepmag = st.number_input(
        "Kepler Magnitude", value=12.5
    )

if st.button("🚀 Analyze Observation"):

    new_data = pd.DataFrame([{
        "koi_period": koi_period,
        "koi_duration": koi_duration,
        "koi_depth": koi_depth,
        "koi_prad": koi_prad,
        "koi_steff": koi_steff,
        "koi_slogg": koi_slogg,
        "koi_kepmag": koi_kepmag
    }])

    prediction = model.predict(new_data)[0]
    probabilities = model.predict_proba(new_data)[0]

    if prediction == 1:
        st.success("Planet Candidate")
    else:
        st.warning("False Positive")

    st.subheader("Prediction Probabilities")

    for label, probability in zip(
        model.classes_, probabilities
    ):
        st.write(f"Class {label}: {probability:.2%}")
        st.progress(float(probability))
st.divider()

st.header("📊 Exoplanet Data Analysis")

st.subheader("Planet Radius Distribution")

fig, ax = plt.subplots(figsize=(10, 5))

ax.hist(
    df["pl_rade"].dropna(),
    bins=40
)

ax.set_xlabel("Planet Radius (Earth Radii)")
ax.set_ylabel("Number of Planets")
ax.set_title("Distribution of Exoplanet Radii")

st.pyplot(fig)
plt.close(fig)
st.subheader("Orbital Period Distribution")

fig, ax = plt.subplots(figsize=(10, 5))

ax.hist(
    df["pl_orbper"].dropna(),
    bins=40
)

ax.set_xlabel("Orbital Period (Days)")
ax.set_ylabel("Number of Planets")
ax.set_title("Distribution of Exoplanet Orbital Periods")

st.pyplot(fig)
plt.close(fig)
st.divider()

st.header("🌌 Exoplanet Data Explorer")

st.write("Explore confirmed exoplanet records from the NASA dataset.")
st.subheader("Confirmed Exoplanet Records")

search = st.text_input(
    "🔍 Search Planet Name",
    key="planet_search"
)

filtered_df = df.copy()
st.subheader("🔎 Filter Exoplanets by Radius")

min_radius = float(df["pl_rade"].min())
max_radius = float(df["pl_rade"].max())

radius_range = st.slider(
    "Select Planet Radius (Earth Radii)",
    min_value=min_radius,
    max_value=max_radius,
    value=(min_radius, max_radius),
    key="radius_filter"
)

filtered_df = filtered_df[
    (filtered_df["pl_rade"] >= radius_range[0]) &
    (filtered_df["pl_rade"] <= radius_range[1])
]
st.subheader("🛰️ Filter by Orbital Period")

min_period = float(df["pl_orbper"].min())
max_period = float(df["pl_orbper"].max())

period_range = st.slider(
    "Select Orbital Period (Days)",
    min_value=min_period,
    max_value=max_period,
    value=(min_period, max_period),
    key="period_filter"
)

filtered_df = filtered_df[
    (filtered_df["pl_orbper"] >= period_range[0]) &
    (filtered_df["pl_orbper"] <= period_range[1])
]

if search:
    filtered_df = filtered_df[
        filtered_df["pl_name"].str.contains(
            search, case=False, na=False
        )
    ]

st.caption(f"Showing {min(20, len(filtered_df))} of {len(filtered_df)} matching planets")
st.subheader("Confirmed Exoplanet Records")


filtered_df = df.copy()

if search:
    filtered_df = filtered_df[
        filtered_df["pl_name"].str.contains(
            search, case=False, na=False
        )
    ]

st.caption(
    f"Showing {min(20, len(filtered_df))} of "
    f"{len(filtered_df)} matching planets"
)

st.dataframe(
    filtered_df[[
        "pl_name",
        "pl_rade",
        "pl_bmasse",
        "pl_orbper",
        "pl_eqt"
    ]].head(20),
    use_container_width=True,
    hide_index=True
)
st.divider()

st.header("🤖 Machine Learning Model")
st.subheader("📈 Model Evaluation Results")

accuracy = evaluation["accuracy"]
report = evaluation["report"]

col1, col2, col3, col4 = st.columns(4)

with col1:
    st.metric("Accuracy", f"{accuracy:.2%}")

with col2:
    st.metric(
        "Candidate Precision",
        f"{report['Candidate']['precision']:.2%}"
    )

with col3:
    st.metric(
        "Candidate Recall",
        f"{report['Candidate']['recall']:.2%}"
    )

with col4:
    st.metric(
        "Candidate F1-Score",
        f"{report['Candidate']['f1-score']:.2%}"
    )
st.subheader("Random Forest Classifier")

st.write(
    "ExoFinder uses a Random Forest model "
    "to classify exoplanet observations."
)

st.info(
    "Model: Random Forest Classifier"
)
st.divider()

st.subheader("📊 Confusion Matrix")

fig, ax = plt.subplots(figsize=(7, 5))

from sklearn.metrics import ConfusionMatrixDisplay

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["False Positive", "Candidate"]
)

display.plot(
    cmap="Blues",
    ax=ax,
    colorbar=False
)

ax.set_title("ExoFinder - Random Forest Classification")

st.pyplot(fig)
plt.close(fig)
st.divider()
st.subheader("🪐 Feature Importance")

feature_names = [
    "Orbital Period",
    "Transit Duration",
    "Transit Depth",
    "Planet Radius",
    "Stellar Temperature",
    "Stellar Surface Gravity",
    "Kepler Magnitude"
]

importances = model.named_steps["classifier"].feature_importances_

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importances
}).sort_values("Importance", ascending=True)

fig, ax = plt.subplots(figsize=(9, 5))

ax.barh(
    importance_df["Feature"],
    importance_df["Importance"]
)

ax.set_xlabel("Importance Score")
ax.set_title("Features Influencing ExoFinder Predictions")

st.pyplot(fig)
plt.close(fig)
st.divider()
st.header("🌍 About ExoFinder")

st.write("""
ExoFinder is a machine learning-based exoplanet classification
project developed using NASA Kepler data.

The project uses a Random Forest classifier to distinguish
potential planet candidates from false positives.

It includes:
- NASA exoplanet data exploration
- Machine learning predictions
- Model performance evaluation
- Confusion matrix visualization
- Feature importance analysis

Note: Predictions are model outputs and should not be treated
as scientific confirmation of an exoplanet.
""")