import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import ConfusionMatrixDisplay

# ---------- PAGE SETUP ----------
BASE = Path(__file__).resolve().parent
FEATURES = ["koi_period", "koi_duration", "koi_depth", "koi_prad",
            "koi_steff", "koi_slogg", "koi_kepmag"]

st.set_page_config(
    page_title="ExoFinder | AI Exoplanet Analysis",
    page_icon="🪐",
    layout="wide"
)

# ---------- SPACE THEME + ROTATING PLANET ----------

# ---------- SPACE THEME + ROTATING PLANET ----------
st.markdown("""
<style>
.stApp {
    background: radial-gradient(circle at top, #172b55, #080f24 65%);
    color: #eaf4ff;
}
.block-container {max-width:1450px; padding-top:2rem;}
h1,h2,h3,h4 {color:#a9d9ff !important;}
p,label,small {color:#c6dcf5;}

[data-testid="stMetric"] {
    background:linear-gradient(135deg,#142b50,#203d69);
    border:1px solid #3976ad;
    padding:18px;
    border-radius:16px;
}
[data-testid="stMetricLabel"] {color:#a9c9ed;}
[data-testid="stMetricValue"] {color:#75caff;}

.stButton button,.stFormSubmitButton button {
    background:linear-gradient(90deg,#167bd3,#55b8f5);
    color:white;
    border:0;
    border-radius:10px;
    font-weight:700;
}
.stButton button:hover,.stFormSubmitButton button:hover {
    background:#1265b0;
    color:white;
}
div[data-testid="stVerticalBlockBorderWrapper"] {
    background:rgba(22,43,77,.72);
    border:1px solid #31577f;
    border-radius:16px;
}
input,textarea {
    background:#132747 !important;
    color:white !important;
}
[data-baseweb="tab"] {color:#b9d9f8;}
[data-baseweb="tab"][aria-selected="true"] {
    color:#65c5ff;
    font-weight:800;
}
[data-testid="stDataFrame"] {
    border:1px solid #3976ad;
    border-radius:12px;
}
hr {border-color:#31577f;}

.hero {
    background:
        linear-gradient(100deg,rgba(5,15,38,.96),rgba(10,35,75,.78)),
        url("https://images.unsplash.com/photo-1462331940025-496dfbfc7564?w=1600");
    background-size:cover;
    background-position:center;
    border:1px solid #3976ad;
    border-radius:24px;
    padding:35px;
    margin-bottom:25px;
    display:flex;
    align-items:center;
    justify-content:space-between;
    min-height:260px;
    overflow:hidden;
}
.hero h1 {
    font-size:42px !important;
    margin-bottom:5px;
}
.hero p {
    font-size:17px;
    color:#c7e5ff;
}

/* Planet and atmospheric glow */
.planet-container {
    position:relative;
    width:280px;
    height:280px;
    display:flex;
    align-items:center;
    justify-content:center;
    flex-shrink:0;
}

.planet-glow {
    position:absolute;
    width:270px;
    height:270px;
    border-radius:50%;
    background:radial-gradient(
        circle,
        rgba(40,145,255,.35),
        rgba(20,90,200,.15) 48%,
        transparent 72%
    );
    filter:blur(20px);
    animation:glowPulse 4s ease-in-out infinite;
    z-index:0;
}

.planet {
    position:relative;
    z-index:1;
    width:230px;
    height:230px;
    object-fit:contain;
    border-radius:50%;
    filter:
        drop-shadow(0 0 12px rgba(65,180,255,.8))
        drop-shadow(0 0 28px rgba(30,120,255,.65))
        drop-shadow(0 0 55px rgba(20,75,200,.4));
    animation:floatPlanet 5s ease-in-out infinite;
}

@keyframes glowPulse {
    0%,100% {
        opacity:.55;
        transform:scale(.95);
    }
    50% {
        opacity:1;
        transform:scale(1.08);
    }
}

@keyframes floatPlanet {
    0%,100% {transform:translateY(0);}
    50% {transform:translateY(-12px);}
}

.stProgress > div > div > div {
    background:linear-gradient(90deg,#1689e8,#70d3ff);
}

@media(max-width:700px) {
    .hero {padding:22px; flex-direction:column; text-align:center;}
    .planet-container {width:220px;height:220px;}
    .planet {width:180px;height:180px;}
    .planet-glow {width:220px;height:220px;}
}
</style>

<div class="hero">
  <div>
    <h1>🪐 ExoFinder</h1>
    <p>AI-Powered Exoplanet Analysis System</p>
    <p>Explore distant worlds through Machine Learning.</p>
  </div>

  <div class="planet-container">
    <div class="planet-glow"></div>
    <img
      class="planet"
      src="https://commons.wikimedia.org/wiki/Special:FilePath/Earth_rotation.gif"
      alt="Rotating Earth"
    >
  </div>
</div>
""", unsafe_allow_html=True)


# ---------- LOAD FILES ----------
@st.cache_resource
def load_files():
    model = joblib.load(BASE / "models/exoplanet_model.pkl")
    evaluation = joblib.load(BASE / "models/evaluation_results.pkl")
    cm = joblib.load(BASE / "models/confusion_matrix.pkl")
    data = pd.read_csv(BASE / "data/processed/feature_engineered.csv")
    return model, evaluation, cm, data

model, evaluation, cm, df = load_files()

# ---------- NAVIGATION ----------
dashboard, prediction, analytics, explorer, about = st.tabs([
    "🏠 Dashboard", "🔭 Predict", "📊 Analytics",
    "🌌 Data Explorer", "ℹ️ About"
])

# ---------- DASHBOARD ----------
with dashboard:
    st.header("📡 Exoplanet Dashboard")

    cols = st.columns(4)
    values = [
        ("Dataset Records", f"{len(df):,}"),
        ("Average Planet Radius",
         f"{df['pl_rade'].mean():.2f} R⊕" if "pl_rade" in df else "N/A"),
        ("Median Orbital Period",
         f"{df['pl_orbper'].median():.2f} Days" if "pl_orbper" in df else "N/A"),
        ("ML Algorithm", "Random Forest")
    ]
    for col, (label, value) in zip(cols, values):
        col.metric(label, value)

    st.divider()
    st.subheader("📈 Model Performance")

    report = evaluation["report"]
    cols = st.columns(4)
    metrics = [
        ("Accuracy", evaluation["accuracy"]),
        ("Candidate Precision", report["Candidate"]["precision"]),
        ("Candidate Recall", report["Candidate"]["recall"]),
        ("Candidate F1-Score", report["Candidate"]["f1-score"])
    ]
    for col, (label, value) in zip(cols, metrics):
        col.metric(label, f"{value:.2%}")

    st.divider()
    st.subheader("🌠 Welcome to ExoFinder")
    st.write("""
    ExoFinder is an interactive Machine Learning application designed
    to analyze astronomical observations and identify potential
    exoplanet candidates.

    **Key capabilities**
    - NASA dataset exploration
    - Random Forest classification
    - Prediction probabilities
    - Model performance evaluation
    - Confusion matrix visualization
    - Feature importance analysis
    """)

# ---------- PREDICTION ----------
with prediction:
    st.header("🔭 Exoplanet Prediction")
    st.write("Enter the seven observation measurements.")

    with st.container(border=True):
        with st.form("prediction_form"):
            c1, c2 = st.columns(2)

            with c1:
                st.subheader("🪐 Planet Measurements")
                period = st.number_input("Orbital Period (days)", min_value=0.001, value=10.5)
                duration = st.number_input("Transit Duration (hours)", min_value=0.001, value=3.2)
                depth = st.number_input("Transit Depth (ppm)", min_value=0.001, value=500.0)
                radius = st.number_input("Planet Radius (Earth Radii)", min_value=0.001, value=1.5)

            with c2:
                st.subheader("⭐ Stellar Measurements")
                temperature = st.number_input("Stellar Temperature (K)", min_value=1.0, value=5500.0)
                gravity = st.number_input("Stellar Surface Gravity (log g)", value=4.4)
                magnitude = st.number_input("Kepler Magnitude", value=12.5)

            submitted = st.form_submit_button("🚀 Analyze Observation", use_container_width=True)

    if submitted:
        inputs = pd.DataFrame([[
            period, duration, depth, radius,
            temperature, gravity, magnitude
        ]], columns=FEATURES)

        result = model.predict(inputs)[0]
        probabilities = model.predict_proba(inputs)[0]

        st.divider()
        st.subheader("🛰️ Prediction Results")

        if result == 1:
            st.success("🪐 Planet Candidate")
        else:
            st.warning("⚠️ False Positive")

        cols = st.columns(2)
        for col, label, probability in zip(
            cols, model.classes_, probabilities
        ):
            name = "Candidate" if label == 1 else "False Positive"
            col.metric(name, f"{probability * 100:.2f}%")
            col.progress(float(probability))

        st.caption("Predictions are model estimates, not scientific confirmation.")

# ---------- ANALYTICS ----------
with analytics:
    st.header("🤖 Machine Learning Analytics")
    st.subheader("📈 Model Evaluation Results")

    report = evaluation["report"]
    cols = st.columns(4)
    for col, (label, value) in zip(cols, [
        ("Accuracy", evaluation["accuracy"]),
        ("Candidate Precision", report["Candidate"]["precision"]),
        ("Candidate Recall", report["Candidate"]["recall"]),
        ("Candidate F1-Score", report["Candidate"]["f1-score"])
    ]):
        col.metric(label, f"{value:.2%}")

    c1, c2 = st.columns(2)

    with c1:
        st.subheader("📊 Confusion Matrix")
        fig, ax = plt.subplots(figsize=(5, 4))
        fig.patch.set_facecolor("#142747")
        ax.set_facecolor("#142747")
        display = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=["False Positive", "Candidate"]
        )
        display.plot(cmap="Blues", ax=ax, colorbar=False)
        ax.tick_params(colors="white")
        ax.set_xlabel("Predicted Label", color="white")
        ax.set_ylabel("True Label", color="white")
        ax.set_title("Random Forest Classification", color="white")
        for item in display.text_.flatten():
            item.set_color("white")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    with c2:
        st.subheader("🪐 Feature Importance")
        classifier = model.named_steps["classifier"]
        names = getattr(model, "feature_names_in_", FEATURES)
        importance = pd.DataFrame({
            "Feature": names,
            "Importance": classifier.feature_importances_
        }).sort_values("Importance")

        fig, ax = plt.subplots(figsize=(5, 4))
        fig.patch.set_facecolor("#142747")
        ax.set_facecolor("#142747")
        ax.barh(importance["Feature"], importance["Importance"], color="#579BFF")
        ax.tick_params(colors="white")
        ax.set_xlabel("Importance Score", color="white")
        ax.set_title("Features Influencing Predictions", color="white")
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

    st.divider()
    st.subheader("🌲 Random Forest Classifier")
    st.write("ExoFinder uses a Random Forest model to classify exoplanet observations.")

# ---------- DATA EXPLORER ----------
with explorer:
    st.header("🌌 Exoplanet Data Explorer")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Records", f"{len(df):,}")
    c2.metric("Total Columns", len(df.columns))
    c3.metric("Missing Cells", f"{df.isna().sum().sum():,}")
    c4.metric("Complete Rows", f"{df.notna().all(axis=1).sum():,}")

    with st.expander("📋 Dataset Column Details"):
        selected = st.selectbox("Select a column", df.columns)
        series = df[selected]
        a, b, c = st.columns(3)
        a.metric("Data Type", str(series.dtype))
        b.metric("Non-null Values", f"{series.notna().sum():,}")
        c.metric("Missing Values", f"{series.isna().sum():,}")
        st.write("Sample values:", series.dropna().head().tolist())

    st.divider()
    st.subheader("🔎 Filter Exoplanets")

    filtered = df.copy()
    c1, c2 = st.columns(2)

    with c1:
        search = st.text_input("🔍 Search Planet Name") if "pl_name" in df else ""
    with c2:
        if "pl_rade" in df:
            vals = pd.to_numeric(df["pl_rade"], errors="coerce").dropna()
            if not vals.empty and vals.min() < vals.max():
                radius_range = st.slider(
                    "Planet Radius (Earth Radii)",
                    float(vals.min()), float(vals.max()),
                    (float(vals.min()), float(vals.max()))
                )
                numeric = pd.to_numeric(filtered["pl_rade"], errors="coerce")
                filtered = filtered[numeric.between(*radius_range) | numeric.isna()]

    if "pl_orbper" in df:
        vals = pd.to_numeric(df["pl_orbper"], errors="coerce").dropna()
        if not vals.empty and vals.min() < vals.max():
            period_range = st.slider(
                "Orbital Period (Days)",
                float(vals.min()), float(vals.max()),
                (float(vals.min()), float(vals.max()))
            )
            numeric = pd.to_numeric(filtered["pl_orbper"], errors="coerce")
            filtered = filtered[numeric.between(*period_range) | numeric.isna()]

    if search and "pl_name" in filtered:
        filtered = filtered[
            filtered["pl_name"].astype(str).str.contains(
                search, case=False, na=False, regex=False
            )
        ]

    st.caption(f"Showing {min(20, len(filtered))} of {len(filtered):,} matching records.")
    st.dataframe(filtered.head(20), use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("📊 Exoplanet Data Visualizations")
    c1, c2 = st.columns(2)

    for col, name, title, color in [
        (c1, "pl_rade", "Planet Radius Distribution", "#579BFF"),
        (c2, "pl_orbper", "Orbital Period Distribution", "#A77BFF")
    ]:
        if name in df:
            values = pd.to_numeric(df[name], errors="coerce").dropna()
            if not values.empty:
                with col:
                    fig, ax = plt.subplots(figsize=(5, 3))
                    fig.patch.set_facecolor("#142747")
                    ax.set_facecolor("#142747")
                    ax.hist(values, bins=30, color=color)
                    ax.set_title(title, color="white")
                    ax.tick_params(colors="white")
                    fig.tight_layout()
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)

# ---------- ABOUT ----------
with about:
    st.header("🌍 About ExoFinder")

    with st.container(border=True):
        st.subheader("🎯 Project Objective")
        st.write("""
        ExoFinder analyzes astronomical observations and classifies them
        into potential exoplanet candidates and false positives using
        NASA Kepler data and a Random Forest classification model.
        """)

    with st.container(border=True):
        st.subheader("🪐 Project Overview")
        st.write("""
        - NASA exoplanet data exploration
        - Machine Learning predictions
        - Model performance evaluation
        - Confusion matrix visualization
        - Feature importance analysis
        - Interactive prediction dashboard
        """)

    with st.container(border=True):
        st.subheader("👩‍💻 Developer")
        st.write("**Developed by:** Venkata Prasanna Buddi")
        st.write("**Domain:** Artificial Intelligence and Machine Learning")
        st.write("**Project:** ExoFinder")

    st.info("Predictions are model outputs and should not be treated as scientific confirmation.")

# ---------- FOOTER ----------
st.divider()
st.caption("🪐 ExoFinder | AI & Machine Learning Project | Data Source: NASA Exoplanet Archive")