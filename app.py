import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.metrics import ConfusionMatrixDisplay


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

st.set_page_config(
    page_title="ExoFinder",
    page_icon="🪐",
    layout="wide"
)


# =====================================================
# 2. SPACE THEME
# =====================================================

st.markdown("""
<style>
.stApp {
    background: linear-gradient(135deg, #080d25, #111b43, #171044);
    color: #E8EEFF;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
    max-width: 1500px;
}

header[data-testid="stHeader"] {
    background: linear-gradient(90deg, #172b70, #0755a5);
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #101832, #171b38);
    border-right: 1px solid #29365f;
}

h1, h2, h3, h4 {
    color: #FFFFFF !important;
}

p, label, .stMarkdown, .stCaption {
    color: #E8EEFF !important;
}

[data-testid="stMetric"] {
    background: linear-gradient(135deg, #202d69, #30205f);
    border: 1px solid #35477d;
    padding: 16px;
    border-radius: 15px;
}

[data-testid="stMetricLabel"] {
    color: #C5D5FF !important;
}

[data-testid="stMetricValue"] {
    color: #FFFFFF !important;
    font-weight: 700;
}

.stButton > button,
.stFormSubmitButton > button {
    background: linear-gradient(90deg, #258de5, #6655d9);
    color: white !important;
    border: none;
    border-radius: 10px;
    font-weight: 600;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background: linear-gradient(90deg, #42b4ff, #8974ff);
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(30, 39, 75, 0.85);
    border: 1px solid #34436e;
    border-radius: 15px;
}

input, textarea {
    color: white !important;
    background-color: #202D50 !important;
}

[data-baseweb="tab"] {
    color: #D7E3FF !important;
}

[data-baseweb="tab"][aria-selected="true"] {
    color: #65C5FF !important;
}

.stDataFrame {
    border: 1px solid #34436e;
    border-radius: 12px;
}

pre, code {
    color: #E8EEFF !important;
}

/* Dataset column names - readable dark theme */
[data-testid="stCodeBlock"] pre {
    background-color: #172746 !important;
    color: #FFFFFF !important;
    border: 1px solid #5275B5 !important;
    border-radius: 10px !important;
}

[data-testid="stCodeBlock"] code {
    color: #FFFFFF !important;
    font-size: 15px !important;
    font-weight: 600 !important;
}

/* Dataset table headings */
[data-testid="stDataFrame"] th {
    background-color: #244477 !important;
    color: #FFFFFF !important;
}

/* Dataset table values */
[data-testid="stDataFrame"] td {
    color: #FFFFFF !important;
    background-color: #172746 !important;
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# 3. LOAD MODEL AND DATA
# =====================================================

model = joblib.load(
    BASE_DIR / "models" / "exoplanet_model.pkl"
)

evaluation = joblib.load(
    BASE_DIR / "models" / "evaluation_results.pkl"
)

cm = joblib.load(
    BASE_DIR / "models" / "confusion_matrix.pkl"
)

df = pd.read_csv(
    BASE_DIR / "data" / "processed" / "feature_engineered.csv"
)


# =====================================================
# 4. HEADER
# =====================================================

st.title("🪐 ExoFinder")
st.subheader("AI-Powered Exoplanet Analysis System")

st.markdown(
    "Explore NASA exoplanet data and classify astronomical "
    "observations using Machine Learning."
)

st.divider()


# =====================================================
# 5. NAVIGATION TABS
# =====================================================

dashboard_tab, prediction_tab, analytics_tab, explorer_tab, about_tab = st.tabs([
    "🏠 Dashboard",
    "🔭 Predict",
    "📊 Analytics",
    "🌌 Data Explorer",
    "ℹ️ About"
])


# =====================================================
# 6. DASHBOARD
# =====================================================

with dashboard_tab:

    st.header("📡 Exoplanet Dashboard")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Dataset Records",
            f"{len(df):,}"
        )

    with col2:
        if "pl_rade" in df.columns:
            st.metric(
                "Average Planet Radius",
                f"{df['pl_rade'].mean():.2f} R⊕"
            )
        else:
            st.metric("Average Planet Radius", "N/A")

    with col3:
        if "pl_orbper" in df.columns:
            st.metric(
                "Median Orbital Period",
                f"{df['pl_orbper'].median():.2f} Days"
            )
        else:
            st.metric("Median Orbital Period", "N/A")

    with col4:
        st.metric(
            "ML Algorithm",
            "Random Forest"
        )

    st.divider()

    accuracy = evaluation["accuracy"]
    report = evaluation["report"]

    st.subheader("📈 Model Performance")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Accuracy", f"{accuracy:.2%}")

    col2.metric(
        "Candidate Precision",
        f"{report['Candidate']['precision']:.2%}"
    )

    col3.metric(
        "Candidate Recall",
        f"{report['Candidate']['recall']:.2%}"
    )

    col4.metric(
        "Candidate F1-Score",
        f"{report['Candidate']['f1-score']:.2%}"
    )

    st.divider()

    with st.container(border=True):
        st.markdown("### 🌠 Welcome to ExoFinder")

        st.markdown("""
        ExoFinder is an interactive Machine Learning application
        designed to analyze astronomical observations and identify
        potential exoplanet candidates.

        **Key capabilities:**

        - NASA dataset exploration
        - Random Forest classification
        - Prediction probabilities
        - Model evaluation
        - Confusion matrix visualization
        - Feature importance analysis
        """)

        st.info(
            "Explore the Predict, Analytics and Data Explorer tabs "
            "to use the application."
        )


# =====================================================
# 7. PREDICTION
# =====================================================

with prediction_tab:

    st.header("🔭 Exoplanet Prediction")

    st.write(
        "Enter the observation measurements below "
        "to classify an astronomical observation."
    )

    with st.container(border=True):

        with st.form("prediction_form"):

            col1, col2 = st.columns(2, gap="large")

            with col1:

                st.markdown("### 🪐 Planet Measurements")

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

                st.markdown("### ⭐ Stellar Measurements")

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
                "🚀 Analyze Observation",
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
        st.subheader("🛰️ Prediction Results")

        if prediction == 1:
            st.success("🪐 Planet Candidate")
        else:
            st.warning("⚠️ False Positive")

        col1, col2 = st.columns(2)

        for index, (label, probability) in enumerate(
            zip(model.classes_, probabilities)
        ):

            name = (
                "Candidate"
                if label == 1
                else "False Positive"
            )

            with col1 if index == 0 else col2:

                with st.container(border=True):

                    st.markdown(f"### {name}")

                    st.metric(
                        "Prediction Probability",
                        f"{probability * 100:.2f}%"
                    )

                    st.progress(float(probability))

        st.caption(
            "Predictions are model estimates, not scientific confirmation."
        )


# =====================================================
# 8. ANALYTICS
# =====================================================

with analytics_tab:

    st.header("🤖 Machine Learning Analytics")

    st.subheader("📈 Model Evaluation Results")

    accuracy = evaluation["accuracy"]
    report = evaluation["report"]

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Accuracy", f"{accuracy:.2%}")

    col2.metric(
        "Candidate Precision",
        f"{report['Candidate']['precision']:.2%}"
    )

    col3.metric(
        "Candidate Recall",
        f"{report['Candidate']['recall']:.2%}"
    )

    col4.metric(
        "Candidate F1-Score",
        f"{report['Candidate']['f1-score']:.2%}"
    )

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        with st.container(border=True):

            st.markdown("### 📊 Confusion Matrix")

            fig, ax = plt.subplots(figsize=(5, 4))

            fig.patch.set_facecolor("#17213d")
            ax.set_facecolor("#17213d")

            display = ConfusionMatrixDisplay(
                confusion_matrix=cm,
                display_labels=[
                    "False Positive",
                    "Candidate"
                ]
            )

            display.plot(
                cmap="Blues",
                ax=ax,
                colorbar=False
            )

            ax.set_title(
                "Random Forest Classification",
                color="white"
            )

            ax.set_xlabel("Predicted Label", color="white")
            ax.set_ylabel("True Label", color="white")
            ax.tick_params(colors="white")

            for text_item in display.text_.flatten():
                text_item.set_color("white")

            fig.tight_layout()

            st.pyplot(
                fig,
                use_container_width=True
            )

            plt.close(fig)

    with col2:

        with st.container(border=True):

            st.markdown("### 🪐 Feature Importance")

            classifier = model.named_steps["classifier"]
            importances = classifier.feature_importances_

            if hasattr(model, "feature_names_in_"):
                feature_names = list(model.feature_names_in_)
            else:
                feature_names = [
                    "Orbital Period",
                    "Transit Duration",
                    "Transit Depth",
                    "Planet Radius",
                    "Stellar Temperature",
                    "Stellar Surface Gravity",
                    "Kepler Magnitude"
                ]

            if len(feature_names) != len(importances):
                feature_names = [
                    f"Feature {i + 1}"
                    for i in range(len(importances))
                ]

            importance_df = pd.DataFrame({
                "Feature": feature_names,
                "Importance": importances
            }).sort_values(
                "Importance",
                ascending=True
            )

            fig, ax = plt.subplots(figsize=(5, 4))

            fig.patch.set_facecolor("#17213d")
            ax.set_facecolor("#17213d")

            ax.barh(
                importance_df["Feature"],
                importance_df["Importance"],
                color="#579BFF"
            )

            ax.set_xlabel(
                "Importance Score",
                color="white"
            )

            ax.set_title(
                "Features Influencing Predictions",
                color="white"
            )

            ax.tick_params(colors="white")

            for spine in ax.spines.values():
                spine.set_color("#52648e")

            fig.tight_layout()

            st.pyplot(
                fig,
                use_container_width=True
            )

            plt.close(fig)

    st.divider()

    with st.container(border=True):

        st.markdown("### 🌲 Random Forest Classifier")

        st.write(
            "ExoFinder uses a Random Forest model "
            "to classify exoplanet observations."
        )

        st.markdown("""
        **Algorithm:** Random Forest

        **Task:** Exoplanet Classification
        """)


# =====================================================
# 9. DATA EXPLORER
# =====================================================

with explorer_tab:

    st.header("🌌 Exoplanet Data Explorer")
    st.write("Explore records from the NASA exoplanet dataset.")

    # Dataset summary
    st.subheader("📚 Dataset Summary")
    summary_cols = st.columns(4)
    summary_cols[0].metric("Total Records", f"{len(df):,}")
    summary_cols[1].metric("Total Columns", f"{len(df.columns):,}")
    summary_cols[2].metric("Missing Cells", f"{int(df.isna().sum().sum()):,}")
    summary_cols[3].metric("Complete Rows", f"{int(df.notna().all(axis=1).sum()):,}")

    # Interactive column details
    with st.expander("📋 Dataset Column Details", expanded=True):
        if len(df.columns) == 0:
            st.info("The dataset has no columns to inspect.")
        else:
            selected_column = st.selectbox(
                "Select a column",
                options=list(df.columns),
                key="explorer_selected_column",
            )
            column_data = df[selected_column]
            detail_cols = st.columns(3)
            detail_cols[0].metric("Data Type", str(column_data.dtype))
            detail_cols[1].metric(
                "Non-null Values",
                f"{int(column_data.notna().sum()):,}"
            )
            detail_cols[2].metric(
                "Missing Values",
                f"{int(column_data.isna().sum()):,}"
            )
            st.markdown("**Sample values**")
            samples = column_data.dropna().head(5).tolist()
            st.write(samples if samples else "No non-missing sample values.")

    st.divider()
    st.subheader("🔎 Filter Exoplanets")

    if st.button("↺ Reset filters", key="explorer_reset_filters"):
        for widget_key in ("planet_search", "radius_filter", "period_filter"):
            st.session_state.pop(widget_key, None)
        st.rerun()

    filtered_df = df.copy()
    filter_col1, filter_col2 = st.columns(2)

    with filter_col1:
        if "pl_name" in df.columns:
            search = st.text_input(
                "🔍 Search Planet Name",
                key="planet_search"
            )
        else:
            search = ""
            st.caption(
                "Planet-name search is unavailable because the dataset "
                "has no 'pl_name' column."
            )

    # Only offer range controls for columns with usable numeric values.
    numeric_filter_columns = [
        name for name in ("pl_rade", "pl_orbper")
        if name in df.columns
        and pd.to_numeric(df[name], errors="coerce").notna().any()
    ]

    with filter_col2:
        if "pl_rade" in numeric_filter_columns:
            radius_values = pd.to_numeric(
                df["pl_rade"],
                errors="coerce"
            ).dropna()

            radius_min = float(radius_values.min())
            radius_max = float(radius_values.max())

            if radius_min < radius_max:
                radius_range = st.slider(
                    "Planet Radius (Earth Radii)",
                    min_value=radius_min,
                    max_value=radius_max,
                    value=(radius_min, radius_max),
                    key="radius_filter",
                )

                numeric_radius = pd.to_numeric(
                    filtered_df["pl_rade"],
                    errors="coerce"
                )
                filtered_df = filtered_df[
                    numeric_radius.between(*radius_range)
                    | numeric_radius.isna()
                ]
            else:
                st.caption(
                    "Planet radius has only one distinct numeric value; "
                    "no range filter is needed."
                )

    if "pl_orbper" in numeric_filter_columns:
        period_values = pd.to_numeric(
            df["pl_orbper"],
            errors="coerce"
        ).dropna()

        period_min = float(period_values.min())
        period_max = float(period_values.max())

        if period_min < period_max:
            period_range = st.slider(
                "Orbital Period (Days)",
                min_value=period_min,
                max_value=period_max,
                value=(period_min, period_max),
                key="period_filter",
            )

            numeric_period = pd.to_numeric(
                filtered_df["pl_orbper"],
                errors="coerce"
            )
            filtered_df = filtered_df[
                numeric_period.between(*period_range)
                | numeric_period.isna()
            ]
        else:
            st.caption(
                "Orbital period has only one distinct numeric value; "
                "no range filter is needed."
            )

    if search and "pl_name" in filtered_df.columns:
        filtered_df = filtered_df[
            filtered_df["pl_name"]
            .astype("string")
            .str.contains(
                search,
                case=False,
                na=False,
                regex=False
            )
        ]

    st.divider()
    st.subheader("🛰️ Exoplanet Records")
    st.caption(
        f"Showing {min(20, len(filtered_df)):,} of "
        f"{len(filtered_df):,} matching rows "
        f"({len(df):,} total rows)."
    )

    if filtered_df.empty:
        st.info(
            "No rows match the current filters. Use Reset filters or "
            "adjust your search and ranges."
        )
    else:
        st.dataframe(
            filtered_df.head(20),
            use_container_width=True,
            hide_index=True
        )

    # Data visualizations use valid numeric values and close figures after display.
    st.divider()
    st.subheader("📊 Exoplanet Data Visualizations")
    chart_col1, chart_col2 = st.columns(2)

    if "pl_rade" in df.columns:
        radius_values = pd.to_numeric(
            df["pl_rade"],
            errors="coerce"
        ).dropna()

        if not radius_values.empty:
            with chart_col1:
                st.markdown("#### Planet Radius Distribution")
                fig, ax = plt.subplots(figsize=(5, 3))
                fig.patch.set_facecolor("#17213d")
                ax.set_facecolor("#17213d")
                ax.hist(radius_values, bins=30, color="#579BFF")
                ax.set_xlabel(
                    "Planet Radius (Earth Radii)",
                    color="white"
                )
                ax.set_ylabel("Number of Planets", color="white")
                ax.tick_params(colors="white")
                fig.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)

    if "pl_orbper" in df.columns:
        period_values = pd.to_numeric(
            df["pl_orbper"],
            errors="coerce"
        ).dropna()

        if not period_values.empty:
            with chart_col2:
                st.markdown("#### Orbital Period Distribution")
                fig, ax = plt.subplots(figsize=(5, 3))
                fig.patch.set_facecolor("#17213d")
                ax.set_facecolor("#17213d")
                ax.hist(period_values, bins=30, color="#A77BFF")
                ax.set_xlabel("Orbital Period (Days)", color="white")
                ax.set_ylabel("Number of Planets", color="white")
                ax.tick_params(colors="white")
                fig.tight_layout()
                st.pyplot(fig, use_container_width=True)
                plt.close(fig)


# =====================================================
# 10. ABOUT AND PROJECT INFORMATION
# =====================================================

with about_tab:

    st.header("🌍 About ExoFinder")

    with st.container(border=True):

        st.markdown("### 🎯 Project Objective")

        st.write("""
        The objective of ExoFinder is to develop a Machine Learning
        application that analyzes astronomical observation data
        and classifies observations into potential planet candidates
        and false positives.

        The application uses NASA Kepler data and a Random Forest
        classification model to support exoplanet data analysis.
        """)

    with st.container(border=True):

        st.markdown("### 🪐 Project Overview")

        st.write("""
        ExoFinder is a machine learning-based exoplanet
        classification project developed using NASA data.

        It includes:

        - NASA exoplanet data exploration
        - Machine learning predictions
        - Model performance evaluation
        - Confusion matrix visualization
        - Feature importance analysis
        - Interactive prediction dashboard
        """)

    with st.container(border=True):

        st.markdown("### 👩‍💻 Developer")

        st.markdown("**Developed by:**  Venkata Prasanna Buddi")
        st.markdown("**Domain:** Artificial Intelligence and Machine Learning")
        st.markdown("**Project:** ExoFinder")

    st.info(
        "Predictions are model outputs and should not be treated "
        "as scientific confirmation of an exoplanet."
    )


# =====================================================
# 11. FOOTER
# =====================================================

st.divider()

st.caption(
    "🪐 ExoFinder | AI & Machine Learning Project | "
    "Data Source: NASA Exoplanet Archive"
)