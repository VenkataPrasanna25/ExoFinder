# 🌌 ExoFinder – AI-Powered Exoplanet Classification

**An interactive Machine Learning application for classifying exoplanet observations.**

ExoFinder is an AI/ML project that uses a Random Forest Classifier to analyze astronomical observations and classify them into Planet Candidates and False Positives.

🔗 **Live Application:** [Launch ExoFinder](https://exofinder-2jniy9tnujugcl3lbfhqlp.streamlit.app/)

---

## 🚀 Features

- **Exoplanet Classification:** Predict whether an observation is a Planet Candidate or False Positive.
- **Analyze Observation:** Process input observations using a trained Machine Learning model.
- **Prediction Probabilities:** View the probability associated with each predicted class.
- **Model Evaluation:** Examine classification performance through evaluation metrics.
- **Confusion Matrix:** Visualize correct and incorrect classifications.
- **Feature Importance:** Explore the features contributing to model predictions.
- **Data Explorer:** Search and explore exoplanet records using planet names.

---

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core programming language |
| Pandas | Data manipulation |
| NumPy | Numerical operations |
| Scikit-learn | Machine Learning |
| Matplotlib | Data visualization |
| Streamlit | Web application |
| Joblib | Model serialization |

---

## 🧠 Machine Learning Model

**Algorithm:** Random Forest Classifier

**Problem Type:** Binary Classification

**Prediction Classes:**
- Planet Candidate
- False Positive

The model uses a preprocessing and classification pipeline to handle missing values and generate predictions from astronomical observation features.

---

## 📊 Model Performance

The following results were obtained during model evaluation:

| Metric | Score |
|---|---:|
| Accuracy | 82.44% |
| Candidate Precision | 64.21% |
| Candidate Recall | 70.59% |
| Candidate F1-Score | 67.25% |

These metrics represent the evaluation results on the project's test data.

---

## 🏗️ Project Architecture

```text
          Exoplanet Dataset
                  |
                  v
          Data Preprocessing
                  |
                  v
          Train-Test Split
                  |
                  v
        Random Forest Classifier
                  |
                  v
           Model Evaluation
                  |
                  v
          Saved ML Model
                  |
                  v
        Streamlit Web Application
                  |
          +-------+-------+
          |               |
          v               v
     Observation       Data Explorer
       Analysis
          |
          v
    Classification Result
          |
     +----+----+
     |         |
     v         v
  Candidate  False Positive
```

---

## 📸 Project Screenshots

## 📸 Application Screenshots

### Dashboard
![Dashboard](screenshots/dashboard.png)

### Prediction
![Prediction](screenshots/prediction.png)

### Analytics
![Analytics](screenshots/analytics.png)

### Data Explorer
![Data Explorer](screenshots/data_explorer.png)

### About
![About](screenshots/about.png)
---

## 💻 Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/VenkataPrasanna25/ExoFinder.git
```

### 2. Navigate to the project directory

```bash
cd ExoFinder
```

### 3. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 4. Run the application

```bash
python -m streamlit run app.py
```

The application will open in your browser.

---

## 🎯 Project Objective

The primary objective of ExoFinder is to explore the application of Machine Learning in astronomical data analysis.

The project demonstrates how a classification model can be developed, evaluated and integrated into an interactive web application to support the analysis of potential exoplanet observations.

---

## 🔮 Future Improvements

- Experiment with additional classification algorithms.
- Improve model performance through hyperparameter tuning.
- Add more astronomical datasets.
- Enhance interactive data visualizations.
- Explore additional features for exoplanet analysis.

---


## 👩‍💻 Developer

**Venkata Prasanna Buddi**

AI & Machine Learning Student

GitHub: [VenkataPrasanna25](https://github.com/VenkataPrasanna25)

Live Project: [ExoFinder](https://exofinder-2jniy9tnujugcl3lbfhqlp.streamlit.app/)

---

*Exploring the universe, one prediction at a time. 🌌*
