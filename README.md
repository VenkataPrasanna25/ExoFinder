# 🪐 ExoFinder – AI-Powered Exoplanet Classification

ExoFinder is a machine learning-based web application that analyzes planetary and stellar data to classify potential exoplanet candidates and false positives.

Built using Python, Scikit-learn, NASA exoplanet data, and Streamlit, the project combines machine learning predictions with interactive data exploration and model evaluation.

## ✨ Key Features

- Machine learning-based exoplanet classification
- Random Forest classification algorithm
- Interactive prediction interface
- NASA exoplanet dataset exploration
- Model performance metrics
- Confusion matrix visualization
- Feature importance analysis

## 🛠️ Technologies Used

- **Programming Language:** Python
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn
- **Visualization:** Matplotlib
- **Web Framework:** Streamlit
- **Model Storage:** Joblib
- **Dataset Source:** NASA Exoplanet Archive

## 📊 Model Performance

| Metric | Score |
|---|---:|
| Accuracy | 82.44% |
| Candidate Precision | 64.21% |
| Candidate Recall | 70.59% |
| Candidate F1-Score | 67.25% |

These metrics reflect performance on the test dataset, not scientific confirmation of exoplanets.

## 🚀 Installation & Setup

### 1. Clone the repository

```bash
git clone https://github.com/VenkataPrasanna25/ExoFinder.git
cd ExoFinder
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the application

```bash
python -m streamlit run app.py
```

## 🖥️ Application Preview

![ExoFinder Dashboard](screenshots/dashboard.png)

## ⚠️ Disclaimer

ExoFinder provides machine learning predictions for educational and research purposes. Predictions are not scientific confirmation of an exoplanet.