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
## 🧠 How ExoFinder Works

ExoFinder uses a supervised machine learning approach.

### 1. Data Preparation
- Loads planetary and stellar measurements.
- Handles missing numerical values using median imputation.
- Separates input features and target labels.

### 2. Model Training
- Algorithm: Random Forest Classifier
- Number of estimators: 200
- Class balancing: Balanced class weights
- Train-test split: 80% training and 20% testing

### 3. Prediction
The trained model analyzes seven input features:

- Orbital Period
- Transit Duration
- Transit Depth
- Planet Radius
- Stellar Temperature
- Stellar Surface Gravity
- Kepler Magnitude

### 4. Evaluation
The model is evaluated using:
- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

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


## ⚠️ Limitations

- Predictions depend on the quality of the training dataset.
- Model predictions are not scientific confirmation of exoplanets.
- Performance may vary on unseen planetary data.
- The current model uses a limited set of seven input features.

## 🔮 Future Improvements

- Experiment with advanced machine learning algorithms.
- Improve candidate classification performance.
- Incorporate additional planetary and stellar features.
- Explore deep learning approaches.
- Integrate updated NASA exoplanet datasets.
- Improve the interactive dashboard and prediction explanations.

## 👩‍💻 Author

**Venkata Prasanna Buddi**

B.Tech – Artificial Intelligence and Machine Learning

[GitHub Profile](https://github.com/VenkataPrasanna25)

## ⚠️ Disclaimer

ExoFinder provides machine learning predictions for educational and research purposes. Predictions are not scientific confirmation of an exoplanet.