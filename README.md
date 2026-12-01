# 🌌 ExoFinder – AI-Powered Exoplanet Classification

**Discover the possibilities beyond our solar system with Machine Learning!**

ExoFinder is a machine-learning application designed to analyze exoplanet observations and classify them as Planet Candidates or False Positives using a Random Forest Classifier.

🔗 **Live Demo:** https://exofinder-2jniy9tnujugcl3lbfhqlp.streamlit.app/

## 🚀 Features

- **Exoplanet Prediction:** Analyze observations using a trained Random Forest model.
- **Model Evaluation:** View model performance through evaluation metrics.
- **Confusion Matrix:** Visualize classification performance.
- **Data Explorer:** Search and explore exoplanet records by planet name.
- **Prediction Probabilities:** View the predicted class probabilities.

## 📊 Model Performance

| Evaluation Metric | Score |
|---|---:|
| Accuracy | 82.44% |
| Precision | 64.21% |
| Recall | 70.59% |
| F1-Score | 67.25% |

*These are the evaluation results obtained during model testing.*

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Streamlit
- Joblib

## 🧠 Machine Learning Model

- Algorithm: Random Forest Classifier
- Task: Binary Classification
- Output: Planet Candidate / False Positive

## 💻 Run Locally

Clone the repository:

```bash
git clone https://github.com/VenkataPrasanna25/ExoFinder.git
```

Navigate to the project directory:

```bash
cd ExoFinder
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Run the Streamlit application:

```bash
python -m streamlit run app.py
```
## 📸 Project Screenshots

### Dashboard
![ExoFinder Dashboard](dashboard1.png)

### Prediction Results
![Prediction Results](prediction_result.png)

### Model Evaluation
![Model Evaluation](evaluation.png)
## 🌐 Live Application

Try
