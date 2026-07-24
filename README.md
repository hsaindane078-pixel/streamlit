# Diabetes Risk Predictor

A fully self-contained Streamlit application that trains a RandomForestRegressor on the fly using scikit-learn's built-in Diabetes dataset to predict the quantitative measure of disease progression one year after baseline.

## Features
- **Zero Configuration**: No external datasets or pre-trained model files needed.
- **Instant Training**: Caches the trained model so it only runs once per server session.
- **Interactive UI**: Complete sidebar with sliders for patient metrics.

## Installation
```bash
pip install streamlit pandas numpy scikit-learn
```

## Running the App
```bash
streamlit run app.py
```
