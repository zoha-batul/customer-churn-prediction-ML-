# Customer Churn Prediction

A machine learning web application that predicts whether a customer is likely to churn based on customer profile, service, contract, and billing information.
## Live Demo

Try the deployed application:

[Customer Churn Prediction App](https://customer-churn-prediction-vm7qfq7vesfo5uwpbeu7w6.streamlit.app/)

## Overview

Customer churn refers to a customer discontinuing or leaving a service.

This project uses a trained **Random Forest** machine learning model to analyze customer information and estimate the likelihood of customer churn.

The application provides:
- Churn prediction
- Churn probability
- Risk level classification
- Result interpretation
- Interactive web interface

## Features

### Customer Churn Prediction
Predicts whether a customer is likely to:
- **Churn**
- **Stay**

### Churn Probability
Displays the model's estimated probability of customer churn.

### Risk Classification
The prediction is categorized into:
- **Low Risk**
- **Moderate Risk**
- **High Risk**

### Result Interpretation
Provides a simple explanation of the prediction and estimated churn probability.

## Machine Learning Model

The application uses a trained **Random Forest Classifier** for customer churn prediction.

Random Forest combines multiple decision trees to improve prediction performance and reduce overfitting compared with a single decision tree.

## Tech Stack

- **Python**
- **Scikit-learn**
- **Pandas**
- **Streamlit**
- **NumPy**
- **Joblib**

## Project Structure

```text
customer-churn-prediction/
│
├── data/
│   └── dataset files
│
├── app.py
├── train_model.py
├── customer_churn_model.pkl
├── requirements.txt
├── README.md
└── .gitignore
