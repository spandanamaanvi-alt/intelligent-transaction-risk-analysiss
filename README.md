
# Fraud Detection in Online Transactions

## Project Description

This project detects potentially fraudulent online transactions using machine learning.

It uses Logistic Regression and Random Forest algorithms to classify transactions as potentially fraudulent or likely legitimate.

The project also includes a new feature called Behaviour Deviation Alert.

## New Feature: Behaviour Deviation Alert

This feature compares a transaction amount with a user's usual spending pattern.

The user enters:

1. Usual average transaction amount.
2. Usual standard deviation.

The system generates an alert when:

- The transaction is at least 2.5 standard deviations above the usual average, OR
- The transaction amount is at least 3 times the usual average.

The behaviour alert is displayed separately from the machine-learning fraud probability.

This makes the result easier to understand.

Note: Behavioural anomaly detection is an established concept. The project's distinctive contribution is the transparent, user-configurable implementation integrated into this dashboard.

## Dataset

Download the Credit Card Fraud Detection dataset from:

https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Extract the downloaded file and place `creditcard.csv` inside the `data/` folder (`data/creditcard.csv`).

The dataset contains:

- Time
- V1 to V28
- Amount
- Class

Class represents the target:

0 = Legitimate transaction

1 = Fraudulent transaction

## Installation

Install Python 3.10 or later.

Open the terminal inside the project folder.

Create a virtual environment:

python -m venv .venv

Activate it.

Windows:

.venv\Scripts\activate

Mac/Linux:

source .venv/bin/activate

Install the required libraries:

pip install -r requirements.txt

## Train the Machine Learning Model

Run:

python train_model.py

The training program creates:

artifacts/fraud_model.joblib

artifacts/metrics.json

The model is selected using validation PR-AUC. The final test set is kept separate for evaluation.

SMOTE is applied only to training data.

## Start the Application (Local)

Run the unified server (serves both FastAPI backend and frontend dashboard):

```bash
python run.py
```

Or run Uvicorn directly:

```bash
uvicorn backend.app:app --reload
```

Application address:

http://127.0.0.1:8000

API documentation:

http://127.0.0.1:8000/docs

## Deploy on Render

- **Build Command:** `pip install -r requirements.txt`
- **Start Command:** `uvicorn backend.app:app --host 0.0.0.0 --port $PORT` (or `python run.py`)

## How to Use

1. Start the application (or open your deployed Render URL).
2. Open the dashboard in your browser.
3. Upload a CSV containing Time, V1 to V28 and Amount (for example, `data/sample_test_transactions.csv`).
4. Optionally enter the usual average and standard deviation.
5. Click Analyse CSV.
6. View the fraud predictions and behaviour alerts.
7. Download the results as a CSV file.

For prediction, the uploaded CSV does not need the Class column.

## Important Limitations

- The project is for educational demonstration.
- The spending baseline is entered by the user and is not automatically learned from stored transaction history.
- A behaviour alert is not proof of fraud.
- A machine-learning prediction can be incorrect.
- Do not use this prototype to automatically block real payments.
- The 50% prediction threshold is a demonstration setting, not a production-ready threshold.
