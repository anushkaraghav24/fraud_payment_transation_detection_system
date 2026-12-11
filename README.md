# fraud_payment_transation_detection_system
# Fraud Payment Transaction Detection System

A Machine Learning-based system that identifies potentially fraudulent and legitimate financial transactions using classification algorithms. The project compares multiple machine learning models, selects XGBoost based on overall performance, and integrates the trained model with a Flask backend and web-based user interface.

## Table of Contents

- [Project Overview](#project-overview)
- [Objectives](#objectives)
- [Key Features](#key-features)
- [Technology Stack](#technology-stack)
- [Dataset Description](#dataset-description)
- [Dataset Features](#dataset-features)
- [Data Preprocessing](#data-preprocessing)
- [Machine Learning Models](#machine-learning-models)
- [Model Selection](#model-selection)
- [Model Performance](#model-performance)
- [Fraud Prediction Threshold](#fraud-prediction-threshold)
- [System Architecture](#system-architecture)
- [Frontend and Backend Integration](#frontend-and-backend-integration)
- [Project Structure](#project-structure)
- [Installation and Setup](#installation-and-setup)
- [Running the Application](#running-the-application)
- [API Documentation](#api-documentation)
- [How the System Works](#how-the-system-works)
- [Limitations](#limitations)
- [Future Enhancements](#future-enhancements)
- [Disclaimer](#disclaimer)

---

## Project Overview

Digital payment systems and online financial transactions have made money transfers faster and more convenient. However, the increasing volume of digital transactions also creates opportunities for fraudulent activities.

Manually monitoring every transaction is difficult. Machine Learning provides an approach to analyze transaction patterns and identify potentially fraudulent activities.

The **Fraud Payment Transaction Detection System** uses machine learning classification algorithms to predict whether a transaction is legitimate or fraudulent.

The project includes:

- Transaction dataset analysis and preprocessing.
- Training and comparison of multiple classification models.
- Handling class imbalance using XGBoost's `scale_pos_weight` parameter.
- Selection of XGBoost as the final model.
- Fraud probability calculation and threshold-based classification.
- Flask API for backend processing.
- Web-based frontend for entering transaction details and displaying predictions.

## Objectives

- Develop a machine-learning-based transaction fraud detection system.
- Analyze transaction attributes and identify patterns associated with fraud.
- Preprocess and prepare transaction data for model training.
- Handle class imbalance between legitimate and fraudulent transactions.
- Train and compare different classification algorithms.
- Evaluate models using multiple performance metrics.
- Integrate the selected model with a Flask backend.
- Connect the backend with a web-based user interface.

## Key Features

- **Transaction Analysis:** Processes financial transaction details.
- **Machine Learning Classification:** Uses five classification algorithms.
- **Model Comparison:** Evaluates algorithms using Accuracy, Precision, Recall, F1-Score, ROC-AUC and PR-AUC.
- **Class Imbalance Handling:** Uses XGBoost's `scale_pos_weight` parameter.
- **Probability-Based Prediction:** Generates a fraud probability for each transaction.
- **Threshold-Based Classification:** Uses a decision threshold of 0.99 in the final implementation.
- **Flask API Integration:** Provides a prediction endpoint for the frontend.
- **Web Interface:** Allows users to submit transaction information and view prediction results.

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Data Analysis | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| ML Algorithms | Logistic Regression, Decision Tree, Random Forest, XGBoost, CatBoost |
| Backend | Flask |
| API Communication | HTTP POST, JSON |
| Frontend | HTML, CSS, JavaScript |
| Model Storage | Joblib / XGBoost model format |
| Visualization | Matplotlib |
| Development Environment | Jupyter Notebook, VS Code |

## Dataset Description

The project uses a financial transaction dataset based on the PaySim-style simulated mobile money transaction data.

The dataset contains:

- **Total Records:** 636,262
- **Original Attributes:** 11
- **Target Variable:** `isFraud`

The data represents simulated financial transactions rather than actual customer banking records.

### Dataset Shape

```text
(636262, 11)
```

This represents 636,262 transaction records and 11 original columns.

### Dataset Attributes

| Attribute | Description |
|---|---|
| `step` | Sequential simulated time interval of the transaction |
| `type` | Type of financial transaction |
| `amount` | Transaction amount |
| `nameOrig` | Identifier of the transaction origin account |
| `oldbalanceOrg` | Sender's balance before the transaction |
| `newbalanceOrig` | Sender's balance after the transaction |
| `nameDest` | Identifier of the destination account |
| `oldbalanceDest` | Receiver's balance before the transaction |
| `newbalanceDest` | Receiver's balance after the transaction |
| `isFraud` | Indicates whether the transaction is fraudulent |
| `isFlaggedFraud` | Existing fraud flag in the dataset |

### Target Variable

The target column is `isFraud`.

- `0` – Legitimate transaction
- `1` – Fraudulent transaction

### Understanding the Step Feature

The `step` column represents simulated time intervals. In the dataset used in this project, the observed step values range from 1 to 95.

Each step represents one simulated hour, rather than an actual clock timestamp.

## Data Preprocessing

Data preprocessing is performed before training the machine learning models.

### 1. Target and Feature Separation

The target variable is separated from the input features.

```python
y = df["isFraud"]
```

### 2. Removing Unnecessary Columns

The following columns are excluded from model input:

- `isFraud` – Target variable.
- `isFlaggedFraud` – Existing fraud flag.
- `nameOrig` – Origin account identifier.
- `nameDest` – Destination account identifier.

```python
X = df.drop(
    columns=[
        "isFraud",
        "isFlaggedFraud",
        "nameOrig",
        "nameDest"
    ]
)
```

### 3. One-Hot Encoding

The `type` column contains categorical transaction types. One-Hot Encoding converts these categories into numerical columns.

```python
X = pd.get_dummies(
    X,
    columns=["type"],
    drop_first=True
)
```

### 4. Final Input Features

After preprocessing, the model uses 10 features:

1. `step`
2. `amount`
3. `oldbalanceOrg`
4. `newbalanceOrig`
5. `oldbalanceDest`
6. `newbalanceDest`
7. `type_CASH_OUT`
8. `type_DEBIT`
9. `type_PAYMENT`
10. `type_TRANSFER`

### 5. Training and Testing Split

The dataset is divided into:

- 80% Training Data
- 20% Testing Data

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)
```

The `stratify=y` parameter maintains approximately the same proportion of legitimate and fraudulent transactions in both sets.

## Machine Learning Models

Five classification algorithms were trained and compared.

### 1. Logistic Regression

A supervised classification algorithm used as a baseline model to estimate the probability of a transaction belonging to a particular class.

### 2. Decision Tree

A tree-based classification algorithm that makes predictions using a sequence of feature-based decisions.

### 3. Random Forest

An ensemble learning algorithm that combines predictions from multiple decision trees.

### 4. XGBoost

Extreme Gradient Boosting is an ensemble algorithm that builds decision trees sequentially to improve prediction performance by learning from previous errors.

### 5. CatBoost

A gradient boosting algorithm designed to provide effective performance on structured datasets.

## Handling Class Imbalance

Fraudulent transactions generally represent a smaller portion of the transaction dataset than legitimate transactions.

This creates a class imbalance problem.

The XGBoost model uses the `scale_pos_weight` parameter to give additional importance to the minority fraudulent class during training.

```python
negative = (y_train == 0).sum()
positive = (y_train == 1).sum()

scale_pos_weight = negative / positive
```

This value is passed to the XGBoost classifier during model training.

## XGBoost Model Configuration

The selected XGBoost classifier uses the following configuration:

```python
XGBClassifier(
    n_estimators=200,
    max_depth=6,
    learning_rate=0.1,
    subsample=0.8,
    colsample_bytree=0.8,
    scale_pos_weight=scale_pos_weight,
    objective="binary:logistic",
    eval_metric="logloss",
    tree_method="hist",
    random_state=42,
    n_jobs=-1
)
```

### Important Parameters

| Parameter | Value | Purpose |
|---|---:|---|
| `n_estimators` | 200 | Number of boosting trees |
| `max_depth` | 6 | Maximum tree depth |
| `learning_rate` | 0.1 | Controls the contribution of each tree |
| `subsample` | 0.8 | Fraction of training samples used for each boosting iteration |
| `colsample_bytree` | 0.8 | Fraction of features used by each tree |
| `scale_pos_weight` | Calculated from training data | Helps handle class imbalance |
| `objective` | binary:logistic | Binary classification objective |
| `eval_metric` | logloss | Training evaluation metric |
| `tree_method` | hist | Histogram-based tree construction |

## Model Selection

The five models were compared using multiple evaluation metrics.

XGBoost was selected because it achieved the strongest overall performance, particularly in F1-Score, ROC-AUC, PR-AUC and Accuracy.

Random Forest achieved higher precision, but its recall was considerably lower. XGBoost provided a better overall balance for this project's fraud detection task.

## Model Performance

The following table shows the final recorded model comparison results using the selected 0.99 classification threshold.

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | PR-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9972 | 0.2622 | 0.6360 | 0.3714 | 0.9874 | 0.5717 |
| Decision Tree | 0.9997 | 0.8885 | 0.8734 | 0.8809 | 0.9366 | 0.7762 |
| Random Forest | 0.9995 | 0.9990 | 0.5989 | 0.7489 | 0.9956 | 0.9479 |
| **XGBoost** | **0.9998** | **0.9322** | **0.8698** | **0.8999** | **0.9998** | **0.9632** |
| CatBoost | 0.9997 | 0.9093 | 0.8783 | 0.8935 | 0.9996 | 0.9570 |

### Selected Model: XGBoost

Final XGBoost performance:

| Metric | Result |
|---|---:|
| Accuracy | 99.98% |
| Precision | 93.22% |
| Recall | 86.98% |
| F1-Score | 89.99% |
| ROC-AUC | 99.98% |
| PR-AUC | 96.32% |

## Fraud Prediction Threshold

The XGBoost model produces a probability between 0 and 1.

A decision threshold is applied to convert this probability into a binary classification.

The final implementation uses a threshold of:

```python
threshold = 0.99
```

Prediction logic:

```python
prediction = (probability >= threshold).astype(int)
```

Classification:

- Probability >= 0.99: Fraudulent transaction
- Probability < 0.99: Legitimate transaction

The higher threshold was selected experimentally to improve precision and reduce false fraud alerts while maintaining useful recall.

Threshold selection involves a trade-off: increasing the threshold can reduce false positives but may also increase missed fraudulent transactions.

## System Architecture

The project follows a frontend-backend machine learning architecture.

```text
             USER
               |
               v
       WEB INTERFACE
               |
               v
       TRANSACTION INPUT
               |
               v
        HTTP POST REQUEST
               |
               v
          FLASK API
               |
               v
       DATA PROCESSING
               |
               v
        FEATURE PREPARATION
               |
               v
         XGBOOST MODEL
               |
               v
       FRAUD PROBABILITY
               |
               v
       THRESHOLD CHECK
               |
               v
      FRAUD / LEGITIMATE
               |
               v
        JSON RESPONSE
               |
               v
       DISPLAY IN FRONTEND
```

## Frontend and Backend Integration

The frontend communicates with the Flask backend through an HTTP POST request.

### Frontend

The web interface allows users to enter transaction details, such as:

- Transaction step
- Transaction type
- Transaction amount
- Sender's old balance
- Sender's new balance
- Receiver's old balance
- Receiver's new balance

### Backend

The Flask backend receives the transaction data in JSON format.

The `/fraud/predict` endpoint processes the input, prepares the required features and passes them to the trained XGBoost model.

### API Endpoint

```text
POST /fraud/predict
```

### Prediction Response

The backend returns the original transaction information along with:

- `fraud_probability`
- `prediction`

The frontend uses the response to display the prediction result.

## Project Structure

The repository is organized into the following main directories:

```text
fraud_payment_transation_detection_system/
│
├── api/
│   ├── handler.py
│   └── fraud/
│       └── Fraud.py
│
├── data/
│   └── raw/
│       └── fraud_0.1origbase.csv
│
├── frontend/
│
├── functions/
│
├── models/
│   ├── xgboost_fraud_model.*
│   └── xgboost_threshold.joblib
│
├── notebooks/
│   └── fraud_detection.ipynb
│
├── reports/
│
├── README.md
└── requirements.txt
```

*Note: The exact filenames and model extension may vary depending on the final saved model format in the repository.*

## Installation and Setup

### Prerequisites

Install the following:

- Python 3.10 or a compatible Python version.
- Git.
- Visual Studio Code or Jupyter Notebook.
- A web browser.

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/fraud_payment_transation_detection_system.git
```

### Step 2: Navigate to the Project Directory

```bash
cd fraud_payment_transation_detection_system
```

### Step 3: Create a Virtual Environment

Windows:

```powershell
python -m venv venv
```

### Step 4: Activate the Environment

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 5: Install Dependencies

If `requirements.txt` is available:

```bash
pip install -r requirements.txt
```

Otherwise, install the main packages:

```bash
pip install numpy pandas scikit-learn xgboost catboost flask flask-cors joblib matplotlib jupyter
```

### Step 6: Prepare the Dataset

Place the dataset in the expected location:

```text
data/raw/fraud_0.1origbase.csv
```

Open the Jupyter Notebook and execute the preprocessing, training and evaluation cells in order.

### Step 7: Prepare the Trained Model

Ensure that the trained XGBoost model and threshold file are saved in the `models` directory and that the backend loads the same model format.

## Running the Application

Start the Flask backend from the API directory:

```powershell
cd api
python handler.py
```

The Flask server will start and expose the prediction endpoint.

Open the project's frontend using the setup appropriate to its files. Ensure its API request points to the running Flask server.

The frontend and backend must use matching API URLs and compatible transaction feature formats.

## API Documentation

### Prediction Endpoint

```text
POST /fraud/predict
```

### Request Format

The endpoint accepts transaction details in JSON format.

Example:

```json
{
    "step": 1,
    "type": "TRANSFER",
    "amount": 1000,
    "oldbalanceOrg": 5000,
    "newbalanceOrig": 4000,
    "oldbalanceDest": 0,
    "newbalanceDest": 1000
}
```

### Response Format

Example structure:

```json
[
    {
        "fraud_probability": 0.0000689,
        "prediction": 0
    }
]
```

The example represents a legitimate prediction because the probability is below the selected threshold.

The exact probability depends on the input transaction and the trained model.

## How the System Works

1. The user opens the web interface.
2. The user enters the required transaction details.
3. The frontend sends the transaction data to the Flask API.
4. The backend receives the JSON request.
5. The data is cleaned and unnecessary fields are removed.
6. The transaction type is converted into the required encoded features.
7. Missing expected feature columns are added with zero values.
8. The prepared transaction is passed to XGBoost.
9. The model calculates the fraud probability.
10. The 0.99 threshold is applied to generate the final prediction.
11. The backend returns the prediction and probability in JSON format.
12. The frontend displays the result to the user.

## Limitations

- The model's performance depends on the quality and representativeness of the training dataset.
- The dataset contains simulated transactions, which may not represent every real-world financial scenario.
- Fraud patterns can change over time.
- The system currently uses a fixed decision threshold.
- The project is an academic prototype and has not been established as a production banking fraud detection service.
- Real-world deployment would require additional security, monitoring, validation and infrastructure.

## Future Enhancements

Potential improvements include:

- Real-time transaction monitoring.
- Integration with larger and more recent transaction datasets.
- Systematic threshold optimization using a separate validation dataset.
- Automated model retraining.
- Real-time fraud alerts and notifications.
- Improved transaction history and analytics.
- Additional model explainability features.
- Stronger API security and authentication.
- Cloud deployment and scalability improvements.

## Disclaimer

This project was developed for academic and educational purposes as a machine-learning-based fraud detection prototype.

The predictions are model-generated estimates and should not be treated as definitive proof of fraudulent activity. The system has not been validated for production financial use.

---

## Author

**Anushka Raghav**

B.Tech – Computer Science and Engineering  
