
import os
import joblib
import pandas as pd


class Fraud:

    def __init__(self):

        # Get the main project directory
        base_dir = os.path.dirname(
            os.path.dirname(
                os.path.dirname(os.path.abspath(__file__))
            )
        )

        # Load saved threshold
        threshold_path = os.path.join(
            base_dir,
            "models",
            "xgboost_threshold.joblib"
        )

        self.threshold = joblib.load(threshold_path)

    def data_cleaning(self, df1):
        return df1.copy()

    def feature_engineering(self, df2):

        df2 = df2.copy()

        # Remove columns not used during training
        df2 = df2.drop(
            columns=[
                "isFraud",
                "isFlaggedFraud",
                "nameOrig",
                "nameDest"
            ],
            errors="ignore"
        )

        return df2

    def data_preparation(self, df3):

        df3 = df3.copy()

        # One-hot encode transaction type
        df3 = pd.get_dummies(
            df3,
            columns=["type"],
            drop_first=True
        )

        # Features used during model training
        required_columns = [
            "step",
            "amount",
            "oldbalanceOrg",
            "newbalanceOrig",
            "oldbalanceDest",
            "newbalanceDest",
            "type_CASH_OUT",
            "type_DEBIT",
            "type_PAYMENT",
            "type_TRANSFER"
        ]

        # Add missing features
        for column in required_columns:
            if column not in df3.columns:
                df3[column] = 0

        # Maintain exact feature order
        df3 = df3[required_columns]

        return df3

    def get_prediction(self, model, original_data, test_data):

        # Predict fraud probability
        probability = model.predict_proba(
            test_data
        )[:, 1]

        # Apply saved threshold
        prediction = (
            probability >= self.threshold
        ).astype(int)

        # Prepare response
        result = original_data.copy()

        result["fraud_probability"] = probability
        result["prediction"] = prediction

        return result.to_json(
            orient="records",
            date_format="iso"
        )
