
import os
import joblib
from flask_cors import CORS
import pandas as pd
from fraud.Fraud import Fraud
from flask import Flask, request, Response


BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


MODEL_PATH = os.path.join(BASE_DIR, 'models', 'xgboost_fraud_model.joblib')
THRESHOLD_PATH = os.path.join(BASE_DIR, 'models', 'xgboost_threshold.joblib')

model = joblib.load(MODEL_PATH)
threshold = joblib.load(THRESHOLD_PATH)

print("XGBoost model loaded successfully!")
print("Threshold:", threshold)

app = Flask(__name__)
CORS(app)


@app.route('/fraud/predict', methods=['POST'])
def churn_predict():
    test_json = request.get_json()

    if test_json:
        if isinstance(test_json, dict):
            test_raw = pd.DataFrame(test_json, index=[0])
        else:
            test_raw = pd.DataFrame(
                test_json,
                columns=test_json[0].keys()
            )

        pipeline = Fraud()

        df1 = pipeline.data_cleaning(test_raw)
        df2 = pipeline.feature_engineering(df1)
        df3 = pipeline.data_preparation(df2)

        df_response = pipeline.get_prediction(
            model,
            test_raw,
            df3
        )

        return df_response

    else:
        return Response(
            '{}',
            status=200,
            mimetype='application/json'
        )


if __name__ == '__main__':
    app.run('0.0.0.0')
