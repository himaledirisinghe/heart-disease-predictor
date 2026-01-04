import pandas as pd
from flask import Blueprint, request, jsonify
from .models import HeartDiseasePredictor

bp = Blueprint('api', __name__)

@bp.route('/predict', methods=['POST'])
def predict():
    # Get input data from the request
    data = request.get_json()

    # Perform predictions using the loaded model
    predictor = HeartDiseasePredictor()
    prediction_proba = predictor.predict_proba(pd.DataFrame([data]))  # Now 'pd' should be recognized

    # Get the probability of having heart disease (class 1)
    proba = prediction_proba[0][1]

    return jsonify({'probability': proba})
