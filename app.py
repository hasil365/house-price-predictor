from flask import Flask, request, jsonify
import joblib
import json
import pandas as pd

app = Flask(__name__)

# Load the trained model and feature list
model = joblib.load('house_price_model.pkl')
with open('model_features.json', 'r') as f:
    model_features = json.load(f)

@app.route('/')
def home():
    return "🏠 House Price Prediction API is running."

@app.route('/predict', methods=['POST'])
def predict():
    input_data = request.json

    # Ensure all required features are included
    filled_data = {feature: input_data.get(feature, 0) for feature in model_features}

    # Create a DataFrame from input
    df = pd.DataFrame([filled_data])

    # Predict the price
    prediction = model.predict(df)[0]

    return jsonify({'predicted_price_in_inr': round(prediction, 2)})

if __name__ == '__main__':
    app.run(debug=True)
