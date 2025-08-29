#!/usr/bin/env python3
"""
Loan Approval Prediction - Flask Web Application
A modern web application for predicting loan approval using machine learning.
"""

import os
import pickle
import pandas as pd
import numpy as np
from flask import Flask, render_template, request, jsonify, flash
from werkzeug.utils import secure_filename
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)
app.secret_key = 'loan_prediction_secret_key_2024'

# Global variables for model and preprocessor
model = None
preprocessor = None
feature_names = None

def load_model_and_preprocessor():
    """Load the trained model and preprocessor"""
    global model, preprocessor, feature_names
    
    try:
        # Load preprocessors
        with open('models/preprocessors.pkl', 'rb') as f:
            preprocessor = pickle.load(f)
        
        # Load best model
        with open('models/best_model.pkl', 'rb') as f:
            model = pickle.load(f)
        
        # Get feature names from preprocessors
        feature_names = preprocessor['feature_names']
        
        print("Model and preprocessors loaded successfully!")
        return True
        
    except Exception as e:
        print(f"Error loading model: {e}")
        return False

def predict_loan_approval(input_data):
    """Make loan approval prediction"""
    try:
        # Convert input data to DataFrame
        df = pd.DataFrame([input_data])
        
        # Manual preprocessing using the new preprocessors
        df_transformed = df.copy()
        
        # Handle missing values
        numeric_cols = df_transformed.select_dtypes(include=[np.number]).columns
        categorical_cols = df_transformed.select_dtypes(include=['object']).columns
        
        if len(numeric_cols) > 0:
            df_transformed[numeric_cols] = preprocessor['numeric_imputer'].transform(df_transformed[numeric_cols])
        
        if len(categorical_cols) > 0:
            df_transformed[categorical_cols] = preprocessor['categorical_imputer'].transform(df_transformed[categorical_cols])
        
        # Encode categorical features
        for col in preprocessor['label_encoders']:
            if col in df_transformed.columns:
                df_transformed[col] = preprocessor['label_encoders'][col].transform(df_transformed[col].astype(str))
        
        # Scale features
        df_transformed = preprocessor['scaler'].transform(df_transformed)
        df_transformed = pd.DataFrame(df_transformed, columns=feature_names, index=df.index)
        
        # Make prediction
        prediction = model.predict(df_transformed)[0]
        probability = model.predict_proba(df_transformed)[0]
        
        # Convert prediction to human-readable format using target encoder
        prediction_text = preprocessor['target_encoder'].inverse_transform([prediction])[0]
        approval_probability = probability[1] if prediction == 1 else probability[0]
        
        return {
            'prediction': prediction_text,
            'probability': approval_probability,
            'confidence': f"{approval_probability:.2%}"
        }
        
    except Exception as e:
        print(f"Error making prediction: {e}")
        return None

@app.route('/')
def index():
    """Main page with loan application form"""
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    """Handle loan prediction request"""
    try:
        # Get form data - map to actual dataset column names
        data = {
            ' no_of_dependents': int(request.form.get('dependents')),
            ' education': request.form.get('education'),
            ' self_employed': request.form.get('self_employed'),
            ' income_annum': float(request.form.get('applicant_income')) * 12,  # Convert monthly to annual
            ' loan_amount': float(request.form.get('loan_amount')),
            ' loan_term': int(request.form.get('loan_term')),
            ' cibil_score': int(float(request.form.get('credit_history')) * 850),  # Convert to CIBIL score
            ' residential_assets_value': 0,  # Default value
            ' commercial_assets_value': 0,   # Default value
            ' luxury_assets_value': 0,       # Default value
            ' bank_asset_value': 0           # Default value
        }
        
        # Validate required fields
        required_fields = ['dependents', 'education', 'self_employed', 
                           'applicant_income', 'loan_amount', 'loan_term', 'credit_history']
        
        for field in required_fields:
            if not request.form.get(field):
                flash(f'Please fill in all required fields.', 'error')
                return render_template('index.html')
        
        # Make prediction
        result = predict_loan_approval(data)
        
        if result:
            return render_template('result.html', 
                                 prediction=result['prediction'],
                                 probability=result['probability'],
                                 confidence=result['confidence'],
                                 input_data=data)
        else:
            flash('Error making prediction. Please try again.', 'error')
            return render_template('index.html')
            
    except Exception as e:
        flash(f'Error: {str(e)}', 'error')
        return render_template('index.html')

@app.route('/about')
def about():
    """About page with project information"""
    return render_template('about.html')

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """API endpoint for loan prediction"""
    try:
        data = request.get_json()
        
        if not data:
            return jsonify({'error': 'No data provided'}), 400
        
        # Make prediction
        result = predict_loan_approval(data)
        
        if result:
            return jsonify(result)
        else:
            return jsonify({'error': 'Prediction failed'}), 500
            
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health')
def health_check():
    """Health check endpoint"""
    if model is not None and preprocessor is not None:
        return jsonify({'status': 'healthy', 'model_loaded': True})
    else:
        return jsonify({'status': 'unhealthy', 'model_loaded': False}), 500

@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors"""
    return render_template('404.html'), 404

@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors"""
    return render_template('500.html'), 500

if __name__ == '__main__':
    # Load model and preprocessor
    if not load_model_and_preprocessor():
        print("Warning: Model not loaded. Please run train_model.py first.")
    
    # Run the Flask app
    app.run(debug=True, host='0.0.0.0', port=5000)
