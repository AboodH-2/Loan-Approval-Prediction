#!/usr/bin/env python3
"""
Retrain the model with proper feature/target separation
"""

import os
import pickle
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    precision_score, recall_score, f1_score, roc_auc_score
)
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
import warnings
warnings.filterwarnings('ignore')

def retrain_model():
    print("=== Retraining Model with Proper Feature/Target Separation ===")
    
    # Load data
    df = pd.read_csv('data/loan_approval_dataset.csv')
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    
    # Determine target column
    target_col = None
    if 'Loan_Status' in df.columns:
        target_col = 'Loan_Status'
    elif 'loan_status' in df.columns:
        target_col = 'loan_status'
    elif ' loan_status' in df.columns:
        target_col = ' loan_status'
    
    if not target_col:
        print("Target column not found!")
        return
    
    print(f"Using target column: {target_col}")
    
    # Separate features and target
    X = df.drop([target_col, 'loan_id'], axis=1)  # Remove target and loan_id
    y = df[target_col].str.strip()  # Remove leading/trailing spaces
    
    # Encode target variable
    target_encoder = LabelEncoder()
    y = target_encoder.fit_transform(y)
    print(f"Target classes: {target_encoder.classes_}")
    print(f"Target mapping: {dict(zip(target_encoder.classes_, target_encoder.transform(target_encoder.classes_)))}")
    
    print(f"Features shape: {X.shape}")
    print(f"Target shape: {y.shape}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Training set shape: {X_train.shape}")
    print(f"Testing set shape: {X_test.shape}")
    
    # Create preprocessors
    numeric_imputer = SimpleImputer(strategy='median')
    categorical_imputer = SimpleImputer(strategy='most_frequent')
    scaler = StandardScaler()
    label_encoders = {}
    
    # Identify numeric and categorical columns
    numeric_cols = X_train.select_dtypes(include=[np.number]).columns
    categorical_cols = X_train.select_dtypes(include=['object']).columns
    
    print(f"Numeric columns: {list(numeric_cols)}")
    print(f"Categorical columns: {list(categorical_cols)}")
    
    # Fit and transform training data
    X_train_processed = X_train.copy()
    
    # Handle missing values
    if len(numeric_cols) > 0:
        X_train_processed[numeric_cols] = numeric_imputer.fit_transform(X_train_processed[numeric_cols])
    
    if len(categorical_cols) > 0:
        X_train_processed[categorical_cols] = categorical_imputer.fit_transform(X_train_processed[categorical_cols])
    
    # Encode categorical features
    for col in categorical_cols:
        le = LabelEncoder()
        X_train_processed[col] = le.fit_transform(X_train_processed[col].astype(str))
        label_encoders[col] = le
    
    # Scale features
    X_train_scaled = scaler.fit_transform(X_train_processed)
    X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train_processed.columns, index=X_train_processed.index)
    
    # Transform test data
    X_test_processed = X_test.copy()
    
    if len(numeric_cols) > 0:
        X_test_processed[numeric_cols] = numeric_imputer.transform(X_test_processed[numeric_cols])
    
    if len(categorical_cols) > 0:
        X_test_processed[categorical_cols] = categorical_imputer.transform(X_test_processed[categorical_cols])
    
    for col in categorical_cols:
        X_test_processed[col] = label_encoders[col].transform(X_test_processed[col].astype(str))
    
    X_test_scaled = scaler.transform(X_test_processed)
    X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test_processed.columns, index=X_test_processed.index)
    
    # Train models
    models = {
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'Decision Tree': DecisionTreeClassifier(random_state=42),
        'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100)
    }
    
    results = {}
    
    for name, model in models.items():
        print(f"\nTraining {name}...")
        
        # Train model
        model.fit(X_train_scaled, y_train)
        
        # Make predictions
        y_pred = model.predict(X_test_scaled)
        y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_pred_proba)
        
        results[name] = {
            'model': model,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'auc': auc
        }
        
        print(f"{name} Results:")
        print(f"  Accuracy: {accuracy:.4f}")
        print(f"  Precision: {precision:.4f}")
        print(f"  Recall: {recall:.4f}")
        print(f"  F1-Score: {f1:.4f}")
        print(f"  AUC: {auc:.4f}")
    
    # Find best model
    best_model_name = max(results.keys(), key=lambda x: results[x]['f1_score'])
    best_model = results[best_model_name]['model']
    
    print(f"\nBest model: {best_model_name} (F1-Score: {results[best_model_name]['f1_score']:.4f})")
    
    # Save models and preprocessors
    os.makedirs('models', exist_ok=True)
    
    # Save best model
    with open('models/best_model.pkl', 'wb') as f:
        pickle.dump(best_model, f)
    
    # Save preprocessors
    preprocessors = {
        'numeric_imputer': numeric_imputer,
        'categorical_imputer': categorical_imputer,
        'scaler': scaler,
        'label_encoders': label_encoders,
        'target_encoder': target_encoder,
        'feature_names': list(X_train_scaled.columns)
    }
    
    with open('models/preprocessors.pkl', 'wb') as f:
        pickle.dump(preprocessors, f)
    
    print("\nModels and preprocessors saved successfully!")
    print(f"Best model: {best_model_name}")
    print(f"Feature names: {list(X_train_scaled.columns)}")
    
    return best_model, preprocessors

if __name__ == "__main__":
    retrain_model()
