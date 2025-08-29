import pandas as pd
import numpy as np
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.impute import SimpleImputer
import pickle
import os

class DataPreprocessor:
    def __init__(self):
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.imputer_numeric = SimpleImputer(strategy='median')
        self.imputer_categorical = SimpleImputer(strategy='most_frequent')
        
    def load_data(self, file_path):
        """Load the loan approval dataset"""
        try:
            df = pd.read_csv(file_path)
            print(f"Dataset loaded successfully. Shape: {df.shape}")
            return df
        except Exception as e:
            print(f"Error loading dataset: {e}")
            return None
    
    def explore_data(self, df):
        """Basic data exploration"""
        print("=== Dataset Overview ===")
        print(f"Shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        print("\n=== Data Types ===")
        print(df.dtypes)
        print("\n=== Missing Values ===")
        print(df.isnull().sum())
        print("\n=== Target Distribution ===")
        # Check for both possible target column names
        target_col = None
        if 'Loan_Status' in df.columns:
            target_col = 'Loan_Status'
        elif 'loan_status' in df.columns:
            target_col = 'loan_status'
        elif ' loan_status' in df.columns:  # Handle leading space
            target_col = ' loan_status'
        
        if target_col:
            print(df[target_col].value_counts())
        else:
            print("Target column not found. Expected 'Loan_Status' or 'loan_status'")
        
        return df
    
    def handle_missing_values(self, df):
        """Handle missing values in the dataset"""
        df_cleaned = df.copy()
        
        # Separate numeric and categorical columns
        numeric_cols = df_cleaned.select_dtypes(include=[np.number]).columns
        categorical_cols = df_cleaned.select_dtypes(include=['object']).columns
        
        # Impute numeric columns with median
        if len(numeric_cols) > 0:
            df_cleaned[numeric_cols] = self.imputer_numeric.fit_transform(df_cleaned[numeric_cols])
        
        # Impute categorical columns with mode
        if len(categorical_cols) > 0:
            df_cleaned[categorical_cols] = self.imputer_categorical.fit_transform(df_cleaned[categorical_cols])
        
        print("Missing values handled successfully")
        return df_cleaned
    
    def encode_categorical_features(self, df):
        """Encode categorical features using Label Encoding"""
        df_encoded = df.copy()
        
        # Identify categorical columns (excluding target if present)
        categorical_cols = df_encoded.select_dtypes(include=['object']).columns
        
        # Check for target column name
        target_col = None
        if 'Loan_Status' in categorical_cols:
            target_col = 'Loan_Status'
        elif 'loan_status' in categorical_cols:
            target_col = 'loan_status'
        elif ' loan_status' in categorical_cols:  # Handle leading space
            target_col = ' loan_status'
        
        if target_col and target_col in categorical_cols:
            categorical_cols = categorical_cols.drop(target_col)
        
        # Apply Label Encoding to categorical features
        for col in categorical_cols:
            if col in df_encoded.columns:
                le = LabelEncoder()
                df_encoded[col] = le.fit_transform(df_encoded[col].astype(str))
                self.label_encoders[col] = le
        
        # Encode target variable if present
        if target_col and target_col in df_encoded.columns:
            le_target = LabelEncoder()
            df_encoded[target_col] = le_target.fit_transform(df_encoded[target_col])
            self.label_encoders[target_col] = le_target
        
        print("Categorical features encoded successfully")
        return df_encoded
    
    def scale_features(self, df, target_col=None):
        """Scale numerical features"""
        df_scaled = df.copy()
        
        # Determine target column name
        if target_col is None:
            if 'Loan_Status' in df_scaled.columns:
                target_col = 'Loan_Status'
            elif 'loan_status' in df_scaled.columns:
                target_col = 'loan_status'
            elif ' loan_status' in df_scaled.columns:  # Handle leading space
                target_col = ' loan_status'
        
        # Separate features and target
        if target_col and target_col in df_scaled.columns:
            X = df_scaled.drop(target_col, axis=1)
            y = df_scaled[target_col]
        else:
            X = df_scaled
            y = None
        
        # Scale features
        X_scaled = self.scaler.fit_transform(X)
        X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns, index=X.index)
        
        # Combine features and target
        if y is not None:
            X_scaled_df[target_col] = y
        
        print("Features scaled successfully")
        return X_scaled_df
    
    def prepare_data(self, df, target_col=None):
        """Complete data preparation pipeline"""
        print("Starting data preparation...")
        
        # Determine target column name
        if target_col is None:
            if 'Loan_Status' in df.columns:
                target_col = 'Loan_Status'
            elif 'loan_status' in df.columns:
                target_col = 'loan_status'
            elif ' loan_status' in df.columns:  # Handle leading space
                target_col = ' loan_status'
        
        # Handle missing values
        df_cleaned = self.handle_missing_values(df)
        
        # Encode categorical features
        df_encoded = self.encode_categorical_features(df_cleaned)
        
        # Scale features
        df_prepared = self.scale_features(df_encoded, target_col)
        
        print("Data preparation completed!")
        return df_prepared
    
    def save_preprocessor(self, file_path='models/preprocessor.pkl'):
        """Save the preprocessor for later use"""
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        with open(file_path, 'wb') as f:
            pickle.dump(self, f)
        print(f"Preprocessor saved to {file_path}")
    
    def load_preprocessor(self, file_path='models/preprocessor.pkl'):
        """Load a saved preprocessor"""
        with open(file_path, 'rb') as f:
            preprocessor = pickle.load(f)
        return preprocessor
    
    def transform_new_data(self, df):
        """Transform new data using fitted preprocessor"""
        df_transformed = df.copy()
        
        # Handle missing values
        numeric_cols = df_transformed.select_dtypes(include=[np.number]).columns
        categorical_cols = df_transformed.select_dtypes(include=['object']).columns
        
        if len(numeric_cols) > 0:
            df_transformed[numeric_cols] = self.imputer_numeric.transform(df_transformed[numeric_cols])
        
        if len(categorical_cols) > 0:
            df_transformed[categorical_cols] = self.imputer_categorical.transform(df_transformed[categorical_cols])
        
        # Encode categorical features
        for col in self.label_encoders:
            if col in df_transformed.columns and col not in ['Loan_Status', 'loan_status', ' loan_status']:
                df_transformed[col] = self.label_encoders[col].transform(df_transformed[col].astype(str))
        
        # Scale features
        target_col = None
        if 'Loan_Status' in df_transformed.columns:
            target_col = 'Loan_Status'
        elif 'loan_status' in df_transformed.columns:
            target_col = 'loan_status'
        elif ' loan_status' in df_transformed.columns:  # Handle leading space
            target_col = ' loan_status'
        
        if target_col:
            X = df_transformed.drop(target_col, axis=1)
            y = df_transformed[target_col]
        else:
            X = df_transformed
            y = None
        
        X_scaled = self.scaler.transform(X)
        X_scaled_df = pd.DataFrame(X_scaled, columns=X.columns, index=X.index)
        
        if y is not None:
            X_scaled_df[target_col] = y
        
        return X_scaled_df
