import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    classification_report, confusion_matrix, accuracy_score,
    precision_score, recall_score, f1_score, roc_auc_score, roc_curve
)
from imblearn.over_sampling import SMOTE
from imblearn.under_sampling import RandomUnderSampler
import pickle
import os
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns

class ModelTrainer:
    def __init__(self):
        self.models = {}
        self.best_model = None
        self.best_score = 0
        self.X_train = None
        self.X_test = None
        self.y_train = None
        self.y_test = None
        
    def split_data(self, df, target_col=None, test_size=0.2, random_state=42):
        """Split data into training and testing sets"""
        # Determine target column name
        if target_col is None:
            if 'Loan_Status' in df.columns:
                target_col = 'Loan_Status'
            elif 'loan_status' in df.columns:
                target_col = 'loan_status'
            elif ' loan_status' in df.columns:  # Handle leading space
                target_col = ' loan_status'
            else:
                raise ValueError("Target column not found. Expected 'Loan_Status', 'loan_status', or ' loan_status'")
        
        X = df.drop(target_col, axis=1)
        y = df[target_col]
        
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print(f"Training set shape: {self.X_train.shape}")
        print(f"Testing set shape: {self.X_test.shape}")
        print(f"Target distribution in training set: {self.y_train.value_counts().to_dict()}")
        
        return self.X_train, self.X_test, self.y_train, self.y_test
    
    def check_imbalance(self, y):
        """Check for class imbalance"""
        class_counts = y.value_counts()
        imbalance_ratio = class_counts.min() / class_counts.max()
        
        print(f"Class distribution: {class_counts.to_dict()}")
        print(f"Imbalance ratio: {imbalance_ratio:.3f}")
        
        if imbalance_ratio < 0.3:
            print("Warning: Severe class imbalance detected!")
            return True
        elif imbalance_ratio < 0.5:
            print("Warning: Moderate class imbalance detected!")
            return True
        else:
            print("Class balance is acceptable.")
            return False
    
    def apply_smote(self, X, y, random_state=42):
        """Apply SMOTE to handle class imbalance"""
        print("Applying SMOTE to handle class imbalance...")
        
        smote = SMOTE(random_state=random_state)
        X_resampled, y_resampled = smote.fit_resample(X, y)
        
        print(f"Original shape: {X.shape}")
        print(f"Resampled shape: {X_resampled.shape}")
        print(f"New class distribution: {pd.Series(y_resampled).value_counts().to_dict()}")
        
        return X_resampled, y_resampled
    
    def apply_undersampling(self, X, y, random_state=42):
        """Apply random undersampling to handle class imbalance"""
        print("Applying random undersampling to handle class imbalance...")
        
        undersampler = RandomUnderSampler(random_state=random_state)
        X_resampled, y_resampled = undersampler.fit_resample(X, y)
        
        print(f"Original shape: {X.shape}")
        print(f"Resampled shape: {X_resampled.shape}")
        print(f"New class distribution: {pd.Series(y_resampled).value_counts().to_dict()}")
        
        return X_resampled, y_resampled
    
    def train_baseline_models(self, use_smote=False):
        """Train baseline models"""
        X_train = self.X_train.copy()
        y_train = self.y_train.copy()
        
        if use_smote:
            X_train, y_train = self.apply_smote(X_train, y_train)
        
        # Define models
        models = {
            'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
            'Decision Tree': DecisionTreeClassifier(random_state=42),
            'Random Forest': RandomForestClassifier(random_state=42, n_estimators=100)
        }
        
        results = {}
        
        for name, model in models.items():
            print(f"\nTraining {name}...")
            
            # Train model
            model.fit(X_train, y_train)
            
            # Make predictions
            y_pred = model.predict(self.X_test)
            y_pred_proba = model.predict_proba(self.X_test)[:, 1]
            
            # Calculate metrics
            accuracy = accuracy_score(self.y_test, y_pred)
            precision = precision_score(self.y_test, y_pred)
            recall = recall_score(self.y_test, y_pred)
            f1 = f1_score(self.y_test, y_pred)
            auc = roc_auc_score(self.y_test, y_pred_proba)
            
            results[name] = {
                'model': model,
                'accuracy': accuracy,
                'precision': precision,
                'recall': recall,
                'f1_score': f1,
                'auc': auc,
                'predictions': y_pred,
                'probabilities': y_pred_proba
            }
            
            print(f"{name} Results:")
            print(f"  Accuracy: {accuracy:.4f}")
            print(f"  Precision: {precision:.4f}")
            print(f"  Recall: {recall:.4f}")
            print(f"  F1-Score: {f1:.4f}")
            print(f"  AUC: {auc:.4f}")
        
        self.models = results
        
        # Find best model based on F1-score
        best_model_name = max(results.keys(), key=lambda x: results[x]['f1_score'])
        self.best_model = results[best_model_name]['model']
        self.best_score = results[best_model_name]['f1_score']
        
        print(f"\nBest model: {best_model_name} (F1-Score: {self.best_score:.4f})")
        
        return results
    
    def evaluate_model(self, model_name):
        """Evaluate a specific model"""
        if model_name not in self.models:
            print(f"Model {model_name} not found!")
            return
        
        model_info = self.models[model_name]
        y_pred = model_info['predictions']
        y_pred_proba = model_info['probabilities']
        
        print(f"\n=== {model_name} Evaluation ===")
        
        # Classification report
        print("\nClassification Report:")
        print(classification_report(self.y_test, y_pred))
        
        # Confusion matrix
        cm = confusion_matrix(self.y_test, y_pred)
        print(f"\nConfusion Matrix:\n{cm}")
        
        # Metrics summary
        print(f"\nMetrics Summary:")
        print(f"Accuracy: {model_info['accuracy']:.4f}")
        print(f"Precision: {model_info['precision']:.4f}")
        print(f"Recall: {model_info['recall']:.4f}")
        print(f"F1-Score: {model_info['f1_score']:.4f}")
        print(f"AUC: {model_info['auc']:.4f}")
        
        return model_info
    
    def plot_confusion_matrix(self, model_name, save_path=None):
        """Plot confusion matrix for a model"""
        if model_name not in self.models:
            print(f"Model {model_name} not found!")
            return
        
        y_pred = self.models[model_name]['predictions']
        cm = confusion_matrix(self.y_test, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Not Approved', 'Approved'],
                   yticklabels=['Not Approved', 'Approved'])
        plt.title(f'Confusion Matrix - {model_name}')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Confusion matrix saved to {save_path}")
        
        plt.close()  # Close instead of show
    
    def plot_roc_curves(self, save_path=None):
        """Plot ROC curves for all models"""
        plt.figure(figsize=(10, 8))
        
        for name, info in self.models.items():
            fpr, tpr, _ = roc_curve(self.y_test, info['probabilities'])
            auc = info['auc']
            plt.plot(fpr, tpr, label=f'{name} (AUC = {auc:.3f})')
        
        plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title('ROC Curves Comparison')
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"ROC curves saved to {save_path}")
        
        plt.close()  # Close instead of show
    
    def save_model(self, model_name, file_path=None):
        """Save a trained model"""
        if model_name not in self.models:
            print(f"Model {model_name} not found!")
            return
        
        if file_path is None:
            file_path = f'models/{model_name.lower().replace(" ", "_")}.pkl'
        
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        
        with open(file_path, 'wb') as f:
            pickle.dump(self.models[model_name]['model'], f)
        
        print(f"Model saved to {file_path}")
    
    def save_best_model(self, file_path='models/best_model.pkl'):
        """Save the best performing model"""
        if self.best_model is None:
            print("No best model available!")
            return
        
        os.makedirs(os.path.dirname(file_path), exist_ok=True)
        
        with open(file_path, 'wb') as f:
            pickle.dump(self.best_model, f)
        
        print(f"Best model saved to {file_path}")
    
    def load_model(self, file_path):
        """Load a saved model"""
        with open(file_path, 'rb') as f:
            model = pickle.load(f)
        return model
    
    def predict(self, model, X):
        """Make predictions using a trained model"""
        return model.predict(X)
    
    def predict_proba(self, model, X):
        """Get prediction probabilities using a trained model"""
        return model.predict_proba(X)
