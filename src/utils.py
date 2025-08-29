import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import roc_curve, auc
import warnings
warnings.filterwarnings('ignore')

def plot_feature_distributions(df, target_col='Loan_Status', n_cols=3, figsize=(15, 10)):
    """Plot distributions of numerical features by target variable"""
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    numerical_cols = [col for col in numerical_cols if col != target_col]
    
    if len(numerical_cols) == 0:
        print("No numerical features found!")
        return
    
    n_rows = (len(numerical_cols) + n_cols - 1) // n_cols
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    if n_rows == 1:
        axes = axes.reshape(1, -1)
    
    for idx, col in enumerate(numerical_cols):
        row = idx // n_cols
        col_idx = idx % n_cols
        
        # Create subplot
        if n_rows == 1:
            ax = axes[col_idx]
        else:
            ax = axes[row, col_idx]
        
        # Plot distributions
        for target_value in df[target_col].unique():
            subset = df[df[target_col] == target_value]
            ax.hist(subset[col], alpha=0.7, label=f'Target={target_value}', bins=20)
        
        ax.set_title(f'Distribution of {col}')
        ax.set_xlabel(col)
        ax.set_ylabel('Frequency')
        ax.legend()
    
    # Hide empty subplots
    for idx in range(len(numerical_cols), n_rows * n_cols):
        row = idx // n_cols
        col_idx = idx % n_cols
        if n_rows == 1:
            axes[col_idx].set_visible(False)
        else:
            axes[row, col_idx].set_visible(False)
    
    plt.tight_layout()
    plt.close()  # Close instead of show

def plot_categorical_analysis(df, target_col='Loan_Status', figsize=(15, 10)):
    """Plot categorical features analysis"""
    categorical_cols = df.select_dtypes(include=['object']).columns
    categorical_cols = [col for col in categorical_cols if col != target_col]
    
    if len(categorical_cols) == 0:
        print("No categorical features found!")
        return
    
    n_cols = 2
    n_rows = (len(categorical_cols) + 1) // 2
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    if n_rows == 1:
        axes = axes.reshape(1, -1)
    
    for idx, col in enumerate(categorical_cols):
        row = idx // n_cols
        col_idx = idx % n_cols
        
        if n_rows == 1:
            ax = axes[col_idx]
        else:
            ax = axes[row, col_idx]
        
        # Create contingency table
        contingency_table = pd.crosstab(df[col], df[target_col], normalize='index') * 100
        
        # Plot stacked bar chart
        contingency_table.plot(kind='bar', stacked=True, ax=ax)
        ax.set_title(f'{col} vs {target_col}')
        ax.set_xlabel(col)
        ax.set_ylabel('Percentage')
        ax.legend(title=target_col)
        ax.tick_params(axis='x', rotation=45)
    
    # Hide empty subplots
    for idx in range(len(categorical_cols), n_rows * n_cols):
        row = idx // n_cols
        col_idx = idx % n_cols
        if n_rows == 1:
            axes[col_idx].set_visible(False)
        else:
            axes[row, col_idx].set_visible(False)
    
    plt.tight_layout()
    plt.close()  # Close instead of show

def plot_correlation_matrix(df, target_col='Loan_Status', figsize=(12, 10)):
    """Plot correlation matrix"""
    # Calculate correlation matrix
    corr_matrix = df.corr()
    
    # Create mask for upper triangle
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    
    plt.figure(figsize=figsize)
    sns.heatmap(corr_matrix, mask=mask, annot=True, cmap='coolwarm', center=0,
                square=True, linewidths=0.5, cbar_kws={"shrink": .8})
    plt.title('Correlation Matrix')
    plt.tight_layout()
    plt.close()  # Close instead of show

def plot_feature_importance(model, feature_names, top_n=10, figsize=(10, 8)):
    """Plot feature importance for tree-based models"""
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    elif hasattr(model, 'coef_'):
        importances = np.abs(model.coef_[0])
    else:
        print("Model doesn't have feature importance attribute!")
        return
    
    # Create DataFrame with feature names and importances
    feature_importance_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values('importance', ascending=False)
    
    # Plot top N features
    top_features = feature_importance_df.head(top_n)
    
    plt.figure(figsize=figsize)
    sns.barplot(data=top_features, x='importance', y='feature')
    plt.title(f'Top {top_n} Feature Importances')
    plt.xlabel('Importance')
    plt.ylabel('Feature')
    plt.tight_layout()
    plt.close()  # Close instead of show
    
    return feature_importance_df

def plot_model_comparison(results_dict, metric='f1_score', figsize=(12, 8)):
    """Plot comparison of different models"""
    models = list(results_dict.keys())
    metrics = [results_dict[model][metric] for model in models]
    
    plt.figure(figsize=figsize)
    bars = plt.bar(models, metrics, color=['skyblue', 'lightgreen', 'lightcoral'])
    
    # Add value labels on bars
    for bar, metric_value in zip(bars, metrics):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                f'{metric_value:.3f}', ha='center', va='bottom')
    
    plt.title(f'Model Comparison - {metric.replace("_", " ").title()}')
    plt.ylabel(metric.replace("_", " ").title())
    plt.xlabel('Models')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.close()  # Close instead of show

def create_summary_report(results_dict, save_path=None):
    """Create a summary report of all model results"""
    report_data = []
    
    for model_name, results in results_dict.items():
        report_data.append({
            'Model': model_name,
            'Accuracy': f"{results['accuracy']:.4f}",
            'Precision': f"{results['precision']:.4f}",
            'Recall': f"{results['recall']:.4f}",
            'F1-Score': f"{results['f1_score']:.4f}",
            'AUC': f"{results['auc']:.4f}"
        })
    
    report_df = pd.DataFrame(report_data)
    
    if save_path:
        report_df.to_csv(save_path, index=False)
        print(f"Summary report saved to {save_path}")
    
    return report_df

def analyze_missing_values(df):
    """Analyze missing values in the dataset"""
    missing_data = df.isnull().sum()
    missing_percentage = (missing_data / len(df)) * 100
    
    missing_df = pd.DataFrame({
        'Column': missing_data.index,
        'Missing_Count': missing_data.values,
        'Missing_Percentage': missing_percentage.values
    }).sort_values('Missing_Percentage', ascending=False)
    
    # Filter columns with missing values
    missing_df = missing_df[missing_df['Missing_Count'] > 0]
    
    if len(missing_df) > 0:
        print("Missing Values Analysis:")
        print(missing_df.to_string(index=False))
        
        # Plot missing values
        plt.figure(figsize=(12, 6))
        plt.subplot(1, 2, 1)
        plt.bar(missing_df['Column'], missing_df['Missing_Count'])
        plt.title('Missing Values Count')
        plt.xticks(rotation=45)
        
        plt.subplot(1, 2, 2)
        plt.bar(missing_df['Column'], missing_df['Missing_Percentage'])
        plt.title('Missing Values Percentage')
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        plt.close()  # Close instead of show
    else:
        print("No missing values found in the dataset!")
    
    return missing_df

def plot_target_distribution(df, target_col=None, figsize=(10, 6)):
    """Plot target variable distribution"""
    # Determine target column name
    if target_col is None:
        if 'Loan_Status' in df.columns:
            target_col = 'Loan_Status'
        elif 'loan_status' in df.columns:
            target_col = 'loan_status'
        elif ' loan_status' in df.columns:  # Handle leading space
            target_col = ' loan_status'
        else:
            print("Target column not found. Expected 'Loan_Status', 'loan_status', or ' loan_status'")
            return
    
    plt.figure(figsize=figsize)
    
    # Count plot
    plt.subplot(1, 2, 1)
    sns.countplot(data=df, x=target_col)
    plt.title(f'Distribution of {target_col}')
    plt.xlabel(target_col)
    plt.ylabel('Count')
    
    # Pie chart
    plt.subplot(1, 2, 2)
    target_counts = df[target_col].value_counts()
    plt.pie(target_counts.values, labels=target_counts.index, autopct='%1.1f%%', startangle=90)
    plt.title(f'{target_col} Distribution')
    
    plt.tight_layout()
    plt.close()  # Close instead of show
    
    # Print statistics
    print(f"Target Distribution:")
    print(target_counts)
    print(f"\nImbalance Ratio: {target_counts.min() / target_counts.max():.3f}")

def save_plots_to_file(plot_function, filename, *args, **kwargs):
    """Save a plot to file"""
    plt.figure()
    plot_function(*args, **kwargs)
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Plot saved to {filename}")

def format_percentage(value):
    """Format a value as percentage"""
    return f"{value * 100:.2f}%"

def get_model_performance_summary(results_dict):
    """Get a summary of model performances"""
    summary = {}
    
    for model_name, results in results_dict.items():
        summary[model_name] = {
            'Best Metric': max(results['f1_score'], results['auc']),
            'F1 Score': results['f1_score'],
            'AUC': results['auc'],
            'Precision': results['precision'],
            'Recall': results['recall']
        }
    
    return summary
