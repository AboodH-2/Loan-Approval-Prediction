# Loan Approval Prediction

A machine learning web application that predicts loan approval based on applicant information using a Random Forest model with 97.49% F1-Score accuracy.

## 🚀 Features

- **High Accuracy**: Random Forest model achieving 97.49% F1-Score and 99.79% AUC
- **Web Interface**: Modern Flask web application with Bootstrap UI
- **Real-time Predictions**: Instant loan approval predictions
- **Comprehensive Analysis**: Handles missing values, categorical encoding, and feature scaling
- **API Endpoint**: RESTful API for programmatic access

## 📊 Model Performance

| Metric | Score |
|--------|-------|
| **F1-Score** | 97.49% |
| **Accuracy** | 98.13% |
| **Precision** | 98.73% |
| **Recall** | 96.28% |
| **AUC** | 99.79% |

### 📈 Visualizations

The project includes comprehensive visualizations showcasing data analysis and model performance:

- **Data Distribution**: Loan status distribution, income patterns, and feature analysis
- **Correlation Matrix**: Feature relationships and dependencies
- **Model Performance**: Confusion matrix and ROC curve
- **Feature Importance**: Key factors influencing loan approval decisions
- **Model Comparison**: Performance comparison across different algorithms
- **Web App Mockup**: Visual representation of the user interface

![Data Distribution](results/data_distribution.png)
*Dataset analysis showing loan approval distribution and key feature patterns*

![Model Performance](results/model_performance.png)
*Confusion matrix and ROC curve demonstrating 97.49% accuracy*

![Feature Importance](results/feature_importance.png)
*Key factors influencing loan approval decisions*

## 🛠️ Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/AboodH-2/Loan-Approval-Prediction.git
   cd Loan-Approval-Prediction
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Prepare the dataset**
   - Place your `loan_approval_dataset.csv` file in the `data/` directory
   - The dataset should contain columns: `loan_id`, ` no_of_dependents`, ` education`, ` self_employed`, ` income_annum`, ` loan_amount`, ` loan_term`, ` cibil_score`, ` residential_assets_value`, ` commercial_assets_value`, ` luxury_assets_value`, ` bank_asset_value`, ` loan_status`

4. **Train the model**
   ```bash
   python retrain_model.py
   ```

5. **Run the web application**
   ```bash
   python app.py
   ```

6. **Access the application**
   - Open your browser and go to: `http://localhost:5000`

## 📁 Project Structure

```
Loan-Approval-Prediction/
├── app.py                 # Flask web application
├── retrain_model.py       # Model training script
├── requirements.txt       # Python dependencies
├── README.md             # Project documentation
├── LICENSE               # MIT License
├── data/                 # Dataset directory
│   └── loan_approval_dataset.csv
├── models/               # Trained models and preprocessors
│   ├── best_model.pkl
│   └── preprocessors.pkl
├── results/              # Generated visualizations
│   ├── data_distribution.png
│   ├── correlation_matrix.png
│   ├── model_performance.png
│   ├── feature_importance.png
│   ├── model_comparison.png
│   ├── web_app_mockup.png
│   └── performance_summary.txt
├── templates/            # HTML templates
│   ├── base.html
│   ├── index.html
│   ├── result.html
│   ├── about.html
│   ├── 404.html
│   └── 500.html
└── src/                  # Source code modules
    ├── data_preprocessing.py
    ├── model_training.py
    └── utils.py
```

## 🎯 Usage

### Web Interface

1. **Fill out the loan application form** with:
   - Number of Dependents
   - Education Level (Graduate/Not Graduate)
   - Self Employment Status (Yes/No)
   - Monthly Income
   - Loan Amount
   - Loan Term (in months)
   - Credit Score (0-1 scale)

2. **Click "Predict Loan Approval"** to get instant results

3. **View the prediction** with confidence score and detailed analysis

### API Usage

The application also provides a REST API endpoint:

```bash
curl -X POST http://localhost:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
    " no_of_dependents": 2,
    " education": "Graduate",
    " self_employed": "No",
    " income_annum": 500000,
    " loan_amount": 100000,
    " loan_term": 12,
    " cibil_score": 750,
    " residential_assets_value": 0,
    " commercial_assets_value": 0,
    " luxury_assets_value": 0,
    " bank_asset_value": 0
  }'
```

## 🔧 Technical Details

### Data Preprocessing
- **Missing Value Handling**: Median imputation for numeric, mode for categorical
- **Categorical Encoding**: Label encoding for categorical features
- **Feature Scaling**: StandardScaler for numerical features
- **Target Encoding**: Label encoding for loan status

### Model Architecture
- **Algorithm**: Random Forest Classifier
- **Hyperparameters**: n_estimators=100, random_state=42
- **Cross-validation**: Stratified train-test split (80-20)

### Features Used
- Number of Dependents
- Education Level
- Self Employment Status
- Annual Income
- Loan Amount
- Loan Term
- CIBIL Score
- Asset Values (Residential, Commercial, Luxury, Bank)

## 📈 Model Comparison

| Model | F1-Score | Accuracy | AUC |
|-------|----------|----------|-----|
| **Random Forest** | **97.49%** | **98.13%** | **99.79%** |
| Decision Tree | 96.24% | 97.19% | 96.77% |
| Logistic Regression | 89.56% | 92.27% | 97.45% |

## 🚀 Deployment

### Local Development
```bash
python app.py
```

### Production Deployment
For production deployment, consider using:
- **Gunicorn**: `gunicorn -w 4 -b 0.0.0.0:5000 app:app`
- **Docker**: Create a Dockerfile for containerized deployment
- **Cloud Platforms**: Deploy to Heroku, AWS, or Google Cloud

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📝 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 👨‍💻 Author

**AboodH-2**
- GitHub: [@AboodH-2](https://github.com/AboodH-2)

## 🙏 Acknowledgments

- Dataset: Loan Approval Prediction Dataset
- Libraries: scikit-learn, Flask, pandas, numpy
- UI Framework: Bootstrap 5

---

⭐ **Star this repository if you find it helpful!**
