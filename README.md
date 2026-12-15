Customer Churn Analysis Using Machine Learning

Project Overview

This project focuses on predicting customer churn in the telecommunications industry using Machine Learning techniques.

Customer churn refers to customers discontinuing the services of a company. The goal of this project is to analyze customer data, identify churn patterns, and build predictive models to help businesses understand customer retention.

Dataset

- Dataset: IBM Telco Customer Churn
- Total Records: 7,043
- Target Variable: Churn
- Features include:
  - Gender
  - Senior Citizen
  - Partner
  - Dependents
  - Tenure
  - Internet Service
  - Contract
  - Monthly Charges
  - Total Charges

Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- SQL
- Jupyter Notebook

Machine Learning Models

Two classification algorithms are used:

1. Logistic Regression
2. Random Forest Classifier

Model Performance

The currently recorded test results are:

Model| Precision| Recall
Logistic Regression| 0.5043| 0.7834
Random Forest| 0.5752| 0.6444

Logistic Regression achieves higher recall, while Random Forest achieves higher precision in the recorded results.

Project Workflow

1. Data Collection
2. Data Cleaning and Preprocessing
3. Exploratory Data Analysis (EDA)
4. Feature Engineering
5. Model Training
6. Model Evaluation
7. Customer Churn Prediction

Project Files

- "customer_churn_analysis.ipynb" – Data analysis and machine learning notebook.
- "train.py" – Python script for model training.
- "customer_analysis.sql" – SQL-based customer analysis.
- "requirements.txt" – Required Python libraries.
- "model_comparison.csv" – Model performance comparison.
- "logistic_regression_test_predictions.csv" – Logistic Regression predictions.
- "random_forest_test_predictions.csv" – Random Forest predictions.
- "WA_Fn-UseC_-Telco-Customer-Churn.csv" – Dataset.
- ".gitignore" – Git ignored files configuration.

Installation

Install the required dependencies:

pip install -r requirements.txt

How to Run

1. Clone this repository.
2. Install the required libraries.
3. Keep the dataset CSV in the project directory.
4. Run the training script:

python train.py

Alternatively, open "customer_churn_analysis.ipynb" using Jupyter Notebook and execute the cells.

Conclusion

This project demonstrates how Machine Learning can be used to analyze customer behavior and predict potential customer churn.

The comparison of Logistic Regression and Random Forest provides insights into different classification approaches and their performance.

Author

Ashish Mishra

GitHub: https://github.com/theashishmishra06
