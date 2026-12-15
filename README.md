
# Customer Churn Prediction & Retention Analysis

## Project Overview

This project focuses on predicting customer churn using Machine Learning techniques on the IBM Telco Customer Churn dataset.

The main objective is to identify customers who are likely to leave a telecom service provider and compare the performance of two Machine Learning algorithms:

- Logistic Regression
- Random Forest Classifier

The project also analyzes customer behavior and identifies factors associated with customer churn to support better customer retention strategies.

## Dataset Information

- **Dataset:** IBM Telco Customer Churn
- **Total Records:** 7,043
- **Total Features:** 21
- **Target Variable:** Churn

The dataset contains customer information such as:

- Gender
- Senior Citizen
- Partner and Dependents
- Tenure
- Internet Service
- Contract Type
- Monthly Charges
- Total Charges
- Churn Status

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Google Colab
- Jupyter Notebook

## Machine Learning Algorithms

### 1. Logistic Regression

A supervised machine learning classification algorithm used to predict whether a customer is likely to leave a telecom service.

### 2. Random Forest Classifier

An ensemble learning algorithm that combines multiple decision trees to perform classification and improve prediction performance.

## Project Workflow

1. Import required libraries.
2. Load and inspect the dataset.
3. Perform data preprocessing and cleaning.
4. Prepare features and target variables.
5. Split data into training and testing sets.
6. Train Logistic Regression and Random Forest models.
7. Evaluate model performance using classification metrics.
8. Compare both models.
9. Export test predictions and model comparison reports.

## Repository Structure

```text
customer_churn_analysis/
│
├── customer_churn_analysis.ipynb
├── WA_Fn-UseC_-Telco-Customer-Churn.csv
├── logistic_regression_test_predictions.csv
├── random_forest_test_predictions.csv
├── model_comparison.csv
└── README.md
```

## How to Run the Project

1. Clone or download this repository.
2. Open `customer_churn_analysis.ipynb` in Google Colab or Jupyter Notebook.
3. Upload the dataset file:
   `WA_Fn-UseC_-Telco-Customer-Churn.csv`
4. Run all notebook cells sequentially.
5. Review the generated predictions and model comparison reports.

## Output Files

- **logistic_regression_test_predictions.csv** – Test predictions generated using Logistic Regression.
- **random_forest_test_predictions.csv** – Test predictions generated using Random Forest.
- **model_comparison.csv** – Performance comparison of both machine learning models.

## Model Evaluation

The models are evaluated using the following performance metrics:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix

These metrics help compare the classification performance of both models, particularly their ability to identify customers who are likely to churn.

## Project Objective

The ultimate goal is to use machine learning to identify potential customer churn, understand customer behavior, and support data-driven customer retention strategies.

**Note:** Model predictions indicate potential churn risk. They do not establish the causes of customer churn or guarantee churn reduction.

## Author

**Ashish Mishra**

GitHub: https://github.com/theashishmishra06

