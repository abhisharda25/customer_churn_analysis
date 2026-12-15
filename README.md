
# Customer Churn Prediction Using Machine Learning

1. Project Overview

Customer Churn Prediction is a Machine Learning project that predicts whether a customer is likely to leave a telecom service provider.

The project uses customer demographic information, account details, subscribed services, and billing information to identify customers who may discontinue their services.

The main objective is to help businesses understand customer churn and improve customer retention.

2. Dataset

The project uses the IBM Telco Customer Churn dataset.

- Total Records: 7,043
- Total Columns: 21
- Target Variable: Churn
- Features include customer demographics, tenure, contract type, payment method, monthly charges, and internet services.

3. Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- SQL
- Jupyter Notebook

4. Machine Learning Algorithms

Two machine learning algorithms were implemented:

1. Logistic Regression
2. Random Forest Classifier

Both models were trained and evaluated to compare their prediction performance.

5. Project Workflow

1. Data Collection
2. Data Cleaning and Preprocessing
3. Exploratory Data Analysis (EDA)
4. Feature Selection and Encoding
5. Train-Test Split
6. Model Training
7. Model Prediction
8. Model Evaluation and Comparison

6. Model Performance

The following precision and recall scores were obtained from the model comparison results:

Model| Precision| Recall
Logistic Regression| 50.43%| 78.34%
Random Forest| 57.52%| 64.44%

Note: These are the recorded precision and recall values. Accuracy and F1-score are not reported here.

7. Project Files

- "customer_churn_analysis.ipynb" – Data analysis and machine learning implementation.
- "WA_Fn-UseC_-Telco-Customer-Churn.csv" – Original dataset.
- "customer_analysis.sql" – SQL queries for customer analysis.
- "logistic_regression_test_predictions.csv" – Logistic Regression predictions.
- "random_forest_test_predictions.csv" – Random Forest predictions.
- "model_comparison.csv" – Model performance comparison.
- "requirements.txt" – Required Python libraries.
- "train.py" – Model training script.
- ".gitignore" – Files excluded from Git tracking.

8. Installation and Usage

Clone the repository:

git clone https://github.com/theashishmishra06/customer_churn_analysis.git

Navigate to the project folder:

cd customer_churn_analysis

Install the required libraries:

pip install -r requirements.txt

Open the Jupyter Notebook:

jupyter notebook

Open "customer_churn_analysis.ipynb" and run the cells.

9. Conclusion

This project demonstrates how machine learning algorithms can be used to predict customer churn.

Logistic Regression achieved higher recall, while Random Forest achieved higher precision in the recorded results.

The project provides a practical application of data analysis, SQL, and machine learning techniques.

10. Author

Ashish Mishra

GitHub: https://github.com/theashishmishra06
