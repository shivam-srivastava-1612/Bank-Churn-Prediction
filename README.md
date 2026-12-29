# Bank-Churn-Prediction
Predicts the churn accuracy of the bank customers based on their demographic and behavioural attributes.

•	It is based on the tabular dataset containing historical data of bank customers, typically used for binary classification tasks (churn prediction).

1.	Size & Scope: It contains records for approximately 10,000 customers.
2.	Features: The dataset includes demographic and behavioral attributes such as CreditScore, Geography (France, Spain, Germany), Gender, Age, Tenure (years as a customer), Balance, NumOfProducts, HasCrCard, IsActiveMember, and EstimatedSalary.
3.	Target Variable: The Exited column serves as the target variable, where 1 indicates the customer has churned (left the bank) and 0 indicates they have stayed.


•	The jupyter notebook documents the end-to-end data science pipeline applied to the Churn_Modeling.csv dataset. Based on the code and outputs, the notebook covers the following key phases:

1.	Exploratory Data Analysis (EDA): It includes visualizations to understand the data, such as a pairplot for feature relationships, a correlation heatmap to check multicollinearity, and boxplots to identify outliers in numerical columns.
2.	Data Preprocessing: The notebook handles data distribution checks, outlier treatment, and feature scaling. It also addresses class imbalance using SMOTE (Synthetic Minority Over-sampling Technique) to balance the target variable distribution.
3.	Machine Learning Modeling: It implements and evaluates several traditional ML algorithms, including Decision Tree, Random Forest, SVM, and KNN.
4.	Deep Learning (ANN): It builds an Artificial Neural Network (ANN) using Keras/TensorFlow, incorporating techniques like Dropout for regularization.
5.	Model Evaluation: The notebook thoroughly evaluates model performance using Accuracy scores, Classification Reports (Precision, Recall, F1-Score), and Confusion Matrix heatmaps for visual interpretation.
