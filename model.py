import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
import numpy as np
import joblib

# Load the dataset
df = pd.read_csv('raw-data.csv')

# Rename columns using the provided mapping
df.rename(columns={
    'V1': 'Customer ID',
    'V2': 'Customer has bounced in first EMI', 
    'V3': 'No of times bounced 12 months',
    'V4': 'Maximum MOB',
    'V5': 'No of times bounced while repaying the loan',
    'V6': 'EMI',
    'V7': 'Loan Amount',
    'V8': 'Tenure',
    'V9': 'Dealer codes from where customer has purchased the Two wheeler',
    'V10': 'Product code of Two wheeler', 
    'V11': 'No of advance EMI paid',
    'V12': 'Rate of interest',
    'V13': 'Gender',
    'V14': 'Employment type',
    'V15': 'Resident type of customer',
    'V16': 'Date of birth',
    'V17': 'Customer age when loanwas taken',
    'V18': 'No of loans',
    'V19': 'No of secured loans',
    'V20': 'No of unsecured loans',
    'V21': 'Max amount sanctioned in the Live loans',
    'V22': 'No of new loans in last 3 months',
    'V23': 'Total sanctioned amount in the secured Loans which are Live',
    'V24': 'Total sanctioned amount in the unsecured Loans which are Live',
    'V25': 'Maximum amount sanctioned for any Two wheeler loan',
    'V26': 'Time since last Personal loan taken (in months)',
    'V27': 'Time since first consumer durables loan taken (in months)',
    'V28': 'No of times 30 days past due in last 6 months',
    'V29': 'No of times 60 days past due in last 6 months',
    'V30': 'No of times 90 days past due in last 3 months',
    'V31': 'Tier',
    'V32': 'Target variable'
}, inplace=True)

# Define target and features
target = 'Target variable'
y = df[target]
X = df.drop(columns=[target, 'Customer ID'])

# Handle the date column 'Date of birth' by extracting new features
X['Date of birth'] = pd.to_datetime(X['Date of birth'], format='%d-%m-%Y', errors='coerce')
X['Date of birth_year'] = X['Date of birth'].dt.year
X['Date of birth_month'] = X['Date of birth'].dt.month
X['Date of birth_day'] = X['Date of birth'].dt.day
X = X.drop(columns=['Date of birth'])

# Separate columns by data type after feature engineering
numerical_cols = X.select_dtypes(include=np.number).columns
categorical_cols = X.select_dtypes(include=['object']).columns

# Split data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Impute missing values and encode categorical features on the training and test sets
# This prevents data leakage from the test set into the training process

# Numerical Imputation
numerical_imputer = SimpleImputer(strategy='mean')
X_train[numerical_cols] = numerical_imputer.fit_transform(X_train[numerical_cols])
X_test[numerical_cols] = numerical_imputer.transform(X_test[numerical_cols])

# Categorical Imputation and Encoding
for col in categorical_cols:
    categorical_imputer = SimpleImputer(strategy='most_frequent')
    X_train[col] = categorical_imputer.fit_transform(X_train[[col]])[:, 0]
    X_test[col] = categorical_imputer.transform(X_test[[col]])[:, 0]

    le = LabelEncoder()
    le.fit(X_train[col])
    
    # Identify unseen labels in the test set
    unseen_labels = set(X_test[col]) - set(le.classes_)
    
    # Replace unseen labels with the most frequent category from the training set
    if unseen_labels:
        most_frequent_value = X_train[col].mode()[0]
        X_test[col] = X_test[col].apply(lambda x: x if x not in unseen_labels else most_frequent_value)

    X_train[col] = le.transform(X_train[col])
    X_test[col] = le.transform(X_test[col])

# Train the Random Forest model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate model performance
train_accuracy = model.score(X_train, y_train)
test_accuracy = model.score(X_test, y_test)

# Save the trained model to a file
joblib.dump(model, 'random_forest_model.joblib')

print(f"Model Training Accuracy: {train_accuracy:.2f}")
print(f"Model Test Accuracy: {test_accuracy:.2f}")
