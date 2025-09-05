import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.impute import SimpleImputer
import numpy as np
import joblib

df = pd.read_csv('raw-data.csv')

df = df.drop(columns=['V1'])

target = 'V32'
features = df.drop(columns=[target]).columns

X = df[features]
y = df[target]


X['V16'] = pd.to_datetime(X['V16'], format='%d-%m-%Y', errors='coerce')
X['V16_year'] = X['V16'].dt.year
X['V16_month'] = X['V16'].dt.month
X['V16_day'] = X['V16'].dt.day
X = X.drop(columns=['V16'])

numerical_cols = X.select_dtypes(include=np.number).columns
categorical_cols = X.select_dtypes(include=['object']).columns

numerical_imputer = SimpleImputer(strategy='mean')
X[numerical_cols] = numerical_imputer.fit_transform(X[numerical_cols])

categorical_imputer = SimpleImputer(strategy='most_frequent')
X[categorical_cols] = categorical_imputer.fit_transform(X[categorical_cols])

for col in categorical_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

train_accuracy = model.score(X_train, y_train)
test_accuracy = model.score(X_test, y_test)

# joblib.dump(model, 'random_forest_model.joblib')

print(f"Model Training Accuracy: {train_accuracy:.2f}")
print(f"Model Test Accuracy: {test_accuracy:.2f}")