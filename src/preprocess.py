import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

def load_data(path='data/churn.csv'):
    """
    Load and clean Telco Customer Churn dataset.
    """
    df = pd.read_csv(path)
    
    # 1. Drop CustomerID as it is not a feature
    if 'customerID' in df.columns:
        df = df.drop('customerID', axis=1)
        
    # 2. Convert TotalCharges to numeric (handles empty strings " " by coercing to NaN)
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    
    # 3. Drop rows with NaN TotalCharges (usually very few rows)
    df = df.dropna(subset=['TotalCharges'])
    
    # 4. Map Target 'Churn' from Yes/No to 1/0 if it's currently string
    if df['Churn'].dtype == 'object':
        df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
        
    return df

def get_preprocessor():
    """
    Returns the Scikit-Learn ColumnTransformer object.
    Matches the specific columns of the Telco dataset.
    """
    # Define features based on the provided columns
    numerical_features = ['tenure', 'MonthlyCharges', 'TotalCharges']
    
    categorical_features = [
        'gender', 'SeniorCitizen', 'Partner', 'Dependents', 
        'PhoneService', 'MultipleLines', 'InternetService', 
        'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 
        'TechSupport', 'StreamingTV', 'StreamingMovies', 
        'Contract', 'PaperlessBilling', 'PaymentMethod'
    ]

    # Pipeline for Numerical Data
    num_pipeline = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    # Pipeline for Categorical Data
    cat_pipeline = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore'))
    ])

    # Combine into a ColumnTransformer
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', num_pipeline, numerical_features),
            ('cat', cat_pipeline, categorical_features)
        ]
    )
    
    return preprocessor