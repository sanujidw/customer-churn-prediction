# src/train_model.py
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Import local modules
from preprocess import load_data, get_preprocessor
from evaluate_cost import calculate_business_cost

def train():
    # 1. Load Data
    print("Loading Telco Churn data...")
    df = load_data()
    
    X = df.drop('Churn', axis=1)
    y = df['Churn']

    # 2. Split Data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 3. Define Models to Compare
    models = {
        'LogisticRegression': LogisticRegression(max_iter=1000, random_state=42),
        'RandomForest': RandomForestClassifier(n_estimators=100, random_state=42)
    }

    best_model_name = None
    min_cost = float('inf')
    best_pipeline = None

    preprocessor = get_preprocessor()

    print("\n--- Model Evaluation (Cost-Based) ---")
    print(f"False Negative Cost: $500 (Lost Customer)")
    print(f"False Positive Cost: $50 (Retention Discount)\n")
    
    for name, model in models.items():
        # Create Pipeline
        pipeline = Pipeline(steps=[
            ('preprocessor', preprocessor),
            ('classifier', model)
        ])
        
        # Train
        pipeline.fit(X_train, y_train)
        
        # Predict
        y_pred = pipeline.predict(X_test)
        
        # Evaluate Business Cost
        cost, cm = calculate_business_cost(y_test, y_pred)
        accuracy = accuracy_score(y_test, y_pred)
        
        print(f"Model: {name}")
        print(f"  Accuracy: {accuracy:.4f}")
        print(f"  Business Cost: ${cost}")
        print(f"  Confusion Matrix:\n{cm}\n")
        
        # Select Best Model based on Cost (Lower is better)
        if cost < min_cost:
            min_cost = cost
            best_model_name = name
            best_pipeline = pipeline

    # 4. Save Best Model
    print(f"🏆 Best Model selected: {best_model_name} with Total Cost: ${min_cost}")
    joblib.dump(best_pipeline, 'model_churn.pkl')
    print("✅ Model saved to 'model_churn.pkl'")

if __name__ == "__main__":
    train()