import pandas as pd
from sklearn.metrics import confusion_matrix
import pickle
from preprocess import preprocess_data
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/churn.csv")
X, y = preprocess_data(df)

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = pickle.load(open("churn_model.pkl", "rb"))
y_pred = model.predict(X_test)

TN, FP, FN, TP = confusion_matrix(y_test, y_pred).ravel()

cost = (FN * 500) + (FP * 50)
print("Total Business Cost: $", cost)
