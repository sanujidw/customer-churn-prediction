import streamlit as st
import pickle
import numpy as np

model = pickle.load(open("churn_model.pkl", "rb"))

st.title("Customer Churn Prediction")

tenure = st.number_input("Tenure (months)", 0, 72)
monthly_charges = st.number_input("Monthly Charges", 0.0, 200.0)
contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])

contract_map = {"Month-to-month": 0, "One year": 1, "Two year": 2}
contract_encoded = contract_map[contract]

if st.button("Predict"):
    input_data = np.array([[tenure, monthly_charges, contract_encoded]])
    prediction = model.predict(input_data)
    probability = model.predict_proba(input_data)[0][1]

    st.write(f"Churn Probability: {probability:.2f}")

    if prediction[0] == 1:
        st.error("⚠️ Customer likely to churn")
    else:
        st.success("✅ Customer likely to stay")
