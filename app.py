import streamlit as st
import pandas as pd
import joblib

# Load the trained model
pipeline = joblib.load('model_churn.pkl')

st.set_page_config(page_title="Telco Churn Prediction", layout="wide")
st.title("📡 Telco Customer Churn Prediction")

# Input Form
with st.form("churn_form"):
    st.subheader("Customer Service Details")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        tenure = st.slider("Tenure (Months)", 0, 72, 12)
        contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
        internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        
    with col2:
        monthly_charges = st.number_input("Monthly Charges ($)", 0.0, 200.0, 70.0)
        total_charges = st.number_input("Total Charges ($)", 0.0, 10000.0, monthly_charges * tenure)
        payment_method = st.selectbox("Payment Method", [
            "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
        ])
        
    with col3:
        tech_support = st.selectbox("Tech Support?", ["No", "Yes", "No internet service"])
        online_security = st.selectbox("Online Security?", ["No", "Yes", "No internet service"])
        paperless = st.selectbox("Paperless Billing?", ["Yes", "No"])

    st.subheader("Demographics & Extra Services")
    col4, col5, col6 = st.columns(3)
    
    with col4:
        gender = st.selectbox("Gender", ["Male", "Female"])
        senior = st.selectbox("Senior Citizen", [0, 1], format_func=lambda x: "Yes" if x==1 else "No")
        partner = st.selectbox("Has Partner?", ["Yes", "No"])
        dependents = st.selectbox("Has Dependents?", ["Yes", "No"])
        
    with col5:
        phone_service = st.selectbox("Phone Service?", ["Yes", "No"])
        multiple_lines = st.selectbox("Multiple Lines?", ["No", "Yes", "No phone service"])
        online_backup = st.selectbox("Online Backup?", ["No", "Yes", "No internet service"])
    
    with col6:
        device_protection = st.selectbox("Device Protection?", ["No", "Yes", "No internet service"])
        streaming_tv = st.selectbox("Streaming TV?", ["No", "Yes", "No internet service"])
        streaming_movies = st.selectbox("Streaming Movies?", ["No", "Yes", "No internet service"])

    submit = st.form_submit_button("Predict Churn Risk")

if submit:
    # Create DataFrame matching the training data EXACTLY
    input_data = pd.DataFrame({
        'gender': [gender],
        'SeniorCitizen': [senior],
        'Partner': [partner],
        'Dependents': [dependents],
        'tenure': [tenure],
        'PhoneService': [phone_service],
        'MultipleLines': [multiple_lines],
        'InternetService': [internet_service],
        'OnlineSecurity': [online_security],
        'OnlineBackup': [online_backup],
        'DeviceProtection': [device_protection],
        'TechSupport': [tech_support],
        'StreamingTV': [streaming_tv],
        'StreamingMovies': [streaming_movies],
        'Contract': [contract],
        'PaperlessBilling': [paperless],
        'PaymentMethod': [payment_method],
        'MonthlyCharges': [monthly_charges],
        'TotalCharges': [total_charges]
    })
    
    # Prediction
    prediction = pipeline.predict(input_data)[0]
    probability = pipeline.predict_proba(input_data)[0][1]
    
    st.markdown("---")
    
    if prediction == 1:
        st.error(f"🚨 **High Churn Risk** (Probability: {probability:.2%})")
        st.write("💰 **Business Action:** Authorize a 15% discount or upgrade offer.")
    else:
        st.success(f"✅ **Low Churn Risk** (Probability: {probability:.2%})")
        st.write("👍 **Business Action:** Standard service check-in.")