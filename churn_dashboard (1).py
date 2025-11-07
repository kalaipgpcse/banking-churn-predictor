import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler

# Page configuration
st.set_page_config(
    page_title="Bank Churn Predictor",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .risk-high {
        background-color: #ff6b6b;
        padding: 10px;
        border-radius: 5px;
        color: white;
        text-align: center;
    }
    .risk-medium {
        background-color: #ffa500;
        padding: 10px;
        border-radius: 5px;
        color: white;
        text-align: center;
    }
    .risk-low {
        background-color: #2ecc71;
        padding: 10px;
        border-radius: 5px;
        color: white;
        text-align: center;
    }
</style>
""", unsafe_allow_html=True)

# Load the saved model
@st.cache_resource
def load_model():
    try:
        components = joblib.load('svm_churn_predictor.pkl')
        return components
    except:
        st.error("Model file not found. Please ensure 'svm_churn_predictor.pkl' is in the same directory.")
        return None

def predict_churn(features, model, scaler, feature_names):
    """Make churn prediction for input features"""
    # Create dataframe with correct column order
    input_df = pd.DataFrame([features], columns=feature_names)
    
    # Scale features
    input_scaled = scaler.transform(input_df)
    
    # Predict
    probability = model.predict_proba(input_scaled)[0, 1]
    prediction = model.predict(input_scaled)[0]
    
    return probability, prediction

def main():
    # Header
    st.markdown('<h1 class="main-header">🏦 Banking Client Churn Predictor</h1>', unsafe_allow_html=True)
    
    # Load model
    model_components = load_model()
    if model_components is None:
        return
    
    model = model_components['model']
    scaler = model_components['scaler']
    feature_names = model_components['feature_names']
    
    # Sidebar for navigation
    st.sidebar.title("Navigation")
    app_mode = st.sidebar.selectbox("Choose App Mode", 
                                   ["Single Client Prediction", "Batch Prediction", "Model Insights"])
    
    if app_mode == "Single Client Prediction":
        single_client_prediction(model, scaler, feature_names)
    elif app_mode == "Batch Prediction":
        batch_prediction(model, scaler, feature_names)
    else:
        model_insights()
    
def single_client_prediction(model, scaler, feature_names):
    """Single client prediction interface"""
    
    st.header("🔍 Single Client Churn Prediction")
    st.write("Enter client details to predict churn risk")
    
    # Create two columns for input
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Demographic Information")
        credit_score = st.slider("Credit Score", 300, 850, 650)
        age = st.slider("Age", 18, 80, 40)
        geography = st.selectbox("Geography", ["France", "Germany", "Spain"])
        gender = st.selectbox("Gender", ["Female", "Male"])
        
    with col2:
        st.subheader("Account Information")
        tenure = st.slider("Tenure (years)", 0, 10, 5)
        balance = st.number_input("Account Balance", 0.0, 300000.0, 50000.0)
        num_products = st.slider("Number of Products", 1, 4, 2)
        estimated_salary = st.number_input("Estimated Salary", 0.0, 300000.0, 75000.0)
        
        st.subheader("Activity Information")
        has_cr_card = st.radio("Has Credit Card", ["Yes", "No"])
        is_active_member = st.radio("Is Active Member", ["Yes", "No"])
    
    # Prepare features for prediction
    features = {
        'CreditScore': credit_score,
        'Age': age,
        'Tenure': tenure,
        'Balance': balance,
        'NumOfProducts': num_products,
        'EstimatedSalary': estimated_salary,
        'Geography_Germany': 1 if geography == "Germany" else 0,
        'Geography_Spain': 1 if geography == "Spain" else 0,
        'Gender_Male': 1 if gender == "Male" else 0,
        'HasCrCard_Yes': 1 if has_cr_card == "Yes" else 0,
        'IsActiveMember_Yes': 1 if is_active_member == "Yes" else 0
    }
    
    # Convert to list in correct order
    feature_values = [features[col] for col in feature_names]
    
    # Prediction button
    if st.button("Predict Churn Risk", type="primary"):
        probability, prediction = predict_churn(feature_values, model, scaler, feature_names)
        
        # Display results
        st.markdown("---")
        st.header("🎯 Prediction Results")
        
        # Risk level
        if probability >= 0.7:
            risk_class = "risk-high"
            risk_text = "HIGH RISK"
            recommendation = "🚨 Immediate retention action recommended"
        elif probability >= 0.5:
            risk_class = "risk-medium"
            risk_text = "MEDIUM RISK"
            recommendation = "⚠️ Monitor closely and consider engagement"
        else:
            risk_class = "risk-low"
            risk_text = "LOW RISK"
            recommendation = "✅ Low risk - standard monitoring"
        
        # Display risk
        st.markdown(f'<div class="{risk_class}"><h2>{risk_text}</h2></div>', unsafe_allow_html=True)
        
        # Probability gauge
        st.subheader(f"Churn Probability: {probability:.1%}")
        st.progress(float(probability))
        
        # Recommendations
        st.subheader("📋 Recommended Actions")
        st.info(recommendation)
        
        # Key factors
        st.subheader("🔍 Key Risk Factors")
        display_risk_factors(features, probability)

def display_risk_factors(features, probability):
    """Display factors contributing to churn risk"""
    factors = []
    
    # Age factor
    if features['Age'] > 45:
        factors.append(f"👤 Age {features['Age']} (higher risk demographic)")
    
    # Geography factor
    if features['Geography_Germany'] == 1:
        factors.append("🇩🇪 German client (higher risk region)")
    
    # Activity factor
    if features['IsActiveMember_Yes'] == 0:
        factors.append("💤 Inactive member (higher churn risk)")
    
    # Products factor
    if features['NumOfProducts'] == 1:
        factors.append("📦 Only 1 product (low engagement)")
    
    # Balance factor
    if features['Balance'] > 100000:
        factors.append("💰 High balance client (valuable but higher risk)")
    
    if factors:
        for factor in factors:
            st.write(f"• {factor}")
    else:
        st.write("• No major risk factors identified")

def batch_prediction(model, scaler, feature_names):
    """Batch prediction interface"""
    st.header("📊 Batch Client Prediction")
    st.write("Upload a CSV file with client data for batch predictions")
    
    uploaded_file = st.file_uploader("Choose CSV file", type="csv")
    
    if uploaded_file is not None:
        try:
            # Read uploaded file
            batch_data = pd.read_csv(uploaded_file)
            st.write("Preview of uploaded data:")
            st.dataframe(batch_data.head())
            
            # Check if required columns exist
            required_cols = ['CreditScore', 'Age', 'Geography', 'Gender', 'Tenure', 
                           'Balance', 'NumOfProducts', 'HasCrCard', 'IsActiveMember', 'EstimatedSalary']
            
            if all(col in batch_data.columns for col in required_cols):
                if st.button("Generate Batch Predictions", type="primary"):
                    with st.spinner("Processing predictions..."):
                        # Preprocess batch data
                        batch_processed = preprocess_batch_data(batch_data)
                        
                        # Make predictions
                        features_for_pred = batch_processed[feature_names]
                        features_scaled = scaler.transform(features_for_pred)
                        
                        probabilities = model.predict_proba(features_scaled)[:, 1]
                        predictions = model.predict(features_scaled)
                        
                        # Add predictions to data
                        results = batch_data.copy()
                        results['Churn_Probability'] = probabilities
                        results['Predicted_Churn'] = predictions
                        results['Risk_Level'] = results['Churn_Probability'].apply(
                            lambda x: 'High' if x >= 0.7 else 'Medium' if x >= 0.5 else 'Low'
                        )
                        
                        # Display results
                        st.success("Predictions completed!")
                        st.dataframe(results)
                        
                        # Download button
                        csv = results.to_csv(index=False)
                        st.download_button(
                            label="Download Predictions CSV",
                            data=csv,
                            file_name="batch_churn_predictions.csv",
                            mime="text/csv"
                        )
            else:
                st.error(f"Missing required columns. Please ensure your CSV has: {required_cols}")
                
        except Exception as e:
            st.error(f"Error processing file: {e}")

def preprocess_batch_data(df):
    """Preprocess batch data for prediction"""
    df_processed = df.copy()
    
    # Convert categorical variables
    df_processed['Geography_Germany'] = (df_processed['Geography'] == 'Germany').astype(int)
    df_processed['Geography_Spain'] = (df_processed['Geography'] == 'Spain').astype(int)
    df_processed['Gender_Male'] = (df_processed['Gender'] == 'Male').astype(int)
    df_processed['HasCrCard_Yes'] = (df_processed['HasCrCard'] == 'Yes').astype(int)
    df_processed['IsActiveMember_Yes'] = (df_processed['IsActiveMember'] == 'Yes').astype(int)
    
    return df_processed

def model_insights():
    """Display model insights and business recommendations"""
    st.header("📈 Model Insights & Business Intelligence")
    
    st.subheader("🎯 Top Churn Drivers Identified")
    
    drivers = [
        {"factor": "Number of Products", "impact": "High", "description": "Clients with fewer products are more likely to churn"},
        {"factor": "Age", "impact": "High", "description": "Older clients (40+) have higher churn rates"},
        {"factor": "Activity Status", "impact": "Medium", "description": "Inactive members churn at nearly double the rate"},
        {"factor": "Geography", "impact": "Medium", "description": "German clients have 32% churn rate vs 16% elsewhere"},
        {"factor": "Account Balance", "impact": "Medium", "description": "High-balance clients are leaving with their funds"}
    ]
    
    for driver in drivers:
        impact_color = "🔴" if driver["impact"] == "High" else "🟡" if driver["impact"] == "Medium" else "🟢"
        st.write(f"{impact_color} **{driver['factor']}** ({driver['impact']} Impact)")
        st.write(f"   {driver['description']}")
    
    st.subheader("💡 Recommended Retention Strategies")
    
    strategies = [
        "**Product Bundling**: Cross-sell to clients with only 1 product",
        "**German Market Review**: Investigate why German clients are leaving",
        "**Reactivation Campaigns**: Target inactive members with special offers",
        "**High-Value Client Program**: Premium services for high-balance clients",
        "**Age-Specific Engagement**: Programs tailored for clients 40+"
    ]
    
    for strategy in strategies:
        st.write(f"• {strategy}")
    
    st.subheader("📊 Model Performance")
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Overall Accuracy", "78.7%")
    with col2:
        st.metric("Churn Detection Rate", "73.7%")
    with col3:
        st.metric("High Risk Identified", "113 clients")

if __name__ == "__main__":
    main()
