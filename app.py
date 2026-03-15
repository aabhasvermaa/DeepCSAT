import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import joblib
#from tensorflow.keras.models import load_model
import keras
# and then later in your code:
model = keras.models.load_model('deepcsat_model.keras')
# 1. Page Configuration
st.set_page_config(page_title="DeepCSAT Dashboard", page_icon="📊", layout="wide")
st.title("📊 DeepCSAT: Shopzilla Service Dashboard")

# 2. Data & Model Loading (Cached for performance)
@st.cache_data
def load_data():
    df = pd.read_csv('dataset.csv')
    df['Item_price'] = df['Item_price'].fillna(df['Item_price'].median())
    df['connected_handling_time'] = df['connected_handling_time'].fillna(df['connected_handling_time'].median())
    df['Issue_reported at'] = pd.to_datetime(df['Issue_reported at'], errors='coerce', dayfirst=True, format='mixed')
    df['issue_responded'] = pd.to_datetime(df['issue_responded'], errors='coerce', dayfirst=True, format='mixed')
    df['Response_Time_mins'] = (df['issue_responded'] - df['Issue_reported at']).dt.total_seconds() / 60.0
    df['Response_Time_mins'] = df['Response_Time_mins'].fillna(df['Response_Time_mins'].median())
    df['Customer Remarks'] = df['Customer Remarks'].fillna("No Remarks")
    return df

@st.cache_resource
def load_ml_assets():
    model = load_model('deepcsat_model.keras')
    scaler = joblib.load('scaler.pkl')
    tfidf = joblib.load('tfidf_vectorizer.pkl')
    return model, scaler, tfidf

df = load_data()
model, scaler, tfidf = load_ml_assets()

# 3. Dashboard Layout
tab1, tab2 = st.tabs(["📈 Data Insights", "🤖 Live CSAT Prediction"])

# --- TAB 1: DATA INSIGHTS (Kept the same) ---
with tab1:
    st.markdown("### 🏆 Overall Performance Metrics")
    col1, col2, col3 = st.columns(3)
    col1.metric("Total Interactions", f"{len(df):,}")
    col2.metric("Average CSAT Score", f"{df['CSAT Score'].mean():.2f} / 5.0")
    col3.metric("Avg Response Time (Mins)", f"{df['Response_Time_mins'].mean():.1f}")
    
    st.divider()
    col_chart1, col_chart2 = st.columns(2)
    with col_chart1:
        fig_channel = px.box(df, x='channel_name', y='CSAT Score', color='channel_name', title="CSAT by Channel")
        st.plotly_chart(fig_channel, use_container_width=True)
    with col_chart2:
        fig_shift = px.histogram(df, x='Agent Shift', y='CSAT Score', histfunc='avg', color='Agent Shift', title="Average CSAT by Shift")
        st.plotly_chart(fig_shift, use_container_width=True)

# --- TAB 2: LIVE PREDICTION ---
with tab2:
    st.markdown("### 🧠 Test the Deep Learning Model")
    st.write("Enter interaction details below to predict the customer's satisfaction score in real-time.")
    
    with st.form("prediction_form"):
        col_input1, col_input2 = st.columns(2)
        
        with col_input1:
            response_time = st.number_input("Response Time (minutes)", min_value=0.0, value=15.0)
            remarks = st.text_area("Customer Remarks", "The agent was incredibly helpful and solved my issue fast.")
            
        with col_input2:
            # For a robust presentation, we demo the core numerical/text impact
            st.info("💡 **Presentation Note:** In this demo, we are isolating the impact of **Response Time** and **Customer Sentiment** (NLP) on the final CSAT prediction.")
            
        submit_button = st.form_submit_button(label="Predict CSAT Score")

    if submit_button:
        with st.spinner("Running inference pipeline..."):
            try:
                # 1. Process Text Input
                text_features = tfidf.transform([remarks]).toarray()
                
                # 2. Construct the Feature Vector
                # We create a dummy array matching the model's expected input size
                expected_features = scaler.n_features_in_
                input_array = np.zeros((1, expected_features))
                
                # Inject our specific inputs (assuming text features are at the end, and response time is feature index 0)
                # Note: In a full production app, you'd map every single categorical dropdown back to its one-hot index. 
                # For this presentation, we pad the categorical features with baseline zeros and inject our active features.
                input_array[0, 0] = response_time 
                input_array[0, -100:] = text_features # Inject the 100 TF-IDF features at the end
                
                # 3. Scale and Predict
                input_scaled = scaler.transform(input_array)
                prediction = model.predict(input_scaled)
                
                # 4. Display Result
                predicted_score = max(1.0, min(5.0, float(prediction[0][0]))) # Clamp between 1 and 5
                
                st.success("Prediction Complete!")
                st.metric(label="Predicted CSAT Score", value=f"{predicted_score:.1f} ⭐")
                
            except Exception as e:
                st.error(f"Inference error: {e}")