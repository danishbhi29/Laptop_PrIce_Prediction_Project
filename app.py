import streamlit as st
import joblib
import pandas as pd

# 1. Load Model AND Columns
model = joblib.load('laptop_price_model_v3.pkl')
model_columns = joblib.load('model_columns.pkl') # Columns ki list load ki

st.title("💻 Super Laptop Price Predictor")

# --- USER INPUTS ---
col1, col2 = st.columns(2) # Do columns banaye taake app acha dikhe

with col1:
    brand = st.selectbox("Brand", ["HP", "Dell", "Lenovo", "Apple"])
    ram = st.number_input("RAM (GB)", 4, 64, 8)
    processor = st.selectbox("Processor", ["i3", "i5", "i7", "M1", "M2"])

with col2:
    storage = st.number_input("Storage (GB)", 128, 2000, 256)
    generation = st.number_input("Generation (Intel ke liye)", 1, 14, 11)
    # Note: Agar Apple select ho toh Generation matter nahi karti

if st.button("Price Batao 🚀"):
    
    # 2. DataFrame Banana (Trick Part)
    # Hum ek khali DataFrame banayenge unhi columns ka jo Model ne seekhe thay
    input_data = pd.DataFrame(columns=model_columns)
    
    # Ek nayi row add karo jisme sab 0 ho
    input_data.loc[0] = 0
    
    # Ab Values Fill karo
    input_data['RAM_GB'] = ram
    input_data['Storage'] = storage
    input_data['Generation'] = generation
    
    # One-Hot Encoding Manual Setup
    # Agar user ne 'HP' select kiya, toh 'Brand_HP' column ko 1 kar do
    brand_col = f"Brand_{brand}"
    proc_col = f"Processor_{processor}"
    
    if brand_col in input_data.columns:
        input_data[brand_col] = 1
        
    if proc_col in input_data.columns:
        input_data[proc_col] = 1
        
    # 3. Prediction
    prediction = model.predict(input_data)
    st.subheader(f"💰 Estimated Price: Rs. {int(prediction[0])}")