import pandas as pd
from sklearn.linear_model import LinearRegression
import joblib

# 1. Data Load
df = pd.read_csv('laptop.csv')

# 2. Pre-Processing
# Ab hum 'Brand' aur 'Processor' dono ko convert karenge
# Generation ko chhedne ki zaroorat nahi, wo already number hai
df_encoded = pd.get_dummies(df, columns=['Brand', 'Processor'])

# Column names dekh lo (Debugging ke liye)
print("Model in columns par train hoga:", df_encoded.columns)

X = df_encoded.drop('Price', axis=1)
y = df_encoded['Price']

# 3. Training
model = LinearRegression()
model.fit(X, y)

# 4. Save
joblib.dump(model, 'laptop_price_model_v3.pkl')
# Humne columns ki list bhi save karni padegi taake App confuse na ho
joblib.dump(X.columns, 'model_columns.pkl') 

print("✅ Model V3 (Core + Gen wala) Ready hai!")