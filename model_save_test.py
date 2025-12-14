import joblib
import pandas as pd

# 1. Saved Model Load karo (Data ki zaroorat nahi hai yahan)
loaded_model = joblib.load('laptop_price_model_v3.pkl')
model_columns = joblib.load('model_columns.pkl')

# 2. Direct Prediction
# Example: HP laptop with i5, 16GB RAM, 256GB Storage, Gen 11
new_laptop = pd.DataFrame(columns=model_columns)
new_laptop.loc[0] = 0  # All zeros

new_laptop['RAM_GB'] = 16
new_laptop['Storage'] = 256
new_laptop['Generation'] = 11
new_laptop['Brand_HP'] = 1
new_laptop['Processor_i5'] = 1

price = loaded_model.predict(new_laptop)
print(f"Loaded Model says Price: {int(price[0])}")