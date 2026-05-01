import joblib
import pandas as pd

model = joblib.load('models/churn_model.pkl')

print("--- 📉 Customer Churn Risk Checker ---")
ten = int(input("Tenure (months): "))
mon = float(input("Monthly Charges ($): "))
con = int(input("Contract? (1=Yes, 0=No): "))
tic = int(input("Support Tickets: "))
log = int(input("Logins/Month: "))

features = ['tenure_months', 'monthly_charges', 'is_contract', 'support_tickets', 'login_count']
input_df = pd.DataFrame([[ten, mon, con, tic, log]], columns=features)

prob = model.predict_proba(input_df)[0, 1]
print(f"\nResult: {'⚠️ HIGH RISK' if prob > 0.5 else '✅ LOW RISK'}")
print(f"Churn Probability: {prob*100:.1f}%")