import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import os

# 1. Setup
os.makedirs('images', exist_ok=True)
model = joblib.load('models/churn_model.pkl')
features = ['tenure_months', 'monthly_charges', 'is_contract', 'support_tickets', 'login_count']

# 2. Get Importance
# Random Forest allows us to extract how much each feature reduced "impurity"
importance = model.feature_importances_
feat_df = pd.DataFrame({'Feature': features, 'Importance': importance})
feat_df = feat_df.sort_values(by='Importance', ascending=False)

# 3. Plot
plt.figure(figsize=(10, 6))
sns.barplot(x='Importance', y='Feature', data=feat_df, palette='viridis')
plt.title('Key Drivers of Customer Churn')
plt.xlabel('Influence Score (Information Gain)')
plt.ylabel('Customer Behavior')

# 4. Save
plt.savefig('images/feature_importance.png')
print("✅ Visualization saved to images/feature_importance.png")
plt.show()