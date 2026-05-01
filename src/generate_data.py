import pandas as pd
import numpy as np
import os

os.makedirs('data', exist_ok=True)
np.random.seed(42)
n = 2000

data = {
    'tenure_months': np.random.randint(1, 72, n),
    'monthly_charges': np.random.uniform(20, 120, n),
    'is_contract': np.random.choice([0, 1], n, p=[0.7, 0.3]),
    'support_tickets': np.random.randint(0, 10, n),
    'login_count': np.random.randint(1, 30, n)
}
df = pd.DataFrame(data)

# Churn logic: High charges + many support tickets + no contract = high churn risk
p_churn = 0.1 + (0.3 * (1 - df['is_contract'])) + (0.3 * (df['support_tickets'] > 5))
df['churn'] = (np.random.rand(n) < p_churn).astype(int)

df.to_csv('data/churn_data.csv', index=False)
print("✅ Created: data/churn_data.csv")