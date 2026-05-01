import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib
import os

os.makedirs('models', exist_ok=True)
df = pd.read_csv('data/churn_data.csv')

X = df.drop(columns=['churn'])
y = df['churn']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestClassifier(n_estimators=100, class_weight='balanced')
model.fit(X_train, y_train)

print(f"📊 Model Recall: {classification_report(y_test, model.predict(X_test))}")
joblib.dump(model, 'models/churn_model.pkl')
print("💾 Model saved: models/churn_model.pkl")