import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
import joblib

print("🚀 Generating Enhanced 14-Parameter Enterprise Dataset...")
np.random.seed(42)
n_samples = 25000

# 11 Old Features
age = np.random.randint(18, 85, n_samples)
gender = np.random.choice([0, 1], n_samples)
weight = np.random.randint(45, 120, n_samples)
height_cm = np.random.randint(150, 190, n_samples)
bmi = weight / ((height_cm / 100) ** 2)
heart_rate = np.random.randint(55, 130, n_samples)
oxygen_level = np.random.randint(85, 100, n_samples)
systolic_bp = np.random.randint(90, 190, n_samples)
diastolic_bp = np.random.randint(60, 110, n_samples)
sugar_level = np.random.randint(70, 250, n_samples)
cholesterol = np.random.randint(130, 300, n_samples)
smoking_status = np.random.choice([0, 1], n_samples, p=[0.7, 0.3])
family_history = np.random.choice([0, 1], n_samples, p=[0.8, 0.2])

# 3 NEW Lifestyle Features
# 0: Sedentary, 1: Moderate, 2: Active
physical_activity = np.random.choice([0, 1, 2], n_samples, p=[0.4, 0.4, 0.2]) 
alcohol = np.random.choice([0, 1], n_samples, p=[0.6, 0.4]) # 0: No, 1: Yes
sleep_hours = np.random.randint(3, 11, n_samples) # 3 to 10 hours

df = pd.DataFrame({
    'Age': age, 'Gender': gender, 'BMI': bmi, 'Heart_Rate': heart_rate,
    'Oxygen_Level': oxygen_level, 'Systolic_BP': systolic_bp, 'Diastolic_BP': diastolic_bp,
    'Sugar_Level': sugar_level, 'Cholesterol': cholesterol, 'Smoking': smoking_status,
    'Family_History': family_history, 'Physical_Activity': physical_activity,
    'Alcohol': alcohol, 'Sleep_Hours': sleep_hours
})

# Enhanced Medical Logic incorporating Lifestyle
def evaluate_health(row):
    if row['Oxygen_Level'] < 90 or (row['Oxygen_Level'] < 93 and row['Smoking'] == 1):
        return 'Respiratory Chronic Issue'
    elif row['Sugar_Level'] > 140 or (row['Sugar_Level'] > 125 and row['BMI'] > 28 and row['Physical_Activity'] == 0):
        return 'Diabetes Risk'
    elif (row['Systolic_BP'] > 150 and row['Cholesterol'] > 240) or (row['Smoking'] == 1 and row['Alcohol'] == 1 and row['Systolic_BP'] > 140):
        return 'High Cardiovascular Risk'
    elif row['Systolic_BP'] > 140 or row['Diastolic_BP'] > 90 or (row['Sleep_Hours'] < 5 and row['Systolic_BP'] > 130):
        return 'Hypertension Risk'
    else:
        return 'Healthy / Normal'

df['Final_Diagnosis'] = df.apply(evaluate_health, axis=1)

X = df.drop(columns=['Final_Diagnosis'])
y = df['Final_Diagnosis']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

model = RandomForestClassifier(n_estimators=150, max_depth=15, class_weight='balanced', random_state=42)
model.fit(X_train_scaled, y_train)

print("💾 Saving Models...")
joblib.dump(model, 'enterprise_health_model.pkl')
joblib.dump(scaler, 'data_scaler.pkl')
print("✅ Done! Models with 14 parameters are ready.")