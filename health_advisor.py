import joblib

def get_health_prediction_and_advice(input_data):
    model = joblib.load('enterprise_health_model.pkl')
    scaler = joblib.load('data_scaler.pkl')
    
    # 14 Features exactly in order
    feature_values = [
        input_data['Age'], input_data['Gender'], input_data['BMI'], 
        input_data['Heart_Rate'], input_data['Oxygen_Level'], 
        input_data['Systolic_BP'], input_data['Diastolic_BP'], 
        input_data['Sugar_Level'], input_data['Cholesterol'], 
        input_data['Smoking'], input_data['Family_History'],
        input_data['Physical_Activity'], input_data['Alcohol'], 
        input_data['Sleep_Hours']
    ]
    
    scaled_features = scaler.transform([feature_values])
    predicted_disease = model.predict(scaled_features)[0]
    
    recommendations = []
    
    # Existing Medical Recommendations
    if input_data['Sugar_Level'] > 125:
        recommendations.append("⚠️ Monitor your blood sugar. Avoid refined carbohydrates.")
    if input_data['Systolic_BP'] > 130:
        recommendations.append("⚠️ Keep an eye on your blood pressure. Reduce salt intake.")
    if input_data['Cholesterol'] > 200:
        recommendations.append("⚠️ Limit saturated fats to manage your cholesterol levels.")
    
    # NEW Lifestyle Recommendations
    if input_data['Physical_Activity'] == 0:
        recommendations.append("🏃‍♂️ Your physical activity is quite low. Start with 20 minutes of daily light walking to boost metabolism.")
    elif input_data['Physical_Activity'] == 1 and input_data['BMI'] > 25:
        recommendations.append("🏃‍♂️ Increase your workout intensity. Include cardio to help lower your BMI.")

    if input_data['Alcohol'] == 1:
        recommendations.append("🍷 Frequent alcohol consumption increases liver stress and blood pressure. Try to minimize intake.")
        
    if input_data['Sleep_Hours'] < 6:
        recommendations.append("😴 You are getting less than 6 hours of sleep. Poor sleep directly spikes stress hormones and blood pressure. Aim for 7-8 hours.")
    
    if not recommendations:
        recommendations.append("✨ Your vitals and lifestyle are excellent! Keep up the good work.")

    return {
        "disease": predicted_disease,
        "recommendations": recommendations
    }
# --- TESTING KE LIYE DUMMY DATA ---
if __name__ == "__main__":
    print("Testing ML Model and Recommendation Engine...\n")
    
    # Ek dummy user ka form data
    dummy_user_data = {
        'Age': 55, 
        'Gender': 1, 
        'BMI': 29.5,                # High BMI (Overweight)
        'Heart_Rate': 90, 
        'Oxygen_Level': 96,
        'Systolic_BP': 155,         # High BP
        'Diastolic_BP': 95, 
        'Sugar_Level': 160,         # High Sugar
        'Cholesterol': 230, 
        'Smoking': 0, 
        'Family_History': 1,
        'Physical_Activity': 0,     # Sedentary lifestyle
        'Alcohol': 0, 
        'Sleep_Hours': 5            # Low sleep
    }

    # Apne function ko call karo is dummy data ke sath
    result = get_health_prediction_and_advice(dummy_user_data)

    # Result Print Karo
    print("====================================")
    print(f"🩺 PREDICTED DISEASE: {result['disease']}")
    print("====================================\n")
    print("💡 ACTIONABLE RECOMMENDATIONS:")
    for i, advice in enumerate(result['recommendations'], start=1):
        print(f" {i}. {advice}")
    print("====================================")