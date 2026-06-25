from flask import Flask, request, jsonify
from flask_cors import CORS
from health_advisor import get_health_prediction_and_advice

app = Flask(__name__)
# CORS इनेबल करना जरूरी है ताकि फ्रंटएंड और बैकएंड आपस में कनेक्ट हो सकें
CORS(app) 

@app.route('/', methods=['GET'])
def home():
    return jsonify({"status": "API is Live!", "message": "ML Health Engine is running."})

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # लीडर की वेबसाइट से JSON डेटा लेना
        user_data = request.json 
        # प्रेडिक्शन और एडवाइस जनरेट करना
        result = get_health_prediction_and_advice(user_data)
        # रिजल्ट वापस भेजना
        return jsonify(result)
    except Exception as e:
        return jsonify({"error": str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True)