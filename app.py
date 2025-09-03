from flask import Flask, request, jsonify, send_file
import joblib
import pandas as pd

app = Flask(__name__)

model_pipeline = joblib.load("B:/Project/AIML/models/delay_model_no_history.pkl")

@app.route("/")
def home():
    return send_file("B:/Project/AIML/index.html")  # <-- directly serve HTML

@app.route("/predict", methods=["POST"])
def predict_delay():
    try:
        data = request.get_json()
        required_cols = [
            'Airline', 'Departure_Airport', 'Arrival_Airport',
            'Scheduled_Dep_Hour', 'Scheduled_Arr_Hour',
            'Day_of_Week', 'Month', 'Holiday_Season',
            'Weather_Condition', 'Temperature', 'Wind_Speed',
            'Visibility', 'Rain_mm', 'Departure_Traffic', 'Arrival_Traffic'
        ]

        missing = [col for col in required_cols if col not in data]
        if missing:
            return jsonify({"error": f"Missing columns: {missing}"}), 400

        input_df = pd.DataFrame([data], columns=required_cols)
        prediction = model_pipeline.predict(input_df)[0]

        return jsonify({"predicted_delay_minutes": round(float(prediction), 2)})

    except Exception as e:
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
