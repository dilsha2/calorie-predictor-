from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import logging

app = Flask(__name__)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(message)s',
    handlers=[logging.StreamHandler()]
)

logging.info("Starting Flask app and loading model...")

# Load the trained best model
model = joblib.load("best_model.pkl")

logging.info("Model loaded successfully.")

@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        sex = data.get("Sex")
        age = float(data.get("Age"))
        height = float(data.get("Height"))
        weight = float(data.get("Weight"))
        duration = float(data.get("Duration"))
        heart_rate = float(data.get("Heart_Rate"))
        body_temp = float(data.get("Body_Temp"))

        # Convert sex to numeric if your model doesn't handle string categories
        sex_value = 1 if sex.lower() == "male" else 0

        # Prepare input dataframe
        input_data = pd.DataFrame([[
            sex_value, age, height, weight, duration, heart_rate, body_temp
        ]], columns=["Sex", "Age", "Height", "Weight", "Duration", "Heart_Rate", "Body_Temp"])

        # Predict calories burned
        prediction = float(model.predict(input_data)[0])

        # Clamp: Ensure calories burned is at least 1.0
        MIN_CALORIES = 1.0
        if prediction <= 0:
            logging.warning(f"Model predicted {prediction}, clamping to {MIN_CALORIES}.")
            prediction = MIN_CALORIES

        # Round final output
        prediction = round(prediction, 2)

        return jsonify({"prediction": prediction})

    except Exception as e:
        logging.error(f"Error during prediction: {str(e)}")
        return jsonify({"error": str(e)}), 400

if __name__ == "__main__":
    logging.info("Starting Flask server...")
    app.run(debug=True)
