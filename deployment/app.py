"""Flask API — Bike Rental Demand Prediction.

NOTE: This is NOT the Streamlit app. For Streamlit use:
  streamlit run streamlit_app.py
or on Streamlit Cloud set main file to: streamlit_app.py
"""

from flask import Flask, jsonify, request
from predict import predict_demand

app = Flask(__name__)

FIELDS = ["yr", "mnth", "hr", "holiday", "weekday", "workingday",
          "temp", "atemp", "hum", "windspeed", "season", "weathersit"]


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "Send JSON body"}), 400

    missing = [f for f in FIELDS if f not in data]
    if missing:
        return jsonify({"error": f"Missing: {missing}"}), 400

    try:
        return jsonify(predict_demand(data))
    except FileNotFoundError:
        return jsonify({"error": "Run notebook Task 7 first to save model"}), 503
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    print("API running at http://localhost:5000")
    app.run(host="0.0.0.0", port=5000)
