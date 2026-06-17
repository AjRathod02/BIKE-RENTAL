"""Flask API for bike rental demand prediction."""

from flask import Flask, jsonify, request

from predict import predict_demand

app = Flask(__name__)

REQUIRED_FIELDS = [
    "yr", "mnth", "hr", "holiday", "weekday", "workingday",
    "temp", "atemp", "hum", "windspeed", "season", "weathersit",
]


@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "service": "bike-rental-predictor"})


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)
    if not data:
        return jsonify({"error": "JSON body required"}), 400

    missing = [f for f in REQUIRED_FIELDS if f not in data]
    if missing:
        return jsonify({"error": f"Missing fields: {missing}"}), 400

    try:
        result = predict_demand(data)
        return jsonify(result)
    except FileNotFoundError:
        return jsonify({
            "error": "Model not found. Run the notebook deployment cell first."
        }), 503
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    print("Starting Bike Rental Predictor API on http://localhost:5000")
    print("POST /predict with JSON body")
    app.run(host="0.0.0.0", port=5000, debug=True)
