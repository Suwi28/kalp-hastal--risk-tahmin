import platform
platform.machine = lambda: 'AMD64'
from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd

app = Flask(__name__)
CORS(app)

model = joblib.load("heart_disease_pipeline.pkl")

FEATURE_ORDER = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal"
]

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"}), 200

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True)
        missing = [col for col in FEATURE_ORDER if col not in data]
        if missing:
            return jsonify({"hata": f"Eksik alanlar: {missing}"}), 400

        row = {col: float(data[col]) for col in FEATURE_ORDER}
        df = pd.DataFrame([row], columns=FEATURE_ORDER)

        pred = int(model.predict(df)[0])
        proba = float(model.predict_proba(df)[0][1])

        return jsonify({
            "risk": pred,
            "olasilik": round(proba * 100, 1),
            "mesaj": "Yüksek risk saptandı; uzman hekime başvurunuz." if pred == 1 else "Düşük risk saptandı."
        }), 200
    except Exception as e:
        return jsonify({"hata": str(e)}), 400

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)