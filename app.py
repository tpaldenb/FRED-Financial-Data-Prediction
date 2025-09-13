# app.py
from flask import Flask, render_template, request, jsonify
import pandas as pd
from model import load_and_preprocess_data, evaluate_model

app = Flask(__name__)

# Global dataset
X, y = load_and_preprocess_data("merged.csv")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/upload", methods=["POST"])
def upload():
    global X, y
    if "file" not in request.files:
        return jsonify({"status": "error", "message": "No file uploaded."})

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"status": "error", "message": "No file selected."})

    try:
        file_path = "uploaded.csv"
        file.save(file_path)
        X, y = load_and_preprocess_data(file_path)
        return jsonify({
            "status": "success",
            "message": "File uploaded and processed successfully.",
            "columns": list(X.columns),
            "rows": len(X)
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})

@app.route("/train", methods=["POST"])
def train():
    global X, y
    model_name = request.form["model"]

    try:
        result = evaluate_model(X, y, model_name)
        return jsonify({
            "status": "success",
            "model": model_name,
            "RMSE": result["rmse"],
            "R2": result["r2"],
            "actual": result["actual"].tolist(),
            "predicted": result["predicted"].tolist()
        })
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})

if __name__ == "__main__":
    app.run(debug=True)
