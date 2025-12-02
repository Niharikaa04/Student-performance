# app.py

from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("scaler.pkl", "rb") as f:
    scaler = pickle.load(f)


@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    error_msg = None
    level = None  # low / medium / high

    if request.method == "POST":
        try:
            hours = float(request.form.get("hours"))
            attendance = float(request.form.get("attendance"))
            previous = float(request.form.get("previous"))

            # Basic validation
            if not (0 <= hours <= 4):
                raise ValueError("Hours studied must be between 0 and 4.")
            if not (0 <= attendance <= 100):
                raise ValueError("Attendance must be between 0 and 100.")
            if not (0 <= previous <= 20):
                raise ValueError("Previous score (G2) must be between 0 and 20.")

            data = np.array([[hours, attendance, previous]])
            data_scaled = scaler.transform(data)
            predicted = model.predict(data_scaled)[0]
            prediction = round(predicted, 2)

            # Classify performance
            if prediction < 10:
                level = "low"
            elif prediction < 15:
                level = "medium"
            else:
                level = "high"

        except Exception as e:
            error_msg = str(e)
            print("Prediction error:", e)

    return render_template(
        "index.html",
        prediction=prediction,
        error_msg=error_msg,
        level=level,
    )


if __name__ == "__main__":
    app.run(debug=True)
