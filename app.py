import math

import joblib
import pandas as pd
from flask import Flask, render_template, request

app = Flask(__name__)

saved = joblib.load("model.pkl")
model, columns, options = saved["model"], saved["columns"], saved["options"]

# form field -> (label, type, minimum, maximum, example)
NUMERIC = {
    "Ram": ("RAM (GB)", int, 1, 128, 8),
    "Weight": ("Weight (kg)", float, 0.5, 6, 2.0),
    "Ppi": ("Screen sharpness (PPI)", float, 70, 400, 141.21),
    "HDD": ("HDD (GB)", int, 0, 4000, 0),
    "SSD": ("SSD (GB)", int, 0, 4000, 256),
}
YES_NO = {"TouchScreen": "Touchscreen", "Ips": "IPS display"}
CHOICES = {
    "Company": "Company",
    "TypeName": "Laptop type",
    "Cpu_brand": "Processor",
    "Gpu_brand": "Graphics (GPU)",
    "Os": "Operating system",
}


def read_form(form):
    """Check the submitted values and convert them to the right types."""
    row, errors = {}, []

    for name, (label, cast, low, high, _) in NUMERIC.items():
        try:
            value = cast(form.get(name, ""))
            if not low <= value <= high:
                raise ValueError
            row[name] = value
        except ValueError:
            kind = "a whole number" if cast is int else "a number"
            errors.append(f"{label} must be {kind} from {low} to {high}.")

    for name, label in YES_NO.items():
        if form.get(name) in ("0", "1"):
            row[name] = int(form[name])
        else:
            errors.append(f"Choose Yes or No for {label}.")

    for name, label in CHOICES.items():
        if form.get(name) in options[name]:
            row[name] = form[name]
        else:
            errors.append(f"Choose a value for {label}.")

    return row, errors


def predict_price(row):
    data = pd.get_dummies(pd.DataFrame([row]), columns=list(CHOICES))
    data = data.reindex(columns=columns, fill_value=0)  # match training columns
    log_price = float(model.predict(data)[0])
    return log_price, math.exp(log_price)  # Price in the dataset is ln(price)


@app.route("/", methods=["GET", "POST"])
def home():
    result, errors = None, []
    if request.method == "POST":
        row, errors = read_form(request.form)
        if not errors:
            result = predict_price(row)

    return render_template(
        "index.html", numeric=NUMERIC, yes_no=YES_NO, choices=CHOICES,
        options=options, values=request.form, result=result, errors=errors)


if __name__ == "__main__":
    app.run(debug=True)  # turn debug off before putting this online
