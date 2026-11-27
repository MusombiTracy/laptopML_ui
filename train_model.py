"""Train the model from the notebook and save it for the Flask app.
Run once (and again whenever the data changes): python train_model.py
"""
import joblib
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

CATEGORICAL = ["Company", "TypeName", "Cpu_brand", "Gpu_brand", "Os"]

df = pd.read_csv("laptop_data_cleaned.csv")
x = df.drop(columns=["Price"])
y = df["Price"]

# Values shown in the form's dropdown lists, taken from the data itself
options = {col: sorted(df[col].unique().tolist()) for col in CATEGORICAL}

x = pd.get_dummies(x, columns=CATEGORICAL)
x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.30, random_state=42)

model = LinearRegression()
model.fit(x_train, y_train)
print("Test R2:", r2_score(y_test, model.predict(x_test)))

joblib.dump({"model": model, "columns": x.columns.tolist(), "options": options},
            "model.pkl")
print("Saved model.pkl")
