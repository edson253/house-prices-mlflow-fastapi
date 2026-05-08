
from fastapi import FastAPI
import joblib
import pandas as pd

app = FastAPI()

model = joblib.load("house_price_model.pkl")

@app.get("/")
def home():
    return {"message": "API funcionando"}

@app.post("/predict")
def predict(data: dict):

    input_data = pd.DataFrame([data])

    prediction = model.predict(input_data)

    return {
        "predicted_price": float(prediction[0])
    }
