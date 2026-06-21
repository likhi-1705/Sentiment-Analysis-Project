
from fastapi import FastAPI
import joblib

app = FastAPI()

model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

@app.get("/")
def home():
    return {"message":"Sentiment Analysis API Running"}

@app.get("/predict")
def predict(text:str):

    text_vector = vectorizer.transform([text])

    prediction = model.predict(text_vector)[0]

    sentiment = "Positive" if prediction == 1 else "Negative"

    return {
        "text": text,
        "sentiment": sentiment
    }
