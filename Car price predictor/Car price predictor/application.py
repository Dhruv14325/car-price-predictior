from flask import Flask, render_template, request , jsonify
from groq import Groq
import json
import pandas as pd
import pickle
from collections import deque
from datetime import datetime
import sqlite3







model = pickle.load(open("linearRegressionModell.pkl", "rb"))
app = Flask(__name__)

client = Groq(api_key=  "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")

car = pd.read_csv("Cleaned Car.csv")

company_model_dict = (
    car.groupby('company')['name']
    .apply(lambda x: sorted(x.unique()))
    .to_dict()
)

@app.route("/")
def index():
    companies = sorted(car["company"].unique())
    car_models = sorted(car["name"].unique())
    year = sorted(car["year"].unique(), reverse=True)
    fuel_type = sorted(car["fuel_type"].unique())

    return render_template(
        "index.html",
        companies=sorted(car["company"].unique()),
        car_models=sorted(car["name"].unique()),
        year=sorted(car["year"].unique(), reverse=True),
        fuel_type=sorted(car["fuel_type"].unique()),
        company_model_dict=json.dumps(company_model_dict),
        prediction_text=None,
        similar_cars=[]
    )
@app.route("/predict", methods=["POST"])
def predict():

    company = request.form.get("company")
    car_model = request.form.get("car_model")
    year = int(request.form.get("year"))
    fuel_type = request.form.get("fuel_type")
    km_driven = int(request.form.get("kms_driven"))

    input_data = pd.DataFrame(
        [[car_model, company, year, km_driven, fuel_type]],
        columns=["name", "company", "year", "kms_driven", "fuel_type"]
    )

    predicted_price = model.predict(input_data)[0]

    # ✅ ONLY NUMBER
    prediction = round(predicted_price / 100000, 2)

    entry = {
        "company": company,
        "model": car_model,
        "year": year,
        "kms": km_driven,
        "fuel": fuel_type,
        "price": prediction,

    }







    # ================= SIMILAR CARS =================

    temp_car = car.copy()

    temp_car["price_diff"] = (temp_car["Price"] - predicted_price).abs()
    similar_cars = temp_car.sort_values("price_diff").head(5)

    similar_cars_list = []

    for i in range(len(similar_cars)):
        similar_cars_list.append({
            "name": similar_cars.iloc[i]["name"],
            "company": similar_cars.iloc[i]["company"],
            "price": round(similar_cars.iloc[i]["Price"] / 100000, 2)
        })

    return render_template(
        "index.html",
        companies=sorted(car["company"].unique()),
        car_models=sorted(car["name"].unique()),
        year=sorted(car["year"].unique(), reverse=True),
        fuel_type=sorted(car["fuel_type"].unique()),
        company_model_dict=json.dumps(company_model_dict),
        prediction_text=prediction,
        similar_cars=similar_cars_list
    )

@app.route("/chat", methods=["POST"])
def chat():

    try:

        user_message = request.json["message"]

        completion = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {
                    "role": "system",
                    "content": """
                    You are a helpful AI car assistant.

                    Format every response in clean HTML.

                    Use:
                    - <h3> for headings
                    - <ul><li> for lists
                    - <b> for important points
                    - short paragraphs
                    - proper spacing

                    Keep responses neat and user friendly.
                    """
                },
                {
                    "role": "user",
                    "content": user_message
                }
            ]
        )

        reply = completion.choices[0].message.content

        return jsonify({
            "reply": reply
        })

    except Exception as e:

        return jsonify({
            "reply": str(e)
        })

@app.route("/similar_cars", methods=["POST"])
def similar_cars():

    data = request.get_json()

    company = data["company"]
    price = float(data["price"]) * 100000  # convert L → actual
    fuel_type = data["fuel_type"]

    # filter dataset
    filtered = car[
        (car["company"] == company) &
        (car["fuel_type"] == fuel_type)
    ]

    # calculate difference from input price
    filtered = filtered.copy()
    filtered["price_diff"] = (filtered["Price"] - price).abs()

    # get closest cars
    similar = filtered.sort_values("price_diff").head(5)

    result = []

    for i in range(len(similar)):

        result.append({
            "name": similar.iloc[i]["name"],
            "company": similar.iloc[i]["company"],
            "price": round(similar.iloc[i]["Price"] / 100000, 2),
            "fuel_type": similar.iloc[i]["fuel_type"]
        })

    return jsonify(result)




@app.route('/compare', methods=['POST'])
def compare():

    cars = request.get_json()

    results = []

    for car_data in cars:

        input_df = pd.DataFrame(
            [[
                car_data['car_model'],
                car_data['company'],
                int(car_data['year']),
                int(car_data['kms_driven']),
                car_data['fuel_type']
            ]],

            columns=[
                "name",
                "company",
                "year",
                "kms_driven",
                "fuel_type"
            ]
        )

        prediction = model.predict(input_df)[0]

        results.append({

            "company": car_data['company'],
            "car_model": car_data['car_model'],
            "year": car_data['year'],
            "kms_driven": car_data['kms_driven'],
            "fuel_type": car_data['fuel_type'],
            "predicted_price":
                round(prediction / 100000, 2)

        })

    return jsonify(results)









if __name__ == "__main__":
    app.run(debug=True)