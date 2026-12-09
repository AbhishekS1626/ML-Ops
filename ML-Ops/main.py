from flask import Flask, request, jsonify, send_file
import pickle

app = Flask(__name__)
model = pickle.load(open("model.pkl", "rb"))

@app.route("/")
def home():
    return send_file("web.html")

@app.route("/style.css")
def css():
    return send_file("style.css")

@app.route("/predict", methods=["POST"])
def predict():
    d = request.get_json()
    row = [d["area"], d["bedrooms"], d["bathrooms"], d["age"], d["distance"]]
    price = model.predict([row])[0]
    return jsonify({"price": round(float(price), 1)})

app.run(debug=True)