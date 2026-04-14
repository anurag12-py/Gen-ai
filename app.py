from flask import Flask, request, jsonify
import pickle
import random
import numpy as np
import requests
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

model = pickle.load(open("model.pkl", "rb"))

# 🔑 Replace with your OpenRouteService API key
API_KEY = "YOUR_API_KEY"

# 🌍 Convert place name → coordinates
def get_coordinates(place):
    url = f"https://api.openrouteservice.org/geocode/search?api_key={API_KEY}&text={place}"
    res = requests.get(url).json()

    if len(res['features']) == 0:
        return None

    coords = res['features'][0]['geometry']['coordinates']
    return coords  # [lng, lat]


# 🧠 Generate explanation
def generate_explanation(route):
    return f"{route['name']} selected due to {route['traffic']} traffic, {route['signals']} signals and {route['distance']} km distance."


@app.route('/')
def home():
    return "Backend running 🚀"


@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()

        source = data.get('source')
        destination = data.get('destination')

        # 📍 Get coordinates
        start = get_coordinates(source)
        end = get_coordinates(destination)

        if not start or not end:
            return jsonify({"error": "Invalid location"}), 400

        routes = []

        # 🚦 Generate multiple routes
        for i in range(3):
            distance = random.randint(5, 20)
            signals = random.randint(1, 10)

            traffic = model.predict(np.array([[distance, signals]]))[0]

            routes.append({
                "name": f"Route {chr(65+i)}",
                "distance": distance,
                "signals": signals,
                "traffic": traffic
            })

        # 🏆 Select best route
        best = min(routes, key=lambda x: x["distance"])

        explanation = generate_explanation(best)

        return jsonify({
            "routes": routes,
            "best": best,
            "explanation": explanation,
            "start": start,
            "end": end
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == '__main__':
    app.run(debug=True)