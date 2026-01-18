import requests
import json

url = "http://127.0.0.1:8000/predict"

data = {
    "features": [
        406, -1.3598, -0.0727, -2.5363, 1.3781, -0.3383, 0.4624, 0.2396, 0.0987,
        0.3638, 0.0908, -0.5516, -0.6178, -0.9913, -0.3112, 1.4681, -0.4704,
        0.2079, 0.0257, 0.4039, 0.2514, -0.0183, 0.2778, -0.1105, 0.0669,
        0.1285, -0.1891, 0.1335, -0.0210, 149.62
    ]
}

try:
    response = requests.post(url, json=data)
    print("Status Code:", response.status_code)
    print("Response:", response.json())
except Exception as e:
    print("Error:", e)
