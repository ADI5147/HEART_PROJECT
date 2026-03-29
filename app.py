from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

model = pickle.load(open('model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html', prediction=None)

@app.route('/predict', methods=['POST'])
def predict():
    features = [
        int(request.form['age']),
        int(request.form['sex']),
        int(request.form['cp']),
        int(request.form['trestbps']),
        int(request.form['chol']),
        int(request.form['fbs']),
        int(request.form['restecg']),
        int(request.form['thalach']),
        int(request.form['exang']),
        float(request.form['oldpeak']),
        int(request.form['slope']),
        int(request.form['ca']),
        int(request.form['thal']),
    ]

    data = np.array([features])
    data_scaled = scaler.transform(data)
    prediction = model.predict(data_scaled)[0]
    probability = model.predict_proba(data_scaled)[0]

    result = {
        'label': 'Has Heart Disease ⚠️' if prediction == 1 else 'No Heart Disease ✅',
        'color': '#e63946' if prediction == 1 else '#2d6a4f',
        'confidence': round(max(probability) * 100, 1)
    }

    return render_template('index.html', prediction=result)

if __name__ == '__main__':
    app.run(debug=True)