from flask import Flask, render_template, request, jsonify
import numpy as np
import joblib

# Initialize Flask
app = Flask(__name__)

# Load trained model
model = joblib.load("animal_model.pkl")

# Label mapping (adjust based on your classes)
label_mapping = {
    0: 'Cat',
    1: 'Dog',
    2: 'Elephant',
    3: 'Horse'
}

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        # Get form data
        weight = float(request.form['weight'])
        height = float(request.form['height'])
        tail_length = float(request.form['tail_length'])
        ear_size = float(request.form['ear_size'])
        fur_density = float(request.form['fur_density'])
        bark_pitch = float(request.form['bark_pitch'])

        # Make prediction
        sample = np.array([[weight, height, tail_length, ear_size, fur_density, bark_pitch]])
        pred_label = model.predict(sample)[0]
        pred_animal = label_mapping.get(pred_label, "Unknown Animal")

        return jsonify({'prediction_text': f'This animal is most likely a {pred_animal} 🐾'})
    
    except Exception as e:
        return jsonify({'error': str(e)})

if __name__ == '__main__':
    app.run(debug=True)
