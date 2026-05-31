from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# 1. Load the pre-trained ML model when the server starts
# Make sure 'diabetes_model.pkl' is in the same directory as app.py
try:
    model = joblib.load('diabetes_model.pkl')
    print("Model loaded successfully!")
except Exception as e:
    print(f"Error loading model: {e}")
    model = None

@app.route('/', methods=['GET', 'POST'])
def index():
    if request.method == 'POST':
        try:
            # 2. Extract data from the form inputs
            
            pregnancies = int(request.form.get('Pregnancies', 0))
            glucose = int(request.form.get('Glucose', 0))
            blood_pressure = int(request.form.get('BloodPressure', 0))
            skin_thickness = int(request.form.get('SkinThickness', 0))
            insulin = int(request.form.get('Insulin', 0))
            bmi = float(request.form.get('BMI', 0.0))
            diabetes_pedigree = float(request.form.get('DiabetesPedigreeFunction', 0.0))
            age = int(request.form.get('Age', 0))
            
            # 3. Format inputs into a 2D array matching the training feature shape
            # (1 row, 8 features)
            features = np.array([[
                pregnancies, glucose, blood_pressure, skin_thickness, 
                insulin, bmi, diabetes_pedigree, age
            ]])
            
            # 4. Make a prediction if the model loaded correctly
            if model:
                # model.predict returns an array, e.g., [1] or [0]
                prediction_code = model.predict(features)[0]
                
                # Convert the numerical outcome into a user-friendly string
                prediction_text = "Diabetic" if prediction_code == 1 else "Non-Diabetic"
            else:
                prediction_text = "Model not available. Check server logs."

            # Save raw input values to send back to the UI (optional)
            input_data = {
                'Pregnancies': pregnancies, 'Glucose': glucose, 'BloodPressure': blood_pressure,
                'SkinThickness': skin_thickness, 'Insulin': insulin, 'BMI': bmi,
                'DiabetesPedigreeFunction': diabetes_pedigree, 'Age': age
            }
            
            return render_template('index.html', result=input_data,prediction=prediction_text,submitted=True)
            
        except ValueError:
            return render_template('index.html', error="Invalid data types entered. Please ensure numbers are typed correctly.")

    return render_template('index.html',submitted=False)

if __name__ == '__main__':
    app.run(debug=True)