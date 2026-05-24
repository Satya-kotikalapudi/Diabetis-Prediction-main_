import streamlit as st
import pickle
import numpy as np

# Load Model
model = pickle.load(open('diabetes_model.pkl', 'rb'))

# Page Configuration
st.set_page_config(
    page_title='Diabetes Prediction System',
    page_icon='🩺',
    layout='centered'
)

# Title
st.title('🩺 Diabetes Prediction System')

st.write('Enter patient details below to predict diabetes risk.')
# Input Fields
pregnancies = st.number_input('Pregnancies', min_value=0, max_value=20, step=1)

glucose = st.number_input('Glucose Level', min_value=0, max_value=300)

blood_pressure = st.number_input('Blood Pressure', min_value=0, max_value=200)

skin_thickness = st.number_input('Skin Thickness', min_value=0, max_value=100)

insulin = st.number_input('Insulin Level', min_value=0, max_value=900)

bmi = st.number_input('BMI', min_value=0.0, max_value=70.0)

diabetes_pedigree = st.number_input(
    'Diabetes Pedigree Function',
    min_value=0.0,
    max_value=3.0
)

age = st.number_input('Age', min_value=1, max_value=120)
# Predict Button
if st.button('Predict Diabetes'):

    input_data = np.array([
        [
            pregnancies,
            glucose,
            blood_pressure,
            skin_thickness,
            insulin,
            bmi,
            diabetes_pedigree,
            age
        ]
    ])
    prediction = model.predict(input_data)
    if prediction[0] == 1:
        st.error('⚠️ Person is likely Diabetic')
    else:
        st.success('✅ Person is Not Diabetic')