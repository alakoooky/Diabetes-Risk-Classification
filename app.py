import streamlit as st
import predictor

st.set_page_config(
    page_title="🩺Diabetes Prediction App",
    page_icon="🩺",
    layout="centered"
)

st.title("🩺Diabetes Prediction App")
st.write("Enter sample dataset features to view the model classification.")
st.caption("Educational demonstration only — not a medical diagnosis or healthcare decision tool.")

# new_data = {
#     "Pregnancies": 2,
#     "Glucose": 120,
#     "BloodPressure": 70,
#     "SkinThickness": 25,
#     "Insulin": 80,
#     "BMI": 28.5,
#     "DiabetesPedigreeFunction": 0.45,
#     "Age": 35
# }

st.subheader("Patient Details")

col1 , col2 = st.columns(2)

with col1:
    preg = st.number_input("Pregnancies", 0, 10, 2)
    glucose = st.number_input("Glucose", 0, 300, 80)
    bp = st.number_input("Blood ", 50, 300, 120)
    skin = st.number_input("SkinThickness", 0, 100, 25)

with col2:
    insulin = st.number_input("Insulin", 10, 200, 80)
    bmi = st.number_input("Body Mass Index", 1, 100, 18)
    dpf = st.number_input("Diabetes Pedigree Function", 0.0, 3.0, 0.45)
    age = st.number_input("Age", 0, 125, 20)

new_data = {
    "Pregnancies": preg,
    "Glucose": glucose,
    "BloodPressure": bp,
    "SkinThickness": skin,
    "Insulin": insulin,
    "BMI": bmi,
    "DiabetesPedigreeFunction": dpf,
    "Age": age
}
    

if st.button("Predict"):
    ans = predictor.predict(input_data=new_data)
    if ans == 1:
        st.error("⚠️ Model predicts: Diabetes")
    else:
        st.success("✅ Model predicts: No Diabetes")