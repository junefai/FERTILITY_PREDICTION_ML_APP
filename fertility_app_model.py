
import joblib
import pandas as pd
import numpy as np
import streamlit as st
from pathlib import Path
model = joblib.load(Path(__file__).parent / "fertility_model(1).pkl")
st.title("Fertility Prediction Application")

st.write("""
This application uses a trained XGBoost machine learning model
to predict fertility-related classifications based on user inputs.
""")
age = st.number_input("Age", min_value=18, max_value=100, value=20)

sitting_hours = st.number_input(
    "Sitting Hours",
    min_value=0,
    max_value=24,
    value=6
)
season = st.selectbox(
    "Season",
    ["fall", "spring", "summer", "winter"]
)

childhood_diseases = st.selectbox(
    "Childhood Diseases",
    ["no", "yes"]
)

accident = st.selectbox(
    "Accident",
    ["no", "yes"]
)

surgery = st.selectbox(
    "Surgery",
    ["no", "yes"]
)

high_fever = st.selectbox(
    "High Fever",
    ["no", "less than 3 months ago", "more than 3 months ago"]
)

alcohol_frequency = st.selectbox(
    "Alcohol Frequency",
    [
        "every day",
        "hardly ever or never",
        "once a week",
        "several times a day",
        "several times a week"
    ]
)

smoking = st.selectbox(
    "Smoking",
    ["daily", "never", "occasional"]
)
features = {
    "Age": age,
    "Sitting_Hours": sitting_hours,

    "Season_fall": int(season == "fall"),
    "Season_spring": int(season == "spring"),
    "Season_summer": int(season == "summer"),
    "Season_winter": int(season == "winter"),

    "Childhood_Diseases_no": int(childhood_diseases == "no"),
    "Childhood_Diseases_yes": int(childhood_diseases == "yes"),

    "Accident_no": int(accident == "no"),
    "Accident_yes": int(accident == "yes"),

    "Surgery_no": int(surgery == "no"),
    "Surgery_yes": int(surgery == "yes"),

    "High_Fever_less than 3 months ago": int(high_fever == "less than 3 months ago"),
    "High_Fever_more than 3 months ago": int(high_fever == "more than 3 months ago"),
    "High_Fever_no": int(high_fever == "no"),

    "Alcohol_Frequency_every day": int(alcohol_frequency == "every day"),
    "Alcohol_Frequency_hardly ever or never": int(alcohol_frequency == "hardly ever or never"),
    "Alcohol_Frequency_once a week": int(alcohol_frequency == "once a week"),
    "Alcohol_Frequency_several times a day": int(alcohol_frequency == "several times a day"),
    "Alcohol_Frequency_several times a week": int(alcohol_frequency == "several times a week"),

    "Smoking_daily": int(smoking == "daily"),
    "Smoking_never": int(smoking == "never"),
    "Smoking_occasional": int(smoking == "occasional")
}
feature_order = ["Age", "Sitting_Hours", "Season_fall", "Season_spring", "Season_summer", "Season_winter", "Childhood_Diseases_no", "Childhood_Diseases_yes", 
                 "Accident_no", "Accident_yes", "Surgery_no", "Surgery_yes", "High_Fever_less than 3 months ago", "High_Fever_more than 3 months ago", "High_Fever_no", 
                 "Alcohol_Frequency_every day", "Alcohol_Frequency_hardly ever or never", "Alcohol_Frequency_once a week", "Alcohol_Frequency_several times a day", "Alcohol_Frequency_several times a week",
                 "Smoking_daily", "Smoking_never", "Smoking_occasional"]

input_data = np.array([[features[col] for col in feature_order]])
if st.button("Predict Fertility"):
    prediction = model.predict(input_data)
    if prediction[0] == 0:
        st.success("Prediction: Normal")
    else:
        st.warning("Prediction: Altered")
    