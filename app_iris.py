
# app_iris.py

import streamlit as st
import numpy as np
import pandas as pd
import joblib

# Load the trained pipeline and target names
pipeline = joblib.load('iris_pipeline.pkl')
target_names = joblib.load('iris_target_names.pkl')

# --- Streamlit App ---

st.set_page_config(page_title="Iris Species Predictor", page_icon="")

st.title("Iris Flower Species Predictor")
st.write("""
Enter the sepal and petal measurements to predict the species of an Iris flower.
This app uses a Logistic Regression model trained on the classic Iris dataset.
""")

# User input features via sliders in the sidebar
st.sidebar.header("Input Features")

sepal_length = st.sidebar.slider("Sepal Length (cm)", 4.0, 8.0, 5.4)
sepal_width = st.sidebar.slider("Sepal Width (cm)", 2.0, 4.5, 3.4)
petal_length = st.sidebar.slider("Petal Length (cm)", 1.0, 7.0, 1.3)
petal_width = st.sidebar.slider("Petal Width (cm)", 0.1, 2.5, 0.2)

# Create a button to trigger prediction
if st.sidebar.button("Predict"):
    # Prepare the input for the model
    input_data = np.array([[sepal_length, sepal_width, petal_length, petal_width]])
    
    # Make prediction and get probabilities
    prediction_index = pipeline.predict(input_data)[0]
    prediction_name = target_names[prediction_index]
    prediction_proba = pipeline.predict_proba(input_data)

    st.subheader("Prediction Result")
    st.write(f"The predicted species is: **{prediction_name.capitalize()}**")
    
    st.subheader("Prediction Probabilities")
    st.write("The model is confident about its prediction with the following probabilities:")
    
    # Create a DataFrame for the probabilities for better display
    proba_df = pd.DataFrame(prediction_proba, columns=target_names, index=["Probability"])
    st.dataframe(proba_df.style.format("{:.2%}"))

    # Display probabilities in a bar chart
    st.bar_chart(proba_df.T)

st.write("---")
