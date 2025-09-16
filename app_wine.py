# app_wine.py

import streamlit as st
import numpy as np
import pandas as pd
import joblib

# Load the trained model and metadata
pipeline = joblib.load('wine_pipeline.pkl')
feature_names = joblib.load('wine_feature_names.pkl')
target_names = joblib.load('wine_target_names.pkl')

# --- Streamlit App ---

st.set_page_config(page_title="Wine Class Predictor", page_icon="")

st.title("Wine Class Predictor")
st.write("""
This app predicts the class of wine based on 13 chemical features. 
The underlying model is a `Random Forest` classifier within a `Pipeline` that includes feature scaling and PCA, tuned with `GridSearchCV`.
""")

# User input in the sidebar
st.sidebar.header("Input Wine Features")
st.sidebar.write("Use the sliders to input the chemical properties of the wine.")

# Create a dictionary to hold user inputs
user_inputs = {}
for feature in feature_names:
    # Use a reasonable range for sliders based on common wine data knowledge
    # In a real-world scenario, you might use min/max from the training data
    user_inputs[feature] = st.sidebar.slider(
        label=feature.replace('_', ' ').capitalize(),
        min_value=0.0,
        max_value=20.0 if 'alcohol' in feature else 1800.0 if 'proline' in feature else 5.0,
        value=13.0 if 'alcohol' in feature else 1.0, # Default example values
        step=0.1
    )

# Create a button to trigger prediction
if st.sidebar.button("Predict Wine Class"):
    # Convert user inputs into a NumPy array in the correct order
    input_data = np.array([user_inputs[f] for f in feature_names]).reshape(1, -1)
    
    # Make prediction
    prediction_index = pipeline.predict(input_data)[0]
    prediction_name = target_names[prediction_index]
    prediction_proba = pipeline.predict_proba(input_data)

    st.subheader("Prediction Result")
    st.success(f"The predicted wine class is: **{prediction_name.upper()}**")

    st.subheader("Prediction Probabilities")
    st.write("The model assigns the following probabilities to each wine class:")
    
    # Display probabilities in a dataframe and a chart
    proba_df = pd.DataFrame(prediction_proba, columns=target_names, index=["Probability"])
    st.dataframe(proba_df.style.format("{:.2%}"))
    st.bar_chart(proba_df.T)

st.write("---")
st.info("To use the app, adjust the sliders in the sidebar and click the 'Predict' button.")