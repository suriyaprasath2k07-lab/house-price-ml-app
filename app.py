import streamlit as st
import pandas as pd
import joblib

model = joblib.load("model.pkl")
st.title("House Price Prediction")

inc = st.slider("Median income (x $10,000)", 0.5, 15.0, 3.5)
age = st.slider("House age", 1, 52, 25)
rooms = st.slider("Average rooms", 1.0, 10.0, 5.0)
lat = st.slider("Latitude", 32.5, 42.0, 34.0)
lon = st.slider("Longitude", -124.3, -114.3, -118.0)

X = pd.DataFrame([[inc, age, rooms, lat, lon]],
    columns=["MedInc","HouseAge","AveRooms","Latitude","Longitude"])

price = model.predict(X)[0] * 100000
st.success(f"Predicted price: ${price:,.0f}")
