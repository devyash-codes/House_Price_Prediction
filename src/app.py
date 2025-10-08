import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import joblib

from sklearn.preprocessing import LabelEncoder

# ----------------------------
# Load Data and Model
# ----------------------------
data = pd.read_csv(r"D:\CS Projects\house_price_prediction\data\sample_dataset.csv")
model = joblib.load(r"D:\CS Projects\house_price_prediction\models\trained_model.pkl")

# Encode City column (same as in training)
le = LabelEncoder()
data['Cities'] = le.fit_transform(data['Cities'])

st.set_page_config(page_title="House Price Prediction Dashboard", layout="wide")

# ----------------------------
# Sidebar Menu
# ----------------------------
st.sidebar.title("🏠 House Price Predictor")
menu = st.sidebar.radio("Navigation", ["Dataset Overview", "Visualizations", "Price Prediction"])

# ----------------------------
# Page 1: Dataset Overview
# ----------------------------
if menu == "Dataset Overview":
    st.title("📊 Dataset Overview")
    st.write("This dataset contains information about house features and their prices.")

    st.write("### Preview of Data")
    st.dataframe(data.head())

    st.write("### Summary Statistics")
    st.write(data.describe())

# ----------------------------
# Page 2: Visualizations
# ----------------------------
elif menu == "Visualizations":
    st.title("📈 Data Visualizations")

    st.write("### Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.heatmap(data.select_dtypes(include=['number']).corr(), annot=True, cmap="coolwarm", ax=ax)
    st.pyplot(fig)

    st.write("### Size vs Price")
    fig, ax = plt.subplots()
    sns.scatterplot(data=data, x="Size", y="Price", hue="Cities", palette="viridis", ax=ax)
    st.pyplot(fig)

    st.write("### Bedrooms vs Price")
    fig, ax = plt.subplots()
    sns.boxplot(data=data, x="Bedrooms", y="Price", ax=ax)
    st.pyplot(fig)

# ----------------------------
# Page 3: Price Prediction
# ----------------------------
elif menu == "Price Prediction":
    st.title("🧮 Predict House Price")

    st.write("Enter the details of the house below:")

    col1, col2, col3 = st.columns(3)

    with col1:
        size = st.number_input("Size (in sqft)", min_value=500, max_value=10000, value=2000, step=100)
        bedrooms = st.number_input("Bedrooms", min_value=1, max_value=10, value=3, step=1)
        bathrooms = st.number_input("Bathrooms", min_value=1, max_value=5, value=2, step=1)

    with col2:
        age = st.number_input("Age of the House (years)", min_value=0, max_value=50, value=5, step=1)
        garage = st.number_input("Garage Size (No. of Cars)", min_value=0, max_value=5, value=1, step=1)
        location_rating = st.slider("Location Rating (1-10)", 1, 10, 7)

    with col3:
        city = st.selectbox("Select City", options=sorted(data['Cities'].unique()))

    # Prepare input
    input_data = pd.DataFrame({
        "Size": [size],
        "Bedrooms": [bedrooms],
        "Bathrooms": [bathrooms]
    })

    # Make prediction
    prediction = model.predict(input_data)
    st.success(f"🏡 Estimated House Price: ${prediction[0]:,.2f}")
