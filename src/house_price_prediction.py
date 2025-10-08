import pandas as pd 
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error

# LOAD DATASET
data = pd.read_csv("data\sample_dataset.csv")

# EXPLORE DATA 
print("First 5 rows:\n", data.head())
print("\nDataset Info\n", data.info())
print("\nSummary statistics:\n", data.describe())

"""EXPLORATORY DATA ANALYTICS"""
# DISTRIBUTION OF PRICE 
sns.histplot(data['Price'], kde=True , color = 'blue')
plt.title("Price distribution")
plt.xlabel("Price")
plt.ylabel("Frequency")
plt.show()

# CORRELATION HEATMAP 
plt.figure(figsize=(8,6))
sns.heatmap(data.select_dtypes(include=['number']).corr(), annot=True, cmap='coolwarm')
plt.title("Feature Correlation")
plt.show()

# SCATTER PLOT SIZE VS PRICE 
plt.scatter(data['Size'], data['Price'], color='green')
plt.xlabel('Size(sqft)')
plt.ylabel('Price')
plt.title('Size vs Price')
plt.show()

"""DATA PRE-PROCESSING"""
data = data.dropna() #Handle missing values 

# SELECT FEATURES AND TARGETS
X = data[['Size', 'Bedrooms','Bathrooms']] # FEATURES 
y = data['Price'] # TARGETS

# SPLIT DATA INTO TRAINING AND TESTING SETS 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

"""TRAIN LINEAR REGRESSION MODEL """
model = LinearRegression()
model.fit(X_train, y_train)

"""MAKE PREDICTIONS"""
y_pred = model.predict(X_test)

"""EVALUATE MODEL"""
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = np.sqrt(mse)

print("\nModel Evaluation:")
print(f"Mean Absolute Error (MAE):{mae}")
print(f"Mean Squared Error (MSE):{mse}")
print(f"Root Mean Squared Error (RMSE):{rmse}")

"""VISUALIZE PREDICTIONS"""
plt.scatter(y_test, y_pred, color = 'red')
plt.xlabel('Actual Prices')
plt.ylabel('Predicted Prices')
plt.title('Actual vs Predicted Prices')
plt.show()


import joblib

# Save the trained model
joblib.dump(model, r"D:\CS Projects\house_price_prediction\models\trained_model.pkl")
print("Model saved successfully!")


