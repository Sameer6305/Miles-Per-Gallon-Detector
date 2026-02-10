# Streamlit app generated from MPG_DATA (1).ipynb
# Add streamlit widgets and visualization as needed
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt
import joblib as jb

st.title("MPG Data Analysis and Prediction")

# Load data
mpg_data = pd.read_csv(r"C:\Users\PRANAV KADAM\Desktop\SAMEER\SEM 6\Applied AI\auto-mpg.csv", na_values='?')
mpg_data["horsepower"] = pd.to_numeric(mpg_data["horsepower"], errors= 'coerce')
mpg_data = mpg_data.dropna()

X = mpg_data[['cylinders', 'displacement', 'horsepower', 'weight',
       'acceleration', 'model year', 'origin']]
y = (mpg_data['mpg'] > mpg_data['mpg'].median()).astype(int)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state=42)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)
mask = ~np.isnan(X_train_scaled).any(axis=1)
X_train_scaled = X_train_scaled[mask]
y_train = y_train.iloc[mask]

mpg_lr_model = LogisticRegression()
mpg_lr_model.fit(X_train_scaled, y_train)

mask = ~np.isnan(X_test_scaled).any(axis=1)
X_test_scaled = X_test_scaled[mask]
y_test = y_test.iloc[mask]
y_pred = mpg_lr_model.predict(X_test_scaled)

acc = accuracy_score(y_test, y_pred)

st.write(f"Logistic Regression Accuracy: {acc*100:.2f}%")
st.write("Classification Report:")
st.text(classification_report(y_test, y_pred))

conf_mat = confusion_matrix(y_test, y_pred)
st.write("Confusion Matrix:")
fig, ax = plt.subplots()
sns.heatmap(conf_mat, annot = True, xticklabels= ["Negative milage impact", "Positive milage impact"],
           yticklabels= ["Negative milage impact", "Positive milage impact"], cmap = 'plasma', ax=ax)
plt.title("Confusion Matrix")
plt.xlabel("Actual Output")
plt.ylabel("Predicted Output")
st.pyplot(fig)

st.header("Predict Mileage Impact")
cyl = st.number_input("Enter the number of cylinders (1-8):", min_value=1, max_value=8, value=4)
disp = st.number_input("Enter the displacement (30-600):", min_value=30.0, max_value=600.0, value=100.0)
hp = st.number_input("Enter the horsepower (20-300):", min_value=20.0, max_value=300.0, value=50.0)
wt = st.number_input("Enter the weight (1200-5500):", min_value=1200, max_value=5500, value=2000)
accel = st.number_input("Enter the acceleration (5-28 m/s):", min_value=5.0, max_value=28.0, value=10.0)
model_year = st.number_input("Enter the model year (60-90):", min_value=60, max_value=90, value=80)
org = st.selectbox("Enter the origin:", options=[1,2,3], format_func=lambda x: {1:'USA',2:'EUR',3:'JAP'}[x])

if st.button("Predict"):
    new_data = np.array([[cyl, disp, hp, wt, accel, model_year, org]])
    new_data_scaled = scaler.transform(new_data)
    predictions = mpg_lr_model.predict(new_data_scaled)
    if predictions[0] == 1:
        st.success("Positive mileage impact which contributes to less CO2 emission!")
    else:
        st.error("Negative mileage impact.")
