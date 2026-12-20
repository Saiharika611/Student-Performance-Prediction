
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score

st.set_page_config(page_title="Student Performance Prediction", page_icon="🎓")

st.title("🎓 Student Performance Prediction")
st.write("Analyze student performance using Machine Learning.")

# Generate sample dataset for demonstration
np.random.seed(42)
data = pd.DataFrame({
    "study_hours": np.random.uniform(1, 10, 200),
    "attendance": np.random.uniform(50, 100, 200),
    "previous_marks": np.random.uniform(30, 95, 200)
})

data["final_marks"] = (
    data["study_hours"] * 3 +
    data["attendance"] * 0.25 +
    data["previous_marks"] * 0.5 +
    np.random.normal(0, 5, 200)
).clip(0, 100)

X = data[["study_hours", "attendance", "previous_marks"]]
y = data["final_marks"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(random_state=42)
model.fit(X_train, y_train)

predictions = model.predict(X_test)

st.subheader("Model Performance")
st.write("Mean Absolute Error:", round(mean_absolute_error(y_test, predictions), 2))
st.write("R² Score:", round(r2_score(y_test, predictions), 2))

st.subheader("Predict Student Performance")

study = st.slider("Study Hours", 1.0, 10.0, 5.0)
attendance = st.slider("Attendance (%)", 50.0, 100.0, 80.0)
previous = st.slider("Previous Marks", 30.0, 95.0, 70.0)

if st.button("Predict"):
    result = model.predict(pd.DataFrame([{
        "study_hours": study,
        "attendance": attendance,
        "previous_marks": previous
    }]))
    st.success(f"Estimated marks: {result[0]:.2f}")
    
st.subheader("Sample Dataset")
st.dataframe(data.head(10))
