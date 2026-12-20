
import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

st.set_page_config(page_title="Student Performance Prediction", page_icon="🎓")

st.title("🎓 Student Performance Analytics")
st.markdown("""
### Machine Learning Based Student Performance Prediction
Analyze student academic data, explore trends, and predict final marks
using a Random Forest Regression model.
""")
st.divider()

# Load dataset
df = pd.read_csv("student_data.csv")

st.subheader("Student Dataset")
st.dataframe(df)
col1, col2, col3 = st.columns(3)

col1.metric("Total Students", len(df))
col2.metric("Average Final Marks", round(df["final_marks"].mean(), 2))
col3.metric("Average Attendance", round(df["attendance"].mean(), 2))

st.subheader("📊 Dataset Analysis")

st.write("Dataset Summary")
st.write(df.describe())

st.subheader("Study Hours vs Final Marks")
st.line_chart(df.set_index("study_hours")["final_marks"])

st.subheader("Attendance vs Final Marks")
st.scatter_chart(
    df,
    x="attendance",
    y="final_marks"
)

st.subheader("Previous Marks vs Final Marks")
st.scatter_chart(
    df,
    x="previous_marks",
    y="final_marks"
)


# Features and target
X = df[["study_hours", "attendance", "previous_marks"]]
y = df["final_marks"]

# Train model
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

model = RandomForestRegressor(random_state=42)
model.fit(X_train, y_train)

# Model evaluation
predictions = model.predict(X_test)

st.subheader("Model Performance")
st.write("Mean Absolute Error:", round(mean_absolute_error(y_test, predictions), 2))
st.write("R2 Score:", round(r2_score(y_test, predictions), 2))

# Prediction section
st.subheader("Predict Student Marks")

study_hours = st.slider("Study Hours", 1, 10, 5)
attendance = st.slider("Attendance (%)", 0, 100, 75)
previous_marks = st.slider("Previous Marks", 0, 100, 70)

if st.button("Predict Marks"):
    new_student = pd.DataFrame({
        "study_hours": [study_hours],
        "attendance": [attendance],
        "previous_marks": [previous_marks]
    })

    result = model.predict(new_student)
    st.success(f"Predicted Final Marks: {result[0]:.2f}")
