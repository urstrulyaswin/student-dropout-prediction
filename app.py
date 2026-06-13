import streamlit as st
import pandas as pd
import joblib

# Load model and scaler
model = joblib.load("dropout_model.pkl")
scaler = joblib.load("scaler.pkl")

st.set_page_config(page_title="Student Dropout Prediction", page_icon="🎓")

st.title("🎓 Student Dropout Prediction System")
st.markdown("Enter key student details to estimate dropout risk.")

col1, col2 = st.columns(2)

with col1:
    age = st.number_input("Age at Enrollment", min_value=15, max_value=80, value=18)

    gender_text = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    scholarship_text = st.selectbox(
        "Scholarship Holder",
        ["No", "Yes"]
    )

    debtor_text = st.selectbox(
        "Debtor",
        ["No", "Yes"]
    )

    tuition_text = st.selectbox(
        "Tuition Fees Up To Date",
        ["No", "Yes"]
    )

with col2:
    previous_qualification = st.number_input(
        "Previous Qualification",
        min_value=1,
        value=1
    )

    first_approved = st.number_input(
        "1st Sem Approved Subjects",
        min_value=0,
        value=6
    )

    first_grade = st.number_input(
        "1st Sem Grade",
        min_value=0.0,
        value=10.0
    )

    second_approved = st.number_input(
        "2nd Sem Approved Subjects",
        min_value=0,
        value=6
    )

    second_grade = st.number_input(
        "2nd Sem Grade",
        min_value=0.0,
        value=10.0
    )

# Convert UI values
gender = 1 if gender_text == "Male" else 0
scholarship = 1 if scholarship_text == "Yes" else 0
debtor = 1 if debtor_text == "Yes" else 0
tuition = 1 if tuition_text == "Yes" else 0

if st.button("Predict Dropout Risk"):

    data = pd.DataFrame([[
        1,      # Marital status
        1,      # Application mode
        1,      # Application order
        2,      # Course
        1,      # Daytime attendance
        previous_qualification,
        1,      # Nationality
        13,     # Mother qualification
        10,     # Father qualification
        6,      # Mother occupation
        6,      # Father occupation
        0,      # Displaced
        0,      # Educational special needs
        debtor,
        tuition,
        gender,
        scholarship,
        age,
        0,      # International

        0,      # 1st credited
        first_approved + 2,
        first_approved + 2,
        first_approved,
        first_grade,
        0,

        0,      # 2nd credited
        second_approved + 2,
        second_approved + 2,
        second_approved,
        second_grade,
        0,

        10.8,   # Unemployment
        1.4,    # Inflation
        1.74    # GDP
    ]], columns=[
        'Marital status',
        'Application mode',
        'Application order',
        'Course',
        'Daytime/evening attendance',
        'Previous qualification',
        'Nacionality',
        "Mother's qualification",
        "Father's qualification",
        "Mother's occupation",
        "Father's occupation",
        'Displaced',
        'Educational special needs',
        'Debtor',
        'Tuition fees up to date',
        'Gender',
        'Scholarship holder',
        'Age at enrollment',
        'International',
        'Curricular units 1st sem (credited)',
        'Curricular units 1st sem (enrolled)',
        'Curricular units 1st sem (evaluations)',
        'Curricular units 1st sem (approved)',
        'Curricular units 1st sem (grade)',
        'Curricular units 1st sem (without evaluations)',
        'Curricular units 2nd sem (credited)',
        'Curricular units 2nd sem (enrolled)',
        'Curricular units 2nd sem (evaluations)',
        'Curricular units 2nd sem (approved)',
        'Curricular units 2nd sem (grade)',
        'Curricular units 2nd sem (without evaluations)',
        'Unemployment rate',
        'Inflation rate',
        'GDP'
    ])

    scaled = scaler.transform(data)

    prediction = model.predict(scaled)[0]

    try:
        probability = model.predict_proba(scaled)[0][1]
        st.metric(
            "Dropout Risk",
            f"{probability * 100:.2f}%"
        )
    except:
        pass

    if prediction == 1:
        st.error("⚠️ Student Likely To Dropout")
    else:
        st.success("✅ Student Likely To Continue")
