import streamlit as st
import pandas as pd
import joblib

# Load model and scaler
model = joblib.load("dropout_model.pkl")
scaler = joblib.load("scaler.pkl")

st.set_page_config(page_title="Student Dropout Prediction")

st.title("🎓 Student Dropout Prediction")
st.write("Enter student details and predict dropout risk.")

# Inputs
marital_status = st.number_input("Marital Status", value=1)
application_mode = st.number_input("Application Mode", value=1)
application_order = st.number_input("Application Order", value=1)
course = st.number_input("Course", value=1)
attendance = st.number_input("Daytime/Evening Attendance", value=1)
previous_qualification = st.number_input("Previous Qualification", value=1)
nationality = st.number_input("Nationality", value=1)

mother_qualification = st.number_input("Mother Qualification", value=1)
father_qualification = st.number_input("Father Qualification", value=1)

mother_occupation = st.number_input("Mother Occupation", value=1)
father_occupation = st.number_input("Father Occupation", value=1)

displaced = st.number_input("Displaced", value=0)
special_needs = st.number_input("Educational Special Needs", value=0)
debtor = st.number_input("Debtor", value=0)
tuition_fees = st.number_input("Tuition Fees Up To Date", value=1)
gender = st.number_input("Gender", value=1)
scholarship = st.number_input("Scholarship Holder", value=0)

age = st.number_input("Age At Enrollment", value=18)

international = st.number_input("International", value=0)

cu1_credited = st.number_input("1st Sem Credited", value=0)
cu1_enrolled = st.number_input("1st Sem Enrolled", value=0)
cu1_evaluations = st.number_input("1st Sem Evaluations", value=0)
cu1_approved = st.number_input("1st Sem Approved", value=0)
cu1_grade = st.number_input("1st Sem Grade", value=0.0)
cu1_without_eval = st.number_input("1st Sem Without Evaluations", value=0)

cu2_credited = st.number_input("2nd Sem Credited", value=0)
cu2_enrolled = st.number_input("2nd Sem Enrolled", value=0)
cu2_evaluations = st.number_input("2nd Sem Evaluations", value=0)
cu2_approved = st.number_input("2nd Sem Approved", value=0)
cu2_grade = st.number_input("2nd Sem Grade", value=0.0)
cu2_without_eval = st.number_input("2nd Sem Without Evaluations", value=0)

unemployment = st.number_input("Unemployment Rate", value=0.0)
inflation = st.number_input("Inflation Rate", value=0.0)
gdp = st.number_input("GDP", value=0.0)

if st.button("Predict"):

    data = pd.DataFrame([[

        marital_status,
        application_mode,
        application_order,
        course,
        attendance,
        previous_qualification,
        nationality,
        mother_qualification,
        father_qualification,
        mother_occupation,
        father_occupation,
        displaced,
        special_needs,
        debtor,
        tuition_fees,
        gender,
        scholarship,
        age,
        international,
        cu1_credited,
        cu1_enrolled,
        cu1_evaluations,
        cu1_approved,
        cu1_grade,
        cu1_without_eval,
        cu2_credited,
        cu2_enrolled,
        cu2_evaluations,
        cu2_approved,
        cu2_grade,
        cu2_without_eval,
        unemployment,
        inflation,
        gdp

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

    prediction = model.predict(scaled)

    if prediction[0] == 1:
        st.error("⚠️ Student Likely To Dropout")
    else:
        st.success("✅ Student Likely To Continue")