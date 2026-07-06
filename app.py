import streamlit as st
import pandas as pd
import joblib

# load the trained pipeline
model = joblib.load("attrition_model.pkl")

st.title("Employee Attrition Predictor")
st.write("Enter an employee's details to check their risk of leaving.")

# --- input fields (text ones are dropdowns, numbers are number boxes) ---
BusinessTravel = st.selectbox("Business Travel", ["Travel_Rarely", "Travel_Frequently", "Non-Travel"])
Department = st.selectbox("Department", ["Sales", "Research & Development", "Human Resources"])
EducationField = st.selectbox("Education Field", ["Life Sciences", "Medical", "Marketing", "Technical Degree", "Other", "Human Resources"])
Gender = st.selectbox("Gender", ["Male", "Female"])
JobRole = st.selectbox("Job Role", ["Sales Executive", "Research Scientist", "Laboratory Technician",
    "Manufacturing Director", "Healthcare Representative", "Manager",
    "Sales Representative", "Research Director", "Human Resources"])
MaritalStatus = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
OverTime = st.selectbox("OverTime", ["Yes", "No"])

Age = st.number_input("Age", min_value=18, max_value=60, value=30)
DailyRate = st.number_input("Daily Rate", value=800)
DistanceFromHome = st.number_input("Distance From Home", min_value=1, max_value=30, value=5)
Education = st.number_input("Education (1-5)", min_value=1, max_value=5, value=3)
EnvironmentSatisfaction = st.number_input("Environment Satisfaction (1-4)", min_value=1, max_value=4, value=3)
HourlyRate = st.number_input("Hourly Rate", value=60)
JobInvolvement = st.number_input("Job Involvement (1-4)", min_value=1, max_value=4, value=3)
JobLevel = st.number_input("Job Level (1-5)", min_value=1, max_value=5, value=2)
JobSatisfaction = st.number_input("Job Satisfaction (1-4)", min_value=1, max_value=4, value=3)
MonthlyIncome = st.number_input("Monthly Income", value=5000)
MonthlyRate = st.number_input("Monthly Rate", value=14000)
NumCompaniesWorked = st.number_input("Companies Worked", min_value=0, max_value=10, value=2)
PercentSalaryHike = st.number_input("Percent Salary Hike", min_value=10, max_value=25, value=15)
PerformanceRating = st.number_input("Performance Rating (1-4)", min_value=1, max_value=4, value=3)
RelationshipSatisfaction = st.number_input("Relationship Satisfaction (1-4)", min_value=1, max_value=4, value=3)
StockOptionLevel = st.number_input("Stock Option Level (0-3)", min_value=0, max_value=3, value=1)
TotalWorkingYears = st.number_input("Total Working Years", min_value=0, max_value=40, value=10)
TrainingTimesLastYear = st.number_input("Training Times Last Year", min_value=0, max_value=6, value=3)
WorkLifeBalance = st.number_input("Work Life Balance (1-4)", min_value=1, max_value=4, value=3)
YearsAtCompany = st.number_input("Years At Company", min_value=0, max_value=40, value=5)
YearsInCurrentRole = st.number_input("Years In Current Role", min_value=0, max_value=20, value=3)
YearsSinceLastPromotion = st.number_input("Years Since Last Promotion", min_value=0, max_value=15, value=1)
YearsWithCurrManager = st.number_input("Years With Current Manager", min_value=0, max_value=20, value=3)

if st.button("Predict Attrition Risk"):
    # build a one-row DataFrame with the SAME column names as training
    input_data = pd.DataFrame([{
        "BusinessTravel": BusinessTravel, "Department": Department,
        "EducationField": EducationField, "Gender": Gender, "JobRole": JobRole,
        "MaritalStatus": MaritalStatus, "OverTime": OverTime,
        "Age": Age, "DailyRate": DailyRate, "DistanceFromHome": DistanceFromHome,
        "Education": Education, "EnvironmentSatisfaction": EnvironmentSatisfaction,
        "HourlyRate": HourlyRate, "JobInvolvement": JobInvolvement, "JobLevel": JobLevel,
        "JobSatisfaction": JobSatisfaction, "MonthlyIncome": MonthlyIncome,
        "MonthlyRate": MonthlyRate, "NumCompaniesWorked": NumCompaniesWorked,
        "PercentSalaryHike": PercentSalaryHike, "PerformanceRating": PerformanceRating,
        "RelationshipSatisfaction": RelationshipSatisfaction, "StockOptionLevel": StockOptionLevel,
        "TotalWorkingYears": TotalWorkingYears, "TrainingTimesLastYear": TrainingTimesLastYear,
        "WorkLifeBalance": WorkLifeBalance, "YearsAtCompany": YearsAtCompany,
        "YearsInCurrentRole": YearsInCurrentRole, "YearsSinceLastPromotion": YearsSinceLastPromotion,
        "YearsWithCurrManager": YearsWithCurrManager
    }])

    # get leave probability and apply the 0.25 threshold from our analysis
    prob = model.predict_proba(input_data)[0][1]

    if prob > 0.25:
        st.error(f"⚠️ High attrition risk: {prob*100:.1f}% likely to leave")
    else:
        st.success(f"✅ Low attrition risk: {prob*100:.1f}% likely to leave")
