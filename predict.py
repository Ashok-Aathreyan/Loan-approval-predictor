import joblib
import pandas as pd

model = joblib.load("models/loan_model.pkl")
scaler = joblib.load("models/scaler.pkl")
encoders = joblib.load("models/encoder.pkl")


def predict_loan(
    gender,
    married,
    dependents,
    education,
    self_employed,
    applicant_income,
    coapplicant_income,
    loan_amount,
    loan_amount_term,
    credit_history,
    property_area,
):
    gender = encoders["Gender"].transform([gender])[0]
    married = encoders["Married"].transform([married])[0]
    dependents = encoders["Dependents"].transform([dependents])[0]
    education = encoders["Education"].transform([education])[0]
    self_employed = encoders["Self_Employed"].transform([self_employed])[0]
    property_area = encoders["Property_Area"].transform([property_area])[0]

    data = pd.DataFrame(
        [[
            gender,
            married,
            dependents,
            education,
            self_employed,
            applicant_income,
            coapplicant_income,
            loan_amount,
            loan_amount_term,
            credit_history,
            property_area
        ]],
        columns=[
            "Gender",
            "Married",
            "Dependents",
            "Education",
            "Self_Employed",
            "ApplicantIncome",
            "CoapplicantIncome",
            "LoanAmount",
            "Loan_Amount_Term",
            "Credit_History",
            "Property_Area"
        ]
    )

    data_scaled = scaler.transform(data)

    prediction = model.predict(data_scaled)[0]
    probability = model.predict_proba(data_scaled)[0]

    label = encoders["Loan_Status"].inverse_transform([prediction])[0]

    confidence = probability[prediction] * 100

    return label, confidence