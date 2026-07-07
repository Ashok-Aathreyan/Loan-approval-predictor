from predict import predict_loan

print("=" * 50)
print("        LOAN APPROVAL PREDICTOR")
print("=" * 50)

print("\nEnter Applicant Details\n")

gender = input("Gender (Male/Female): ").strip()
married = input("Married (Yes/No): ").strip()
dependents = input("Dependents (0/1/2/3+): ").strip()
education = input("Education (Graduate/Not Graduate): ").strip()
self_employed = input("Self Employed (Yes/No): ").strip()

applicant_income = float(input("Applicant Income: "))
coapplicant_income = float(input("Coapplicant Income: "))
loan_amount = float(input("Loan Amount: "))
loan_amount_term = float(input("Loan Amount Term: "))
credit_history = float(input("Credit History (1/0): "))

property_area = input("Property Area (Urban/Semiurban/Rural): ").strip()

result, confidence = predict_loan(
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
)

print("\n" + "=" * 50)

if result == "Y":
    print("Prediction : LOAN APPROVED")
else:
    print("Prediction : LOAN REJECTED")

print(f"Confidence : {confidence:.2f}%")

print("=" * 50)