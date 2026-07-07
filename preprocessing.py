import os
import joblib
import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

os.makedirs("models", exist_ok=True)

df = pd.read_csv("dataset/loan_data.csv")

df.drop("Loan_ID", axis=1, inplace=True)

categorical_columns = [
    "Gender",
    "Married",
    "Dependents",
    "Education",
    "Self_Employed",
    "Property_Area"
]

encoders = {}

for column in categorical_columns:
    encoder = LabelEncoder()
    df[column] = encoder.fit_transform(df[column])
    encoders[column] = encoder

target_encoder = LabelEncoder()
df["Loan_Status"] = target_encoder.fit_transform(df["Loan_Status"])
encoders["Loan_Status"] = target_encoder

X = df.drop("Loan_Status", axis=1)
y = df["Loan_Status"]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

processed_df = pd.DataFrame(X_scaled, columns=X.columns)
processed_df["Loan_Status"] = y

processed_df.to_csv("dataset/processed_loan_data.csv", index=False)

joblib.dump(scaler, "models/scaler.pkl")
joblib.dump(encoders, "models/encoder.pkl")

print("=" * 45)
print("LOAN DATA PREPROCESSING COMPLETED")
print("=" * 45)
print(f"Original Dataset Shape : {df.shape}")
print(f"Processed Dataset Shape: {processed_df.shape}")
print("\nProcessed dataset saved to:")
print("dataset/processed_loan_data.csv")
print("\nSaved Files:")
print("models/scaler.pkl")
print("models/encoder.pkl")
print("=" * 45)