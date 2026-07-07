import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

os.makedirs("models", exist_ok=True)

df = pd.read_csv("dataset/processed_loan_data.csv")

X = df.drop("Loan_Status", axis=1)
y = df["Loan_Status"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42
    ),
    "Support Vector Machine": SVC(
        probability=True,
        random_state=42
    )
}

best_model = None
best_name = ""
best_accuracy = 0

print("=" * 60)
print("TRAINING MODELS")
print("=" * 60)

for name, model in models.items():
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    accuracy = accuracy_score(y_test, predictions)

    print(f"{name:<25} Accuracy : {accuracy:.4f}")

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model
        best_name = name

joblib.dump(best_model, "models/loan_model.pkl")

print("\n" + "=" * 60)
print("BEST MODEL")
print("=" * 60)
print(f"Model    : {best_name}")
print(f"Accuracy : {best_accuracy:.4f}")

print("\nSaved:")
print("models/loan_model.pkl")
print("=" * 60)