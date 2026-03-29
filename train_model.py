import pandas as pd
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, accuracy_score

CSV_FILE = "harcama.csv"
MODEL_FILE = "risk_model.pkl"


def main():
    data = pd.read_csv(CSV_FILE)

    X = data[["gelir", "gider", "tasarruf", "borc"]]
    y = data["risk"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    print("Accuracy:", round(accuracy_score(y_test, y_pred), 4))
    print("\nClassification Report:\n")
    print(classification_report(y_test, y_pred))

    joblib.dump(model, MODEL_FILE)
    print(f"\nModel kaydedildi: {MODEL_FILE}")


if __name__ == "__main__":
    main()
