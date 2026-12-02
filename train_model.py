
from pathlib import Path
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, ConfusionMatrixDisplay

heart_disease = fetch_ucirepo(id=45)
X = heart_disease.data.features.copy()
y = heart_disease.data.targets.iloc[:, 0].copy()

y = pd.to_numeric(y, errors="coerce")
valid = y.notna()
X = X.loc[valid].copy()
y = y.loc[valid]

X = X.replace(r"^\s*\?\s*$", float("nan"), regex=True)
X = X.apply(pd.to_numeric, errors="coerce")
y = (y > 0).astype(int)
X = X.dropna(axis=1, how="all")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = make_pipeline(
    SimpleImputer(strategy="median"),
    StandardScaler(),
    LogisticRegression(max_iter=1000)
)

model.fit(X_train, y_train)
predictions = model.predict(X_test)

print("MEDVISION AI - MACHINE LEARNING")
print("Accuracy:", round(accuracy_score(y_test, predictions), 3))
print(classification_report(y_test, predictions, zero_division=0))

Path("models").mkdir(exist_ok=True)
joblib.dump(
    {"model": model, "feature_names": list(X.columns)},
    "models/heart_disease_model.joblib"
)
print("Model saved successfully!")

ConfusionMatrixDisplay.from_predictions(
    y_test, predictions, display_labels=["Target 0", "Target 1"]
)
plt.tight_layout()
plt.show()
