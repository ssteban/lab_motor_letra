import json
import os
import joblib
import numpy as np

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# -----------------------------
# Rutas
# -----------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "output", "dataset.jsonl")
MODEL_DIR = os.path.join(BASE_DIR, "modelo")
MODEL_PATH = os.path.join(MODEL_DIR, "motor-letra.pkl")

os.makedirs(MODEL_DIR, exist_ok=True)


# -----------------------------
# Cargar dataset JSONL
# -----------------------------
X = []
y = []

with open(DATA_PATH, "r", encoding="utf-8") as f:
    for line in f:
        record = json.loads(line)
        X.append(record["features"])
        y.append(record["label"])

X = np.array(X)
y = np.array(y)

print("Total muestras:", X.shape[0])
print("Dimensión del vector:", X.shape[1])


# -----------------------------
# Train / Test split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# -----------------------------
# Modelo RandomForest
# -----------------------------
model = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    random_state=42,
    class_weight="balanced"
)

model.fit(X_train, y_train)


# -----------------------------
# Evaluación
# -----------------------------
y_pred = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nReporte de clasificación:")
print(classification_report(y_test, y_pred))

print("Matriz de confusión:")
print(confusion_matrix(y_test, y_pred))


# -----------------------------
# Guardar modelo
# -----------------------------
joblib.dump(model, MODEL_PATH)
print(f"\nModelo guardado en: {MODEL_PATH}")
