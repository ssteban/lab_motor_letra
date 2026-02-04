import os
import joblib
import numpy as np

from extract_features import extract_features


# -----------------------------
# Rutas
# -----------------------------
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "modelo", "motor-letra.pkl")
TEST_DIR = os.path.join(BASE_DIR, "test_data")

CLASSES = {
    "Low": 0,
    "Potential": 1
}


# -----------------------------
# Cargar modelo
# -----------------------------
model = joblib.load(MODEL_PATH)
print("Modelo cargado correctamente\n")


# -----------------------------
# Evaluación
# -----------------------------
total = 0
correct = 0

for class_name, true_label in CLASSES.items():
    class_folder = os.path.join(TEST_DIR, class_name)

    for img_name in os.listdir(class_folder):
        img_path = os.path.join(class_folder, img_name)

        features = extract_features(img_path)

        if features is None:
            print(f"Error procesando {img_name}")
            continue

        features = np.array(features).reshape(1, -1)

        pred = model.predict(features)[0]
        prob = model.predict_proba(features)[0][pred]

        ok = pred == true_label
        status = "✔️ BIEN" if ok else "❌ MAL"

        print(
            f"[{class_name}] {img_name} -> "
            f"Pred: {pred} | Prob: {prob:.2f} | {status}"
        )

        total += 1
        if ok:
            correct += 1


# -----------------------------
# Resultado final
# -----------------------------
accuracy = correct / total if total > 0 else 0

print("\n==============================")
print(f"Aciertos: {correct}/{total}")
print(f"Accuracy test externo: {accuracy:.2f}")
print("==============================")
