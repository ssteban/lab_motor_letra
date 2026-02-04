from process_folder import process_folder
from save_dataset import save_csv, save_jsonl
import os

os.makedirs("output", exist_ok=True)

open("output/dataset.csv", "w").close()
open("output/dataset.jsonl", "w").close()

FOLDERS = {
    "data/Low_Potential": 0,
    "data/Potential": 1
}

for folder, label in FOLDERS.items():
    data = process_folder(folder)

    save_csv(data, label, "output/dataset.csv")

    for item in data:
        save_jsonl(item["features"], label, "output/dataset.jsonl")

print("Dataset generado correctamente.")
