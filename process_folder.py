# process_folder.py
import os
from extract_features import extract_features


def process_folder(folder_path):
    data = []

    for file in os.listdir(folder_path):
        if file.lower().endswith((".png", ".jpg", ".jpeg")):
            img_path = os.path.join(folder_path, file)
            features = extract_features(img_path)

            data.append({
                "image": file,
                "features": features
            })

    return data
