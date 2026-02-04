# save_dataset.py
import csv
import json
import os


FEATURE_NAMES = [
    "mean_stroke_width",
    "std_stroke_width",
    "total_length",
    "num_components",
    "mean_component_length",
    "continuity_ratio",
    "pixel_density",
    "slant_angle",
    "size_variability",
    "curvature_variance",
    "spacing_variance",
    "tremor_index"
]


def save_csv(data, label, csv_path):
    with open(csv_path, "a", newline="") as f:
        writer = csv.writer(f)

        for item in data:
            writer.writerow(item["features"] + [label])



def save_jsonl(features, label, output_path):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    def to_python_type(x):
        if hasattr(x, "item"):
            return x.item()
        return x

    record = {
        "features": [to_python_type(v) for v in features],
        "label": int(label)
    }

    with open(output_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
