from pathlib import Path
import sys

import numpy as np
from joblib import load

BASE_DIR = Path(__file__).resolve().parent
SHALLOW_TREE_FP = BASE_DIR / "shallow_tree.joblib"


def load_shallow_tree():
    if not SHALLOW_TREE_FP.exists():
        sys.exit(
            f"Không tìm thấy file {SHALLOW_TREE_FP}. Vui lòng chạy script huấn luyện trước."
        )
    artifact = load(SHALLOW_TREE_FP)
    return artifact["model"], artifact["feature_names"]


def prompt_manual_prediction(shallow_clf, feat_names):
    print(
        "Nhập 4 tham số đầu vào (work_pressure_medium, anxiety_score, "
        "mood_score, sleep_quality) để dự đoán stress_level."
    )

    user_inputs = {}
    target_features = [
        ("work_pressure_medium", "[0, 1]"),
        ("anxiety_score", "[0, 10]"),
        ("mood_score", "[0, 10]"),
        ("sleep_quality", "[0, 10]"),
    ]

    for feat_key, hint in target_features:
        while True:
            raw = input(f"Nhập {feat_key} ({hint}): ").strip()
            try:
                user_inputs[feat_key] = float(raw)
                break
            except ValueError:
                print("Giá trị không hợp lệ, vui lòng nhập số.")

    resolved = {}
    for raw_name, value in user_inputs.items():
        resolved_name = resolve_feature_name(raw_name, feat_names)
        if resolved_name is None:
            print(f"Không tìm thấy đặc trưng tương ứng với '{raw_name}' trong cây. Bỏ qua.")
            continue
        resolved[resolved_name] = value

    if not resolved:
        print("Không có đặc trưng hợp lệ để dự đoán.")
        return

    vec = np.zeros(len(feat_names))
    for name, value in resolved.items():
        idx = feat_names.index(name)
        vec[idx] = value

    pred = shallow_clf.predict(vec.reshape(1, -1))[0]
    label_mapping = {0: "Low", 1: "Medium", 2: "High"}
    print(f"Dự đoán stress_level: {label_mapping.get(pred, pred)}")


def resolve_feature_name(raw_name, feat_names):
    candidates = [raw_name]
    if raw_name.endswith("_medium"):
        candidates.append(raw_name[:-7] + "_Medium")
    for cand in candidates:
        if cand in feat_names:
            return cand
    return None


def main():
    shallow_clf, feat_names = load_shallow_tree()
    prompt_manual_prediction(shallow_clf, feat_names)


if __name__ == "__main__":
    main()

