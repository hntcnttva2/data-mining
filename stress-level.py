#!/usr/bin/env python3

from pathlib import Path
import numpy as np
import pandas as pd
from joblib import dump
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
import matplotlib.pyplot as plt

# Thư mục và siêu tham số dùng xuyên suốt script
BASE_DIR = Path(__file__).resolve().parent
DATA_FP = BASE_DIR / "daily_all.csv"
SHALLOW_TREE_FP = BASE_DIR / "shallow_tree.joblib"
TARGET_COL = "stress_level"
TRAIN_ROWS = 700_000
BEST_MAX_DEPTH = 8
BEST_MIN_SAMPLES_LEAF = 500

# Danh sách cột đặc trưng được chọn sau quá trình EDA
FEATURE_COLS = [
    "workday","profession","work_mode","chronotype",
    "age","sex","height_cm","mental_health_history","exercise_habit","caffeine_sensitivity",
    "baseline_bmi","sleep_hours","sleep_quality","sleep_debt_hours",
    "work_hours","meetings_count","tasks_completed","emails_received",
    "commute_minutes","exercise_minutes","steps_count",
    "caffeine_mg","alcohol_units","screen_time_hours",
    "social_interactions","outdoor_time_minutes","diet_quality","calories_intake",
    "mood_score","energy_level","focus_score",
    "work_pressure","weather_mood_impact",
    "weight_kg","avg_weight_kg_week",
    "job_satisfaction",
    "perceived_stress_scale","anxiety_score","depression_score",
    "workouts_count","cheat_meals_count",
    "has_intervention",
    "intervention_diet_coaching","intervention_exercise_plan","intervention_meditation",
    "intervention_sick_leave","intervention_therapy","intervention_vacation","intervention_workload_cap",
]

def load_dataset():
    """Đọc dữ liệu gốc, tạo nhãn stress dạng 3 mức và trả về X, y."""
    usecols = [TARGET_COL] + FEATURE_COLS
    df = pd.read_csv(DATA_FP, usecols=usecols, low_memory=False)
    stress_raw = pd.to_numeric(df[TARGET_COL], errors="coerce")
    df = df.assign(
        stress_3=pd.cut(
            stress_raw,
            bins=[0, 3, 5, 9],
            labels=["Low", "Medium", "High"],
            include_lowest=True,
        )
    )
    mapping = {"Low": 0, "Medium": 1, "High": 2}
    df = df.dropna(subset=["stress_3"]).copy()
    df["y"] = df["stress_3"].map(mapping).astype(int)
    X = df[FEATURE_COLS].copy()
    y = df["y"].copy()
    return X, y

def build_pipeline(numeric_cols, categorical_cols, *, max_depth, min_samples_leaf):
    # Xử lý thiếu cho cột số và cột phân loại
    numeric_transformer = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median"))]
    )
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )
    # Cây quyết định chính (ID3 với entropy)
    clf = DecisionTreeClassifier(
        max_depth=max_depth,
        min_samples_leaf=min_samples_leaf,
        criterion="entropy",
        random_state=42,
    )
    return Pipeline([("preprocess", preprocessor), ("clf", clf)])

def main():
    """Huấn luyện mô hình, đánh giá và trực quan hóa cây nông."""
    X, y = load_dataset()
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in FEATURE_COLS if c not in numeric_cols]

    train_rows = min(TRAIN_ROWS, len(X))
    X_train = X.iloc[:train_rows].reset_index(drop=True)
    y_train = y.iloc[:train_rows].reset_index(drop=True)
    X_test = X.iloc[train_rows:].reset_index(drop=True)
    y_test = y.iloc[train_rows:].reset_index(drop=True)

    # Huấn luyện pipeline đầy đủ
    model = build_pipeline(
        numeric_cols,
        categorical_cols,
        max_depth=BEST_MAX_DEPTH,
        min_samples_leaf=BEST_MIN_SAMPLES_LEAF,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred, average="macro")
    print(f"Accuracy: {acc:.4f} | F1 macro: {f1:.4f}")

    clf = model.named_steps["clf"]
    pre = model.named_steps["preprocess"]
    if categorical_cols:
        ohe = pre.named_transformers_["cat"].named_steps["ohe"]
        feat_names = list(numeric_cols) + list(ohe.get_feature_names_out(categorical_cols))
    else:
        feat_names = list(numeric_cols)

    # Thống kê độ quan trọng của đặc trưng
    importances = pd.Series(clf.feature_importances_, index=feat_names).sort_values(ascending=False)
    print("\nTop 30 feature quan trọng nhất:")
    print(importances.head(30))

    # Huấn luyện cây nông để dễ vẽ và giải thích
    shallow_clf = DecisionTreeClassifier(
        max_depth=4,
        min_samples_leaf=BEST_MIN_SAMPLES_LEAF,
        criterion="entropy",
        random_state=42,
    )
    X_train_transformed = pre.transform(X_train)
    shallow_clf.fit(X_train_transformed, y_train)

    rules_text = export_text(shallow_clf, feature_names=feat_names, max_depth=4)
    print("\n=== Cây quyết định (ID3) ===")
    print(rules_text)

    plt.figure(figsize=(20, 10))
    plot_tree(
        shallow_clf,
        feature_names=feat_names,
        class_names=["Low", "Medium", "High"],
        filled=True,
        rounded=True,
        max_depth=4,
        fontsize=8,
    )
    tree_png_path = BASE_DIR / "decision_tree_shallow.png"
    plt.tight_layout()
    plt.savefig(tree_png_path, dpi=200)
    plt.close()
    print(f"Đã lưu hình cây quyết định tại {tree_png_path}")

    save_shallow_tree(shallow_clf, feat_names)


def save_shallow_tree(shallow_clf, feat_names):
    """Lưu cây quyết định nông và danh sách đặc trưng để dự đoán sau này."""
    artifact = {"model": shallow_clf, "feature_names": feat_names}
    dump(artifact, SHALLOW_TREE_FP)
    print(f"Đã lưu shallow tree để dự đoán tại {SHALLOW_TREE_FP}")


if __name__ == "__main__":
    main()
