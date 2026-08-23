#!/usr/bin/env python
"""
Diabetes Risk Prediction — Training Pipeline
Trains an XGBoost classifier and a Deep Neural Network on the diabetes
risk dataset, then persists every artifact the Streamlit app needs:
  artifacts/preprocessor.pkl
  artifacts/xgb_model.pkl
  artifacts/nn_model.keras
  artifacts/feature_schema.json
  artifacts/metrics.json
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from xgboost import XGBClassifier

from model_def import build_nn_model

DATA_PATH = "diabetes_risk_prediction_dataset.csv"
ARTIFACT_DIR = "artifacts"
RANDOM_STATE = 42

CAT_NULL_COLS = ["Physical_Activity_Level", "Medication_Adherence"]
NUM_NULL_COLS = [
    "Age", "Height_cm", "Weight_kg", "Blood_Glucose", "HbA1c",
    "Total_Cholesterol", "HDL", "LDL", "Triglycerides",
    "Exercise_Hours_Per_Week", "Daily_Walking_Minutes", "Sleep_Hours",
]
DROP_COLS = [
    "Patient_ID", "Diabetes_Risk", "Diabetes_Risk_Score",
    "AI_Health_Recommendation", "Doctor_Consultation_Needed",
]
TARGET_MAP = {"Low": 0, "Moderate": 1, "High": 2}
TARGET_NAMES = ["Low", "Moderate", "High"]


def set_random_seeds(seed=RANDOM_STATE):
    tf.random.set_seed(seed)
    np.random.seed(seed)


def load_data(path):
    return pd.read_csv(path)


def handle_null_values(df, cat_cols, num_cols):
    df = df.copy()
    for col in cat_cols:
        df[col] = df[col].fillna(df[col].mode()[0])
    for col in num_cols:
        df[col] = df[col].fillna(df[col].median())
    return df


def separate_features_target(df):
    X = df.drop(columns=DROP_COLS)
    y = df["Diabetes_Risk"].map(TARGET_MAP)
    return X, y


def identify_column_types(X):
    num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_cols = X.select_dtypes(include=["object"]).columns.tolist()
    return num_cols, cat_cols


def build_preprocessor(num_cols, cat_cols):
    return ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(sparse_output=False, drop="first", handle_unknown="ignore"), cat_cols),
    ])


def build_xgb_model():
    return XGBClassifier(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=5,
        random_state=RANDOM_STATE,
        eval_metric="mlogloss",
    )


def main():
    os.makedirs(ARTIFACT_DIR, exist_ok=True)
    set_random_seeds()

    print("Loading data...")
    df = load_data(DATA_PATH)
    df = handle_null_values(df, CAT_NULL_COLS, NUM_NULL_COLS)

    X, y = separate_features_target(df)
    num_cols, cat_cols = identify_column_types(X)

    # Save the raw per-feature schema the UI needs to build its form
    schema = {"num_cols": num_cols, "cat_cols": cat_cols, "options": {}, "ranges": {}}
    for c in cat_cols:
        schema["options"][c] = sorted(X[c].dropna().unique().tolist())
    for c in num_cols:
        schema["ranges"][c] = {
            "min": float(X[c].min()), "max": float(X[c].max()),
            "median": float(X[c].median()),
        }

    preprocessor = build_preprocessor(num_cols, cat_cols)

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
    )
    X_train = preprocessor.fit_transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)

    class_weights = compute_class_weight(
        class_weight="balanced", classes=np.unique(y_train), y=y_train
    )
    class_weight_dict = dict(enumerate(class_weights))

    # ---------------- Neural Network ----------------
    print("Training Neural Network...")
    nn_model = build_nn_model(X_train.shape[1])
    nn_model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    nn_model.fit(
        X_train, y_train, epochs=20, batch_size=64, validation_split=0.2,
        class_weight=class_weight_dict, verbose=0,
    )
    nn_train_loss, nn_train_acc = nn_model.evaluate(X_train, y_train, verbose=0)
    nn_test_loss, nn_test_acc = nn_model.evaluate(X_test, y_test, verbose=0)
    nn_pred = np.argmax(nn_model.predict(X_test, verbose=0), axis=1)
    nn_report = classification_report(y_test, nn_pred, target_names=TARGET_NAMES, output_dict=True)

    # ---------------- XGBoost ----------------
    print("Training XGBoost...")
    sample_weights_train = y_train.map(class_weight_dict).values
    xgb_model = build_xgb_model()
    xgb_model.fit(X_train, y_train, sample_weight=sample_weights_train)
    xgb_train_acc = accuracy_score(y_train, xgb_model.predict(X_train))
    xgb_test_pred = xgb_model.predict(X_test)
    xgb_test_acc = accuracy_score(y_test, xgb_test_pred)
    xgb_report = classification_report(y_test, xgb_test_pred, target_names=TARGET_NAMES, output_dict=True)

    metrics = {
        "neural_network": {
            "train_accuracy": float(nn_train_acc), "test_accuracy": float(nn_test_acc),
            "train_loss": float(nn_train_loss), "test_loss": float(nn_test_loss),
            "f1_macro": float(f1_score(y_test, nn_pred, average="macro")),
            "report": nn_report,
        },
        "xgboost": {
            "train_accuracy": float(xgb_train_acc), "test_accuracy": float(xgb_test_acc),
            "f1_macro": float(f1_score(y_test, xgb_test_pred, average="macro")),
            "report": xgb_report,
        },
        "n_train": int(len(y_train)), "n_test": int(len(y_test)),
        "class_distribution": y.value_counts().to_dict(),
    }

    print("\n--- Results ---")
    print(f"NN  | train {nn_train_acc*100:.2f}% | test {nn_test_acc*100:.2f}%")
    print(f"XGB | train {xgb_train_acc*100:.2f}% | test {xgb_test_acc*100:.2f}%")

    # ---------------- Save artifacts ----------------
    print("\nSaving artifacts...")
    joblib.dump(preprocessor, f"{ARTIFACT_DIR}/preprocessor.pkl")
    joblib.dump(xgb_model, f"{ARTIFACT_DIR}/xgb_model.pkl")
    # Save WEIGHTS ONLY (not the full model config) — this is portable across
    # Keras/TensorFlow versions. The app rebuilds the identical architecture
    # from model_def.build_nn_model() and loads these weights into it, which
    # avoids "could not be deserialized properly" errors when the training
    # machine and the deployment machine have different Keras versions.
    nn_model.save_weights(f"{ARTIFACT_DIR}/nn_model.weights.h5")
    with open(f"{ARTIFACT_DIR}/nn_input_dim.json", "w") as f:
        json.dump({"input_dim": int(X_train.shape[1])}, f)
    with open(f"{ARTIFACT_DIR}/feature_schema.json", "w") as f:
        json.dump(schema, f, indent=2)
    with open(f"{ARTIFACT_DIR}/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print("Done. Artifacts saved to ./artifacts/")


if __name__ == "__main__":
    main()
