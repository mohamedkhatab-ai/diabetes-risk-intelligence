#!/usr/bin/env python
# coding: utf-8

# # Import Labraries


import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.compose import ColumnTransformer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.layers import Dense, Dropout, Input
from tensorflow.keras.models import Sequential
from xgboost import XGBClassifier

# # Set random seeds for reproducibility


def set_random_seeds(seed=42):
    """Set random seeds for TensorFlow and NumPy to ensure reproducibility."""
    tf.random.set_seed(seed)
    np.random.seed(seed)


set_random_seeds(42)

# # Reading Data


def load_data(path):
    """Load the dataset from a CSV file."""
    df = pd.read_csv(path)
    return df


df = load_data('diabetes_risk_prediction_dataset.csv')
df.head()

# # Explore Data


def explore_data(df):
    """Print basic information about the dataset (shape, info, describe)."""
    print(df.shape)
    df.info()
    print(df.describe())


explore_data(df)

# # Data Preprocessing

# ## Check Null Value


def check_null_values(df):
    """Return the count of null values per column."""
    return df.isnull().sum()


check_null_values(df)

# ## Handle Null Value


def handle_null_values(df, cat_cols, num_cols):
    """Fill missing values: mode for categorical columns, median for numerical columns."""
    for col in cat_cols:
        df[col].fillna(df[col].mode()[0], inplace=True)

    for col in num_cols:
        df[col].fillna(df[col].median(), inplace=True)

    return df


cat_cols = ['Physical_Activity_Level', 'Medication_Adherence']
num_cols = [
    'Age', 'Height_cm', 'Weight_kg', 'Blood_Glucose', 'HbA1c',
    'Total_Cholesterol', 'HDL', 'LDL', 'Triglycerides',
    'Exercise_Hours_Per_Week', 'Daily_Walking_Minutes', 'Sleep_Hours'
]
df = handle_null_values(df, cat_cols, num_cols)


check_null_values(df)

# ## Check Duplicates


def check_duplicates(df):
    """Return the count of duplicated rows."""
    return df.duplicated().sum()


check_duplicates(df)

# # Separate features (X) and target column (y)


def separate_features_target(df):
    """Split the dataframe into features (X) and target (y), encoding the target labels."""
    X = df.drop(
        columns=[
            'Patient_ID',
            'Diabetes_Risk',
            'Diabetes_Risk_Score',
            'AI_Health_Recommendation',
            'Doctor_Consultation_Needed',
        ]
    )
    y = df['Diabetes_Risk'].map({'Low': 0, 'Moderate': 1, 'High': 2})
    return X, y


X, y = separate_features_target(df)

# # Identify numerical and categorical columns


def identify_column_types(X):
    """Identify numerical and categorical columns in the feature set."""
    num_cols = X.select_dtypes(include=['int64', 'float64']).columns.tolist()
    cat_cols = X.select_dtypes(include=['object']).columns.tolist()
    return num_cols, cat_cols


num_cols, cat_cols = identify_column_types(X)

# # Build data preprocessing pipeline (StandardScaler + OneHotEncoder)


def build_preprocessor(num_cols, cat_cols):
    """Build a ColumnTransformer that scales numerical columns and one-hot encodes categorical columns."""
    preprocessor = ColumnTransformer([
        ('num', StandardScaler(), num_cols),
        ('cat', OneHotEncoder(sparse_output=False, drop='first'), cat_cols),
    ])
    return preprocessor


preprocessor = build_preprocessor(num_cols, cat_cols)

# # Split data (80% train - 20% test)


def split_and_transform_data(X, y, preprocessor, test_size=0.2, random_state=42):
    """Split data into train/test sets and apply the preprocessing pipeline."""
    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    X_train = preprocessor.fit_transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)

    return X_train, X_test, y_train, y_test


X_train, X_test, y_train, y_test = split_and_transform_data(X, y, preprocessor)

# # Compute class weights to handle minority class imbalance (e.g., Low)


def compute_class_weights_dict(y_train):
    """Compute balanced class weights and return them as a dictionary."""
    class_weights = compute_class_weight(
        class_weight='balanced', classes=np.unique(y_train), y=y_train
    )
    class_weight_dict = dict(enumerate(class_weights))
    return class_weight_dict


class_weight_dict = compute_class_weights_dict(y_train)

# # Build Deep Neural Network (DNN) architecture


def build_nn_model(input_dim):
    """Build the Deep Neural Network (DNN) architecture."""
    nn_model = Sequential([
        Input(shape=(input_dim,)),
        Dense(64, activation='relu'),
        Dropout(0.2),
        Dense(32, activation='relu'),
        Dropout(0.2),
        Dense(16, activation='relu'),
        Dense(3, activation='softmax'),
    ])
    return nn_model


nn_model = build_nn_model(X_train.shape[1])

# # Compile the model


def compile_nn_model(model):
    """Compile the neural network model."""
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy'],
    )
    return model


nn_model = compile_nn_model(nn_model)

# # Train the model with class weights applied


def train_nn_model(model, X_train, y_train, class_weight_dict, epochs=20, batch_size=64, validation_split=0.2):
    """Train the neural network model with class weights applied."""
    history = model.fit(
        X_train,
        y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=validation_split,
        class_weight=class_weight_dict,
        verbose=0,
    )
    return history


history = train_nn_model(nn_model, X_train, y_train, class_weight_dict)

# # Evaluate accuracy on train and test sets


def evaluate_nn_model(model, X_train, y_train, X_test, y_test):
    """Evaluate the neural network on train and test sets and print accuracy/loss."""
    train_loss, train_acc = model.evaluate(X_train, y_train, verbose=0)
    test_loss, test_acc = model.evaluate(X_test, y_test, verbose=0)

    print(f"\n--- Neural Network Model Performance ---")
    print(f"Train Accuracy: {train_acc * 100:.2f}% (Loss: {train_loss:.4f})")
    print(f"Test Accuracy:  {test_acc * 100:.2f}% (Loss: {test_loss:.4f})")

    return train_loss, train_acc, test_loss, test_acc


train_loss, train_acc, test_loss, test_acc = evaluate_nn_model(nn_model, X_train, y_train, X_test, y_test)

# # Print detailed classification report


def print_nn_classification_report(model, X_test, y_test):
    """Predict on the test set and print a detailed classification report."""
    y_pred_probs = model.predict(X_test)
    y_pred = np.argmax(y_pred_probs, axis=1)

    print("\n--- Test Classification Report ---")
    print(classification_report(y_test, y_pred, target_names=['Low', 'Moderate', 'High']))

    return y_pred


y_pred = print_nn_classification_report(nn_model, X_test, y_test)

# # Evaluates generalizability by calculating the train-test accuracy gap and labeling the model as "Overfitting" if train accuracy exceeds test accuracy by over 5%.


def check_overfitting(model_name, train_acc, test_acc, threshold=5):
    """Compute the train-test accuracy gap and label the model as Overfitting or Well Fitted."""
    gap = (train_acc - test_acc) * 100
    status = "Overfitting" if gap > threshold else "Well Fitted"
    print(f"{model_name:<20} | {train_acc * 100:>13.2f}% | {test_acc * 100:>13.2f}% | {status}")
    print("-" * 65)
    return gap, status


nn_gap, nn_status = check_overfitting("Neural Network", train_acc, test_acc)

# # Sample weights derived from class weights to balance XGBoost training


def compute_sample_weights(y_train, class_weight_dict):
    """Map class weights to individual training samples for XGBoost."""
    sample_weights_train = y_train.map(class_weight_dict).values
    return sample_weights_train


sample_weights_train = compute_sample_weights(y_train, class_weight_dict)

# # XGBoost Classifier


def build_xgb_model():
    """Build the XGBoost classifier."""
    xgb_model = XGBClassifier(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=5,
        random_state=42,
        eval_metric='mlogloss',
    )
    return xgb_model


xgb_model = build_xgb_model()


def train_xgb_model(model, X_train, y_train, sample_weights_train):
    """Train the XGBoost classifier using sample weights."""
    model.fit(
        X_train,
        y_train,
        sample_weight=sample_weights_train,
    )
    return model


xgb_model = train_xgb_model(xgb_model, X_train, y_train, sample_weights_train)

# # XGBoost Predictions


def evaluate_xgb_model(model, X_train, y_train, X_test, y_test):
    """Evaluate the XGBoost model on train and test sets and print accuracy/classification report."""
    xgb_train_preds = model.predict(X_train)
    xgb_test_preds = model.predict(X_test)

    xgb_train_acc = accuracy_score(y_train, xgb_train_preds)
    xgb_test_acc = accuracy_score(y_test, xgb_test_preds)

    print(f"\n--- XGBoost Model Performance ---")
    print(f"Train Accuracy: {xgb_train_acc * 100:.2f}%")
    print(f"Test Accuracy:  {xgb_test_acc * 100:.2f}%")
    print("\n--- Test Classification Report ---")
    print(classification_report(y_test, xgb_test_preds, target_names=['Low', 'Moderate', 'High']))

    return xgb_train_acc, xgb_test_acc


xgb_train_acc, xgb_test_acc = evaluate_xgb_model(xgb_model, X_train, y_train, X_test, y_test)

# # Evaluates generalizability by calculating the train-test accuracy gap and labeling the model as "Overfitting" if train accuracy exceeds test accuracy by over 5%.


xgb_gap, xgb_status = check_overfitting("XGBoost", xgb_train_acc, xgb_test_acc)
