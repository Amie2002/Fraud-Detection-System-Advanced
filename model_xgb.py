"""
Usage:
    python inference.py --input_path <path_to_input_csv> --output_path <path_to_output_csv>
"""

import pandas as pd
import numpy as np
import joblib
import os
import argparse

def load_model(model_path):
    """Load the trained XGBoost model from disk."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at {model_path}")
    model = joblib.load(model_path)
    return model

def preprocess_data(df):
    """
    Preprocess input data:
    - Fill missing numeric values with median
    - Fill missing categorical values with 'Unknown'
    - Apply one-hot encoding to categorical columns
    """
    num_cols = df.select_dtypes(exclude='object').columns
    cat_cols = df.select_dtypes(include='object').columns

    # Fill missing values
    df[num_cols] = df[num_cols].fillna(df[num_cols].median())
    df[cat_cols] = df[cat_cols].fillna("Unknown")

    # One-hot encoding
    df = pd.get_dummies(df, drop_first=True)

    return df

def predict(model, df):
    """Generate fraud probability predictions."""
    preds = model.predict_proba(df)[:, 1]  # Probability of class 1 (fraud)
    return preds

def main(input_path, output_path, model_path):
    # Load input data
    df = pd.read_csv(input_path)
    transaction_ids = df["TransactionID"] if "TransactionID" in df.columns else None

    # Drop target if exists
    df = df.drop(columns=["isFraud", "TransactionID"], errors='ignore')

    # Preprocess data
    X = preprocess_data(df)

    # Load trained model
    model = load_model(model_path)

    # Generate predictions
    preds = predict(model, X)

    # Save predictions
    output_df = pd.DataFrame({
        "TransactionID": transaction_ids if transaction_ids is not None else np.arange(len(preds)),
        "isFraud_Prob": preds
    })
    output_df.to_csv(output_path, index=False)
    print(f"Predictions saved to: {output_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fraud Detection Inference Script")
    parser.add_argument("--input_path", type=str, required=True, help="Path to input CSV file")
    parser.add_argument("--output_path", type=str, required=True, help="Path to save predictions CSV")
    parser.add_argument("--model_path", type=str, default=os.path.expanduser(
        "~/Documents/my-python-codes/Fraud-Detection-System-Advanced/ml_model/fraud_detection_xgboost.pkl"
    ), help="Path to trained XGBoost model")

    args = parser.parse_args()
    main(args.input_path, args.output_path, args.model_path)