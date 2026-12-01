"""Encoding for each of the categorical variables in the X datasets."""
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
import pandas as pd
import os

def encode_dataset(X_train, X_val, X_test):
    # Separate columns for one hot encoding
    categorical = X_train.select_dtypes(include=["object", "category"]).columns
    numeric = X_train.select_dtypes(include=["number"]).columns

    # Preprocessing
    preprocessor = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), numeric),

        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical)
    ])

    X_train_final = preprocessor.fit_transform(X_train).toarray()
    X_validate_final = preprocessor.transform(X_val).toarray()
    X_test_final = preprocessor.transform(X_test).toarray()
    return X_train_final, X_validate_final, X_test_final

if __name__ == "__main__":
    from src.data.load_data import load_dataset
    from src.data.preprocess import clean_dataset
    from src.models.train_model import split_data
    from src.features.build_features import build_features_dataset

    raw = load_dataset("data/raw/train.csv")
    raw_test = load_dataset("data/raw/test.csv")
    clean = clean_dataset(raw)
    clean_test = clean_dataset(raw_test)
    X_train, X_val, X_test, y_train, y_val = split_data(clean, clean_test)
    X_train_transformed, X_val_transformed, X_test_transformed = build_features_dataset(X_train, X_val, X_test)
    X_train_final, X_val_final, X_test_final = encode_dataset(X_train_transformed, X_val_transformed, X_test_transformed)

    # Ensure the processed directory exists
    os.makedirs("data/processed", exist_ok=True)
    # Save the cleaned data
    processed_path = "data/processed/churn_train_predictors_final.csv"
    processed_path_valid = "data/processed/churn_validation_predictors_final.csv"
    processed_path_test = "data/processed/churn_test_predictors_final.csv"
    pd.DataFrame(X_train_final).to_csv(processed_path, index=False)
    pd.DataFrame(X_val_final).to_csv(processed_path_valid, index=False)
    pd.DataFrame(X_test_final).to_csv(processed_path_test, index=False)
    print(f"Cleaned data saved to {processed_path}")
    print(f"Cleaned data saved to {processed_path_valid}")
    print(f"Cleaned data saved to {processed_path_test}")
