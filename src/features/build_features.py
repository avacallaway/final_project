"""Feature engineering for each of the X datasets."""

# Future feature engineering functions will be added here.
def build_features_dataset(X_train, X_val, X_test):
    X_train_final = X_train.drop(columns=["CustomerID", "Usage Frequency", "Subscription Type", "Customer Status"])
    X_val_final = X_val.drop(columns=["CustomerID", "Usage Frequency", "Subscription Type", "Customer Status"])
    X_test_final = X_test.drop(columns=["CustomerID", "Usage Frequency", "Subscription Type", "Customer Status"])
    return X_train_final, X_val_final, X_test_final


if __name__ == "__main__":
    from src.data.load_data import load_dataset
    from src.data.preprocess import clean_dataset
    from src.models.train_model import split_data
    

    raw = load_dataset("data/raw/train.csv")
    raw_test = load_dataset("data/raw/test.csv")
    clean = clean_dataset(raw)
    clean_test = clean_dataset(raw_test)
    
    X_train, X_val, X_test, y_train, y_val = split_data(clean, clean_test)
    X_train_transformed, X_val_transformed, X_test_transformed = build_features_dataset(X_train, X_val, X_test)
    
