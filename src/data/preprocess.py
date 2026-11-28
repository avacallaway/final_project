import os
import pandas as pd
from .load_data import load_dataset

def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the dataset by filling Payment Delay missing values with Last Payment Date - Last Due Date. The rest of the missing values are filled by model pipeline later"""
    df["Payment Delay"] = df["Payment Delay"].fillna((pd.to_datetime(df["Last Payment Date"], format="%m-%d")-pd.to_datetime(df["Last Due Date"], format="%m-%d")).dt.days.astype(int))
    
    #Converting column with strings of numbers to integers
   
    df["Support Calls"] = pd.to_numeric(df["Support Calls"], errors="coerce") 
    
    
    return df.copy()


if __name__ == "__main__":
    # Load the raw dataset
    raw = load_dataset("data/raw/train.csv")
    raw_test = load_dataset("data/raw/test.csv")
    # Clean the dataset
    cleaned = clean_dataset(raw)
    cleaned_test = clean_dataset(raw_test)

    # Ensure the processed directory exists
    os.makedirs("data/processed", exist_ok=True)
    # Save the cleaned data
    processed_path = "data/processed/churn_train_clean.csv"
    processed_path_test = "data/processed/churn_test_clean.csv"
    cleaned.to_csv(processed_path, index=False)
    cleaned_test.to_csv(processed_path_test, index=False)
    print(f"Cleaned data saved to {processed_path}")
    print(f"Cleaned data saved to {processed_path_test}")
