import pandas as pd


def load_dataset(file_path: str) -> pd.DataFrame:
    """Load the churn dataset."""
    return pd.read_csv(file_path)


if __name__ == "__main__":
    df = load_dataset("data/raw/train.csv")
    test_df = load_dataset("data/raw/test.csv")
    print(df.head())
    print(test_df.head())
