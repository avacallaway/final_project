import pandas as pd
from src.utils.helper_functions import simple_classifier
from sklearn.dummy import DummyClassifier


def train_dumb_model(X_val: pd.DataFrame) -> pd.Series:
    """Train a model that always predicts churn if the gender class is female."""
    y_gender_model = [simple_classifier(gender) for gender in X_val['Gender']] 
    return y_gender_model
