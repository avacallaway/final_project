import pandas as pd
from sklearn.tree import DecisionTreeClassifier


def train_decision_tree_model(X_train: pd.DataFrame, y_train: pd.Series) -> DecisionTreeClassifier:
    """Train and return a Decision Tree classifier."""
    model = DecisionTreeClassifier(random_state=30, max_depth=10, min_samples_split=30, max_leaf_nodes=70, criterion="entropy")
    model.fit(X_train, y_train)
    return model
