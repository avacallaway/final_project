"""Utility helpers for the project."""


def main() -> None:
    pass

#Dumb Classifier that classifies Churn as 1 if Gender is Female and 0 otherwise
def simple_classifier(gender):
    if gender=="Female":
        return 1
    return 0

#Predicts probabilities for Dumb Classifier
def predict_proba_gender(X_val_final, X_train):
    y_probs = []
    for row in X_val_final:
        if(row[X_train.columns.get_loc("Gender")]):
            y_probs.append(0.4)
        else:
            y_probs.append(0.2)
    return y_probs

if __name__ == "__main__":
    main()
