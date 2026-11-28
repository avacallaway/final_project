from src.data.load_data import load_dataset
from src.data.preprocess import clean_dataset
from src.data.encode_data import encode_dataset
from src.visualization.eda import plot_eda
from src.models.train_model import split_data, plot_roc_curve
from src.features.build_features import build_features_dataset
from src.models.knn_model import train_knn_model
from src.models.dumb_model import train_dumb_model
from src.models.decision_tree_model import train_decision_tree_model
from src.utils.helper_functions import predict_proba_gender
from src.visualization.performance import (
   plot_confusion_matrices,
   plot_performance_comparison,
)
import pandas as pd 

#For visualization
import matplotlib.pyplot as plt
import seaborn as sns


def main() -> None:
    print("---Loading data...")
    raw_df = load_dataset("data/raw/train.csv")
    test_df = load_dataset("data/raw/test.csv")

    
    # Print shape of the raw dataset
    print(f"Raw dataset shape: {raw_df.shape}")

    print("---Cleaning data...")
    clean_df = clean_dataset(raw_df)
    clean_test_df = clean_dataset(test_df)

    print(f"Cleaned raw dataset shape: {clean_df.shape}")
    print(f"Cleaned test dataset shape: {clean_test_df.shape}")

    print("---Creating EDA visuals...")
    plot_eda(clean_df)

    print("---Splitting data...")
    X_train, X_val, X_test, y_train, y_val = split_data(clean_df, clean_test_df)

    print("---Building features...")
    X_train_transformed, X_val_transformed, X_test_transformed = build_features_dataset(X_train, X_val, X_test)
    
    #This is done after cleaning so that visuals will be based off original data
    print("---One Hot Encoding...")
    X_train_final, X_val_final, X_test_final = encode_dataset(X_train_transformed, X_val_transformed, X_test_transformed)
    

    print("---Training models...")
    gender_model = train_dumb_model(X_val_transformed)
    knn_model = train_knn_model(X_train_final, y_train)
    decision_tree_model = train_decision_tree_model(X_train_final, y_train)

    print("---Evaluating on validation set...")
    y_val_pred_dumb = gender_model 
    y_val_pred_knn = knn_model.predict(X_val_final)
    y_val_pred_decision_tree = decision_tree_model.predict(X_val_final)

    val_prob_dumb = predict_proba_gender(X_val_final, X_train)
    val_prob_knn = knn_model.predict_proba(X_val_final)[:, 1]
    val_prob_decision_tree = decision_tree_model.predict_proba(X_val_final)[:, 1]

    print("---Comparing Models...")
    plot_confusion_matrices(y_val, y_val_pred_dumb, y_val_pred_knn, y_val_pred_decision_tree)
    plot_performance_comparison(y_val, y_val_pred_dumb, y_val_pred_knn, y_val_pred_decision_tree)

    auc_dumb, auc_knn, auc_tree = plot_roc_curve(y_val, val_prob_dumb, val_prob_knn, val_prob_decision_tree, ["Gender Model", "20-NN Model", "Decision Tree Model"])
   
    if auc_tree >= auc_knn:
        if auc_tree >= auc_dumb:
            best_model = decision_tree_model
            best_label = "Decision Tree"
        else:
            best_model = gender_model
            best_label = "Baseline Gender Model"
    else: 
        if auc_knn >= auc_dumb:
            best_model = knn_model
            best_label = "20-NN"
        else:
            best_model = gender_model
            best_label = "Baseline Gender Model"

    print(f"---Testing best model ({best_label})...")
    y_test_pred = best_model.predict(X_test_final)
    test_prob = best_model.predict_proba(X_test_final)[:, 1]

    customer_ids = X_test["CustomerID"]
    predicted_df = pd.DataFrame({
    "CustomerID": customer_ids,
    "Churn": test_prob
    })

    print(f"---Outputting best model predictions to csv...")
    processed_path = "data/processed/prediction.csv"
    predicted_df.to_csv(processed_path, index=False)
    print(f"Predictions saved to {processed_path}")

    print("Done.")


if __name__ == "__main__":
    main()
