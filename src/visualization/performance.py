import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, accuracy_score, precision_score, recall_score, f1_score


def plot_confusion_matrices(y_test, y_pred_baseline, y_pred_knn, y_pred_tree) -> None:
    """Plot confusion matrices for all models."""
    conf_baseline = confusion_matrix(y_test, y_pred_baseline)
    conf_knn = confusion_matrix(y_test, y_pred_knn)
    conf_tree = confusion_matrix(y_test, y_pred_tree)

    fig, axes = plt.subplots(1, 3, figsize=(10, 4))
    sns.heatmap(conf_baseline, annot=True, fmt='d', cmap='Reds', ax=axes[0])
    axes[0].set_title('Gender Model')
    sns.heatmap(conf_knn, annot=True, fmt='d', cmap='Blues', ax=axes[1])
    axes[1].set_title('20-NN Model')
    sns.heatmap(conf_tree, annot=True, fmt='d', cmap='Greens', ax=axes[2])
    axes[2].set_title('Decision Tree Model')
    plt.tight_layout()
    plt.show()


def plot_performance_comparison(y_test, y_pred_baseline, y_pred_knn, y_pred_tree) -> None:
    """Create a bar chart comparing model metrics."""
    metrics = ['Accuracy', 'Precision', 'Recall', 'F1 Score']
    baseline_scores = [
        accuracy_score(y_test, y_pred_baseline),
        precision_score(y_test, y_pred_baseline, zero_division=0),
        recall_score(y_test, y_pred_baseline),
        f1_score(y_test, y_pred_baseline)
    ]
    knn_scores = [
        accuracy_score(y_test, y_pred_knn),
        precision_score(y_test, y_pred_knn),
        recall_score(y_test, y_pred_knn),
        f1_score(y_test, y_pred_knn)
    ]
    tree_scores = [
            accuracy_score(y_test, y_pred_tree),
            precision_score(y_test, y_pred_tree),
            recall_score(y_test, y_pred_tree),
            f1_score(y_test, y_pred_tree)
        ]
    df = pd.DataFrame({'Metric': metrics, 'k-NN': knn_scores, 'Gender Model': baseline_scores, 'Decision Tree': tree_scores})
    df.plot(x='Metric', kind='bar', figsize=(8, 5))
    plt.ylim(0, 1)
    plt.title('Model Performance Comparison')
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    from src.data.load_data import load_dataset
    from src.data.preprocess import clean_dataset
    from src.models.train_model import split_data
    from src.features.build_features import build_features_dataset
    from src.data.encode_data import encode_dataset
    from src.models.knn_model import train_knn_model
    from src.models.dumb_model import train_dumb_model
    from src.models.decision_tree_model import train_decision_tree_model
    from src.utils.helper_functions import predict_proba_gender

    raw = load_dataset("data/raw/train.csv")
    raw_test = load_dataset("data/raw/test.csv")
    clean = clean_dataset(raw)
    clean_test = clean_dataset(raw_test)
    X_train, X_val, X_test, y_train, y_val = split_data(clean, clean_test)
    X_train_transformed, X_val_transformed, X_test_transformed = build_features_dataset(X_train, X_val, X_test)
    X_train_final, X_val_final, X_test_final = encode_dataset(X_train_transformed, X_val_transformed, X_test_transformed)
    gender_model = train_dumb_model(X_val_transformed)
    knn_model = train_knn_model(X_train_final, y_train)
    decision_tree_model = train_decision_tree_model(X_train_final, y_train)
    y_val_pred_dumb = gender_model 
    y_val_pred_knn = knn_model.predict(X_val_final)
    y_val_pred_decision_tree = decision_tree_model.predict(X_val_final)

    val_prob_dumb = predict_proba_gender(X_val_final, X_train)
    val_prob_knn = knn_model.predict_proba(X_val_final)[:, 1]
    val_prob_decision_tree = decision_tree_model.predict_proba(X_val_final)[:, 1]

    plot_confusion_matrices(y_val, y_val_pred_dumb, y_val_pred_knn, y_val_pred_decision_tree)
    plot_performance_comparison(y_val, y_val_pred_dumb, y_val_pred_knn, y_val_pred_decision_tree)
    
