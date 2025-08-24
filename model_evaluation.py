# model_evaluation.py
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from decision_tree import train_sklearn_tree
import matplotlib.pyplot as plt
import seaborn as sns

def evaluate_model(file_path="dataset_processed.csv"):
    """
    Evaluate the model performance using standard metrics
    """
    # Load the processed dataset
    df = pd.read_csv(file_path)
    
    # Get features and target
    symptoms = list(df.columns[1:])
    X = df[symptoms].replace({'Yes': 2, 'Mild': 1, 'No': 0})
    y = df['Disease']
    
    # Split the data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    
    # Train the model
    clf, feature_names = train_sklearn_tree(pd.concat([X_train, y_train], axis=1), symptoms)
    
    # Make predictions
    y_pred = clf.predict(X_test)
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    
    # Create confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    
    # Display results
    print(f"Model Evaluation Results:")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    
    # Plot confusion matrix
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.savefig("confusion_matrix.png")
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'model': clf
    }

if __name__ == "__main__":
    metrics = evaluate_model()
    print("Model evaluation complete!")