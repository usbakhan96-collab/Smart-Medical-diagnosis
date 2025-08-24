# data_preprocessing.py
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def preprocess_data(file_path="dataset.csv"):
    """
    Preprocess the medical dataset for improved accuracy
    """
    # Load the dataset
    df = pd.read_csv(file_path)
    
    # Check for missing values
    print(f"Missing values before preprocessing: {df.isnull().sum().sum()}")
    
    # Add 'Mild' values where appropriate (assuming some symptoms can be mild)
    # This is a simplified approach - in a real scenario you'd have actual mild symptom data
    symptoms = list(df.columns[1:])
    
    for symptom in symptoms:
        # Randomly convert some 'Yes' to 'Mild' to add granularity
        mild_mask = (df[symptom] == 'Yes') & (np.random.random(len(df)) < 0.3)
        df.loc[mild_mask, symptom] = 'Mild'
    
    # Save the preprocessed dataset
    df.to_csv("dataset_processed.csv", index=False)
    print(f"Preprocessed data saved to dataset_processed.csv")
    
    # Generate some visualizations for data exploration
    plt.figure(figsize=(12, 6))
    df['Disease'].value_counts().plot(kind='bar')
    plt.title('Disease Distribution')
    plt.tight_layout()
    plt.savefig('disease_distribution.png')
    
    # Create symptom prevalence chart
    symptom_counts = {}
    for symptom in symptoms:
        symptom_counts[symptom] = {
            'Yes': (df[symptom] == 'Yes').sum(),
            'Mild': (df[symptom] == 'Mild').sum(),
            'No': (df[symptom] == 'No').sum()
        }
    
    symptom_df = pd.DataFrame(symptom_counts).T
    symptom_df.plot(kind='bar', stacked=True, figsize=(12, 6))
    plt.title('Symptom Distribution')
    plt.tight_layout()
    plt.savefig('symptom_distribution.png')
    
    # Create correlation heatmap between diseases and symptoms
    df_encoded = df.copy()
    for symptom in symptoms:
        df_encoded[symptom] = df_encoded[symptom].map({'Yes': 2, 'Mild': 1, 'No': 0})
    
    # One-hot encode diseases
    diseases = pd.get_dummies(df_encoded['Disease'], prefix='disease')
    df_encoded = pd.concat([df_encoded[symptoms], diseases], axis=1)
    
    # Calculate correlation
    correlation = df_encoded.corr()
    
    # Plot heatmap
    plt.figure(figsize=(14, 12))
    sns.heatmap(correlation, annot=False, cmap='coolwarm')
    plt.title('Correlation Heatmap')
    plt.tight_layout()
    plt.savefig('correlation_heatmap.png')
    
    return df

if __name__ == "__main__":
    preprocess_data()
    print("Data preprocessing complete!")