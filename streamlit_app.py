# streamlit_app.py
import streamlit as st

# Streamlit page settings
st.set_page_config(page_title="Smart Medical Diagnosis AI", layout="wide")

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
import altair as alt
from decision_tree import build_tree, diagnose, export_tree_to_dot, train_sklearn_tree, visualize_sklearn_tree
from model_evaluation import evaluate_model
import os

# Load data
@st.cache_data
def load_data():
    # Check if processed data exists, otherwise use original
    if os.path.exists("dataset_processed.csv"):
        return pd.read_csv("dataset_processed.csv")
    else:
        # If processed dataset doesn't exist, preprocess it first
        from data_preprocessing import preprocess_data
        df = preprocess_data()
        return df

df = load_data()
symptoms = list(df.columns[1:])

# Initialize session state
if 'tree' not in st.session_state:
    st.session_state.tree = build_tree(df, symptoms)

# Inject custom style
st.markdown(
    """
    <style>
    .main {
        background-color: #f0f6f7;
        font-family: 'Segoe UI', sans-serif;
    }
    h1, h2 {
        color: #005a87;
    }
    .stButton>button {
        background-color: #0b6e99;
        color: white;
        font-weight: bold;
        border-radius: 10px;
    }
    .diagnosis-box {
        background-color: #e1f5fe;
        padding: 20px;
        border-radius: 15px;
        margin-top: 20px;
        border: 2px solid #0b6e99;
    }
    .metrics-container {
        background-color: #f1f8e9;
        padding: 15px;
        border-radius: 10px;
        margin: 10px 0;
    }
    .symptoms-chart {
        margin-top: 20px;
    }
    /* Two column layout */
    .column {
        float: left;
        width: 48%;
        padding: 10px;
    }
    .row:after {
        content: "";
        display: table;
        clear: both;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# Sidebar
with st.sidebar:
    st.image("https://img.icons8.com/color/96/000000/medical-doctor.png", width=100)
    st.title("Navigation")
    page = st.radio("Go to", ["Diagnosis", "Data Explorer", "About AI Model", "Model Evaluation"])

# Diagnosis Page
if page == "Diagnosis":
    st.title("🧠 Smart Medical Diagnosis AI")
    st.subheader("Identify possible illnesses based on your symptoms")
    
    # Create symptom input form
    with st.form("symptom_form"):
        st.subheader("🔍 Select Your Symptoms")
        
        # Create columns for better layout
        cols = st.columns(3)
        user_input = {}
        
        for i, symptom in enumerate(symptoms):
            with cols[i % 3]:
                user_input[symptom] = st.selectbox(
                    f"{symptom}", ["No", "Mild", "Yes"],
                    key=f"symptom_{symptom}"
                )
        
        submit_button = st.form_submit_button("🩺 Diagnose Me")
    
    # Process diagnosis when form is submitted
    if submit_button:
        result, path = diagnose(st.session_state.tree, user_input)
        
        # Display result
        st.markdown(f"<div class='diagnosis-box'><h2>🧾 Diagnosis Result: {result}</h2></div>", unsafe_allow_html=True)
        
        # Find similar diseases
        symptom_values = []
        for symptom in symptoms:
            value = 2 if user_input[symptom] == "Yes" else 1 if user_input[symptom] == "Mild" else 0
            symptom_values.append(value)
        
        # Convert the dataframe to numeric values for similarity calculation
        df_numeric = df.copy()
        for symptom in symptoms:
            df_numeric[symptom] = df_numeric[symptom].replace({"Yes": 2, "Mild": 1, "No": 0})
        
        # Calculate similarity scores
        similarities = []
        for _, row in df_numeric.iterrows():
            disease = row["Disease"]
            symptoms_vector = row[symptoms].values
            similarity = 1 - np.mean(np.abs(np.array(symptom_values) - symptoms_vector) / 2)
            similarities.append((disease, similarity))
        
        # Sort by similarity
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        # Display top 5 most similar diseases
        st.subheader("Differential Diagnosis")
        st.markdown("Based on your symptoms, these are the most likely conditions:")
        
        # Display as a chart
        differential_df = pd.DataFrame(similarities[:5], columns=["Disease", "Probability"])
        
        chart = alt.Chart(differential_df).mark_bar().encode(
            x=alt.X('Probability:Q', scale=alt.Scale(domain=[0, 1])),
            y=alt.Y('Disease:N', sort='-x'),
            color=alt.Color('Probability:Q', scale=alt.Scale(scheme='blues'))
        ).properties(
            height=200
        )
        
        st.altair_chart(chart, use_container_width=True)
        
        # Display diagnosis path
        st.subheader("Diagnostic Path")
        st.markdown("The AI followed this reasoning path:")
        
        for i, step in enumerate(path):
            if "->" in step:
                parts = step.split(" -> ")
                if len(parts) == 2:
                    st.markdown(f"{i+1}. If **{parts[0]}** then consider **{parts[1]}**")
                else:
                    st.markdown(f"{i+1}. {step}")
            else:
                st.markdown(f"{i+1}. Check for **{step}**")
        
        # Display selected symptoms summary
        st.subheader("Your Symptom Profile")
        
        # Create dataframe of symptoms
        symptoms_df = pd.DataFrame({
            'Symptom': list(user_input.keys()),
            'Status': list(user_input.values())
        })
        
        # Only show symptoms that are not "No"
        active_symptoms = symptoms_df[symptoms_df['Status'] != "No"]
        
        if not active_symptoms.empty:
            # Convert 'Status' column to string type
            active_symptoms['Status'] = active_symptoms['Status'].astype(str)

            # Create a color map
            color_map = {"Yes": "#ff6b6b", "Mild": "#ffd166"}

            # Create the chart
            try:
                symptom_chart = alt.Chart(active_symptoms).mark_bar().encode(
                    x=alt.X('Status:N', title='Severity'),
                    y=alt.Y('Symptom:N', sort='-x', title=''),
                    color=alt.Color('Status:N', scale=alt.Scale(domain=list(color_map.keys()),
                                                                range=list(color_map.values()))),
                    tooltip=['Symptom', 'Status']
                ).properties(
                    title='Your Active Symptoms',
                    width=600
                )

                st.altair_chart(symptom_chart, use_container_width=True)
            except Exception as e:
                st.error(f"Error creating symptom chart: {e}")
        else:
            st.info("No active symptoms selected.")

# Data Explorer Page
elif page == "Data Explorer":
    st.title("📊 Medical Data Explorer")
    
    tab1, tab2, tab3 = st.tabs(["Disease Overview", "Symptom Analysis", "Disease Correlations"])
    
    with tab1:
        st.header("Disease Distribution")
        disease_counts = df['Disease'].value_counts()
        
        # Plot disease distribution
        fig, ax = plt.subplots(figsize=(10, 8))
        disease_counts.plot(kind='barh', ax=ax)
        plt.title('Number of Diseases in Dataset')
        plt.xlabel('Count')
        plt.ylabel('Disease')
        st.pyplot(fig)
        
    with tab2:
        st.header("Symptom Prevalence")
        
        # Calculate symptom prevalence
        symptom_counts = {}
        for symptom in symptoms:
            symptom_counts[symptom] = (df[symptom] == 'Yes').sum()
        
        symptom_df = pd.DataFrame({
            'Symptom': list(symptom_counts.keys()),
            'Count': list(symptom_counts.values())
        }).sort_values('Count', ascending=False)
        
        # Plot symptom prevalence
        fig, ax = plt.subplots(figsize=(10, 8))
        sns.barplot(data=symptom_df, x='Count', y='Symptom', ax=ax)
        plt.title('Symptom Prevalence in Dataset')
        plt.xlabel('Count of Yes')
        plt.ylabel('Symptom')
        st.pyplot(fig)
        
    with tab3:
        st.header("Disease-Symptom Heatmap")
        
        # Create a heatmap of diseases and symptoms
        pivot_df = pd.pivot_table(
            df, 
            index='Disease', 
            values=symptoms,
            aggfunc=lambda x: 1 if 'Yes' in x.values else 0
        )
        
        fig, ax = plt.subplots(figsize=(12, 10))
        sns.heatmap(pivot_df, cmap='YlGnBu', ax=ax)
        plt.title('Disease-Symptom Relationships')
        plt.xticks(rotation=45, ha='right')
        st.pyplot(fig)

# Model Evaluation Page
elif page == "Model Evaluation":
    st.title("📈 Model Evaluation")
    
    if st.button("Run Model Evaluation"):
        with st.spinner("Evaluating model performance..."):
            # Check if processed dataset exists
            if not os.path.exists("dataset_processed.csv"):
                st.warning("Processed dataset not found. Running preprocessing...")
                from data_preprocessing import preprocess_data
                preprocess_data()
            
            # Run evaluation
            metrics = evaluate_model()
            
            # Display metrics
            st.subheader("Performance Metrics")
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric("Accuracy", f"{metrics['accuracy']:.4f}")
            with col2:
                st.metric("Precision", f"{metrics['precision']:.4f}")
            with col3:
                st.metric("Recall", f"{metrics['recall']:.4f}")
            with col4:
                st.metric("F1 Score", f"{metrics['f1']:.4f}")
            
            # Display confusion matrix
            if os.path.exists("confusion_matrix.png"):
                st.subheader("Confusion Matrix")
                st.image("confusion_matrix.png")
            
            st.success("Evaluation complete!")

# About AI Model Page
else:
    st.title("🤖 About the AI Diagnostic Model")
    
    st.header("How it Works")
    st.write("""
    This AI diagnostic system uses a decision tree algorithm to identify potential diseases based on symptoms. 
    The system works as follows:
    
    1. **Information Collection**: The AI collects information about your symptoms
    2. **Decision Tree Analysis**: It traverses a decision tree that was built from medical data
    3. **Probability Calculation**: It calculates the likelihood of different diseases
    4. **Diagnosis Generation**: It provides a primary diagnosis and differential diagnoses
    """)
    
    st.header("Model Performance")
    st.write("""
    The model uses information gain to determine the most important symptoms to ask about. 
    This allows it to make efficient decisions with minimal questions.
    """)
    
    # Option to view the decision tree
    if st.button("View Decision Tree Structure"):
        # Generate the decision tree visualization
        export_tree_to_dot(st.session_state.tree)
        
        st.subheader("Decision Tree Visualization")
        st.write("This is a simplified visualization of the decision tree used by the AI:")
        
        # Display a simple version of the tree
        tree_structure = []
        
        def traverse_tree(node, depth=0):
            tree_structure.append((depth, node.name))
            for child in node.children:
                traverse_tree(child, depth + 1)
        
        traverse_tree(st.session_state.tree)
        
        for depth, name in tree_structure[:20]:  # Show only first 20 nodes
            st.text("  " * depth + f"└─ {name}")
        
        if len(tree_structure) > 20:
            st.text("... (tree continues)")
    
    st.header("Limitations")
    st.write("""
    It's important to understand the limitations of this system:
    
    - This is not a substitute for professional medical advice
    - The system is based on a simplified dataset
    - It does not take into account medical history or other factors
    - Always consult with a healthcare professional for proper diagnosis
    """)
    
    st.header("Data Sources")
    st.write("""
    The model is trained on a dataset containing relationships between diseases and symptoms.
    The dataset has been simplified for educational purposes and may not represent the full
    complexity of medical diagnosis.
    """)
