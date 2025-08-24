# decision_tree.py
import pandas as pd
import numpy as np
from anytree import Node, RenderTree
from sklearn.tree import DecisionTreeClassifier
from sklearn import tree
import graphviz

def calculate_information_gain(df, symptom):
    """Calculate information gain for a symptom"""
    # Calculate entropy of the dataset
    disease_counts = df['Disease'].value_counts()
    total = len(df)
    entropy = 0
    for count in disease_counts:
        p = count / total
        entropy -= p * np.log2(p)
    
    # Calculate conditional entropy
    conditional_entropy = 0
    for value in ['Yes', 'No', 'Mild']:
        subset = df[df[symptom] == value]
        if len(subset) == 0:
            continue
        subset_entropy = 0
        subset_counts = subset['Disease'].value_counts()
        subset_total = len(subset)
        for count in subset_counts:
            p = count / subset_total
            subset_entropy -= p * np.log2(p)
        conditional_entropy += (len(subset) / total) * subset_entropy
    
    # Information gain is the reduction in entropy
    return entropy - conditional_entropy

def build_tree(df, symptoms, parent_value=None):
    """Build a decision tree for disease diagnosis using information gain"""
    if len(df["Disease"].unique()) == 1:
        disease = df["Disease"].iloc[0]
        return Node(disease)

    if not symptoms:
        most_common = df["Disease"].mode()[0]
        return Node(most_common)

    # Use information gain to find the best symptom to split on
    best_gain = -1
    best_symptom = None
    for symptom in symptoms:
        gain = calculate_information_gain(df, symptom)
        if gain > best_gain:
            best_gain = gain
            best_symptom = symptom
    
    if best_symptom is None:
        most_common = df["Disease"].mode()[0]
        return Node(most_common)
    
    # Create node for the best symptom
    name = f"{best_symptom}"
    if parent_value:
        name = f"{parent_value} -> {name}"
    root = Node(name)
    
    # Create branches for each value of the symptom
    for value in ['Yes', 'No', 'Mild']:
        subset = df[df[best_symptom] == value]
        if subset.empty:
            continue
        
        # Recursively build the tree
        remaining_symptoms = [s for s in symptoms if s != best_symptom]
        node_value = f"{value}"
        
        # If subset has only one disease, create a leaf node
        if len(subset["Disease"].unique()) == 1:
            child = Node(f"{node_value} -> {subset['Disease'].iloc[0]}")
        else:
            child = build_tree(subset, remaining_symptoms, node_value)
        
        root.children += (child,)
    
    return root

def diagnose(tree, user_input):
    """Diagnose a disease based on user input and the decision tree"""
    current = tree
    path = []
    
    while current.children:
        path.append(current.name)
        symptom = current.name.split(" -> ")[-1]
        answer = user_input.get(symptom, "No")
        
        # Look for a matching child node
        match = None
        for child in current.children:
            if child.name.startswith(f"{answer} ->"):
                match = child
                break
        
        if match:
            current = match
        elif current.children:
            # Default to first child if no match found
            current = current.children[0]
    
    path.append(current.name)
    result = current.name.split(" -> ")[-1]
    return result, path

def export_tree_to_dot(tree, filename="tree.dot"):
    """Export the decision tree to DOT format for visualization"""
    with open(filename, "w", encoding="utf-8") as f:
        f.write("digraph G {\n")
        f.write("node [shape=box, style=filled, color=lightblue];\n")
        
        def recurse(node):
            node_name = node.name.split(" -> ")[-1]
            node_id = str(id(node))
            f.write(f'"{node_id}" [label="{node_name}"];\n')
            
            for child in node.children:
                child_name = child.name.split(" -> ")[-1]
                edge_label = child.name.split(" -> ")[0]
                child_id = str(id(child))
                f.write(f'"{node_id}" -> "{child_id}" [label="{edge_label}"];\n')
                recurse(child)
                
        recurse(tree)
        f.write("}\n")
    return filename

def print_tree(tree, prefix=""):
    """Print the decision tree in a readable format"""
    print(prefix + tree.name)
    for child in tree.children:
        print_tree(child, prefix + "  ")

def train_sklearn_tree(df, symptoms):
    """Train a scikit-learn decision tree classifier"""
    X = df[symptoms].replace({'Yes': 2, 'Mild': 1, 'No': 0})
    y = df['Disease']
    
    clf = DecisionTreeClassifier(random_state=42)
    clf.fit(X, y)
    
    return clf, X.columns

def visualize_sklearn_tree(clf, feature_names, class_names, filename="sklearn_tree"):
    """Visualize the scikit-learn decision tree"""
    dot_data = tree.export_graphviz(
        clf,
        out_file=None,
        feature_names=feature_names,
        class_names=class_names,
        filled=True,
        rounded=True,
        special_characters=True
    )
    graph = graphviz.Source(dot_data)
    graph.render(filename)
    return filename + ".pdf"
