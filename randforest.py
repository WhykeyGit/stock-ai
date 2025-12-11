"""
randforest.py
Implements the Random Forest model for stock direction prediction.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def train_random_forest(features: pd.DataFrame):
    """
    Train and evaluate a Random Forest Classifier on prepared features.
    Args:
        features (pd.DataFrame): DataFrame containing predictors and 'target' column
    Returns:
        model (RandomForestClassifier): trained model
        metrics (dict): accuracy and evaluation metrics
    """

    # Split into input X and target y
    X = features.drop(columns=['target'])
    y = features['target']

    # Split chronologically (better for time-series)
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    
    for col in X_train.columns:
        min_val = X_train[col].min()
        max_val = X_train[col].max()
        mean_val = X_train[col].mean()
        std_val = X_train[col].std()
        unique_vals = X_train[col].nunique()
        
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    # Initialize Random Forest model
    rf = RandomForestClassifier(
        n_estimators=200,
        max_depth=50,
        min_samples_split=15,
        min_samples_leaf=1,
        max_features='sqrt',
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )

    # Fit model
    rf.fit(X_train, y_train)

    # Predictions
    y_pred = rf.predict(X_test)

    # Evaluation
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    matrix = confusion_matrix(y_test, y_pred)

    # Collect metrics
    metrics = {
        'accuracy': accuracy,
        'report': report,
        'confusion_matrix': matrix
    }

    return rf, metrics
