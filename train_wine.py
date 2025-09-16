# train_wine.py

import pandas as pd
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
import joblib

# 1. Load the Wine dataset
wine = load_wine()
X = wine.data
y = wine.target
feature_names = wine.feature_names
target_names = wine.target_names

print("Wine dataset loaded.")
print(f"Features: {feature_names}")
print(f"Number of samples: {X.shape[0]}, Number of features: {X.shape[1]}")

# 2. Split the data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# 3. Create a Pipeline with StandardScaler, PCA, and RandomForestClassifier
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('pca', PCA()),
    ('clf', RandomForestClassifier(random_state=42))
])

# 4. Define the hyperparameter grid for GridSearchCV
# Note the syntax: 'step_name__parameter_name'
param_grid = {
    'pca__n_components': [2, 5, 10],
    'clf__n_estimators': [50, 100],
    'clf__max_depth': [3, 5, None]
}

# 5. Apply GridSearchCV
print("\nStarting GridSearchCV... This may take a moment.")
grid_search = GridSearchCV(pipeline, param_grid, cv=5, n_jobs=-1, verbose=1)
grid_search.fit(X_train, y_train)

# 6. Report the best parameters and accuracy
print("\n--- Grid Search Results ---")
print(f"Best parameters found: {grid_search.best_params_}")

# Evaluate the best model on the test data
best_model = grid_search.best_estimator_
y_pred = best_model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"\nAccuracy on test data with best model: {accuracy:.4f}")

# 7. Save the best pipeline and other necessary objects
joblib.dump(best_model, 'wine_pipeline.pkl')
joblib.dump(feature_names, 'wine_feature_names.pkl')
joblib.dump(target_names, 'wine_target_names.pkl')
print("\nBest pipeline and metadata saved successfully.")