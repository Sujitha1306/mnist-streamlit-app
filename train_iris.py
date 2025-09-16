# train_iris.py

import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score
import joblib

# 1. Load the Iris dataset
iris = load_iris()
X = iris.data
y = iris.target
target_names = iris.target_names

# Create a DataFrame for better visualization (optional)
df = pd.DataFrame(X, columns=iris.feature_names)
df['species'] = y

print("Dataset loaded successfully.")
print("Dataset shape:", df.shape)
print("\nFirst 5 rows of the dataset:")
print(df.head())

# 2. Split the dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
print(f"\nTraining set size: {X_train.shape[0]} samples")
print(f"Test set size: {X_test.shape[0]} samples")

# 3. Create a Pipeline
# The pipeline standardizes the data and then trains a logistic regression model.
pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('clf', LogisticRegression(random_state=42))
])

# 4. Train and evaluate the pipeline
pipeline.fit(X_train, y_train)
print("\nPipeline trained successfully.")

# Evaluate on the test set
y_pred = pipeline.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy on test set: {accuracy:.4f}")

# 5. Save the trained pipeline and target names
joblib.dump(pipeline, 'iris_pipeline.pkl')
joblib.dump(target_names, 'iris_target_names.pkl')
print("\nTrained pipeline and target names saved successfully as 'iris_pipeline.pkl' and 'iris_target_names.pkl'.")