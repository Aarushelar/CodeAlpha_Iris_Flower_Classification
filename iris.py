# IRIS FLOWER CLASSIFICATION (FINAL VERSION)

import pandas as pd
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Load dataset
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['species'] = iris.target

# Split data
X = df.drop('species', axis=1)
y = df['species']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

# Predict
y_pred = model.predict(X_test)

# Results
print("\n=== MODEL RESULTS ===")
print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

print("\nClassification Report:\n", classification_report(y_test, y_pred))

# FIXED SAMPLE (NO WARNING)
sample = pd.DataFrame([[5.1, 3.5, 1.4, 0.2]], columns=X.columns)

prediction = model.predict(sample)

species_names = ['Setosa', 'Versicolor', 'Virginica']
print("\nPredicted Flower:", species_names[prediction[0]])

# Conclusion
print("\nConclusion:")
print("Model successfully classifies iris flowers with high accuracy.")
