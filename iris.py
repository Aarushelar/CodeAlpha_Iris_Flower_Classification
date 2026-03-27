import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 1. Load Dataset

iris = load_iris()

df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['species'] = iris.target   # IMPORTANT FIX

print(df.head())

# 2. Visualization

# Pairplot (feature relationships)
sns.pairplot(df, hue='species')
plt.suptitle("Iris Feature Relationships", y=1.02)
plt.show()

# Correlation Heatmap
plt.figure(figsize=(6,4))
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.title("Feature Correlation Heatmap")
plt.show()

# 3. Split Data

X = df.drop('species', axis=1)
y = df['species']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 4. Train Model

model = LogisticRegression(max_iter=200)
model.fit(X_train, y_train)

# 5. Prediction

y_pred = model.predict(X_test)

# 6. Results

print("\n=== MODEL RESULTS ===")
print("Accuracy:", accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))

print("\nClassification Report:\n", classification_report(y_test, y_pred))

# 7. Confusion Matrix Visualization

plt.figure(figsize=(5,4))
sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, cmap='Blues')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# 8. Sample Prediction

sample = pd.DataFrame([[5.1, 3.5, 1.4, 0.2]], columns=X.columns)

prediction = model.predict(sample)

species_names = ['Setosa', 'Versicolor', 'Virginica']
print("\nPredicted Flower:", species_names[prediction[0]])

# 9. Conclusion

print("\nConclusion:")
print("Model successfully classifies iris flowers with high accuracy.")

species_names = ['Setosa', 'Versicolor', 'Virginica']
print("\nPredicted Flower:", species_names[prediction[0]])

# Conclusion
print("\nConclusion:")
print("Model successfully classifies iris flowers with high accuracy.")
