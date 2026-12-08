
# ==========================================
# PROJECT 2: IRIS FLOWER CLASSIFICATION
# Algorithm: K-Nearest Neighbors (KNN)
# ==========================================

import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report,
    f1_score,
    ConfusionMatrixDisplay
)

# STEP 1: LOAD THE IRIS DATASET

iris = load_iris()

X = iris.data
y = iris.target

print("====================================")
print("     IRIS FLOWER CLASSIFICATION")
print("====================================")

print("\nDataset Shape:", X.shape)
print("\nFlower Categories:", iris.target_names)
print("\nFeature Names:", iris.feature_names)

# STEP 2: UNDERSTAND THE DATASET

df = pd.DataFrame(X, columns=iris.feature_names)

df["Flower Type"] = [
    iris.target_names[i] for i in y
]

print("\nFirst Five Records:")
print(df.head())

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

# STEP 3: SPLIT DATA INTO TRAINING AND TESTING

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))

# STEP 4: FIND THE BEST K VALUE

k_values = range(1, 21)
error_rates = []

print("\nFinding the Best K Value...")

for k in k_values:

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=k))
    ])

    scores = cross_val_score(
        pipeline,
        X_train,
        y_train,
        cv=5,
        scoring="accuracy"
    )

    error_rate = 1 - scores.mean()

    error_rates.append(error_rate)

# Find K with minimum cross-validation error

best_k = list(k_values)[error_rates.index(min(error_rates))]

print("\nBest K Value:", best_k)
print("Minimum Cross-Validation Error:",
      round(min(error_rates), 4))

# STEP 5: DISPLAY ERROR RATE GRAPH

plt.figure(figsize=(9, 5))

plt.plot(
    list(k_values),
    error_rates,
    marker="o"
)

plt.xlabel("K Value")
plt.ylabel("Error Rate")
plt.title("KNN Error Rate Graph")

plt.xticks(list(k_values))
plt.grid(True)

plt.tight_layout()
plt.show()

# STEP 6: FEATURE SCALING AND KNN MODEL

model = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier(n_neighbors=best_k))
])

# STEP 7: TRAIN THE MODEL

model.fit(X_train, y_train)

print("\nModel Training Completed Successfully!")

# STEP 8: MAKE PREDICTIONS

y_pred = model.predict(X_test)

# STEP 9: CALCULATE ACCURACY

accuracy = accuracy_score(y_test, y_pred)

print("\n====================================")
print("           MODEL RESULTS")
print("====================================")

print("\nModel Accuracy:",
      round(accuracy * 100, 2), "%")

# STEP 10: CALCULATE F1 SCORE

f1 = f1_score(
    y_test,
    y_pred,
    average="weighted"
)

print("Weighted F1 Score:", round(f1, 4))

# STEP 11: CLASSIFICATION REPORT

print("\nClassification Report:")

print(
    classification_report(
        y_test,
        y_pred,
        target_names=iris.target_names
    )
)

# STEP 12: CONFUSION MATRIX

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=iris.target_names
)

display.plot(cmap="Blues")

plt.title("Iris Flower Classification")
plt.tight_layout()
plt.show()

# STEP 13: PREDICT A NEW FLOWER

# Measurements:
# Sepal Length = 5.1
# Sepal Width  = 3.5
# Petal Length = 1.4
# Petal Width  = 0.2

new_flower = [[5.1, 3.5, 1.4, 0.2]]

prediction = model.predict(new_flower)

print("\n====================================")
print("       NEW FLOWER PREDICTION")
print("====================================")

print(
    "Predicted Flower:",
    iris.target_names[prediction[0]]
)

print("\nProject Executed Successfully!")

print("====================================")
