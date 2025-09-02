
"""
Mini-Práctica 
Tarea Semana 5
Particiapción
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris, load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.metrics import accuracy_score, confusion_matrix, mean_absolute_error, mean_squared_error

# ===============================
# Opción A — Clasificación (Iris)
# ===============================
print("=== CLASIFICACIÓN (Iris) ===")

# Objetivo: predecir la especie de iris a partir de medidas de la flor
iris = load_iris(as_frame=True)
X, y = iris.data, iris.target

# EDA mínimo
print("Shape:", X.shape)
print(X.describe().head())
print(y.value_counts())
X.hist(figsize=(10, 6))
plt.show()

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Baseline: DummyClassifier
dummy_clf = DummyClassifier(strategy="most_frequent")
dummy_clf.fit(X_train, y_train)
y_pred_dummy = dummy_clf.predict(X_test)
acc_dummy = accuracy_score(y_test, y_pred_dummy)
print("\nBaseline (DummyClassifier) Accuracy:", acc_dummy)

# Modelo: LogisticRegression en pipeline con StandardScaler
pipe_clf = Pipeline([
    ("scaler", StandardScaler()),
    ("lr", LogisticRegression(max_iter=200))
])
pipe_clf.fit(X_train, y_train)
y_pred_lr = pipe_clf.predict(X_test)
acc_lr = accuracy_score(y_test, y_pred_lr)
cm_lr = confusion_matrix(y_test, y_pred_lr)

print("Modelo (LogisticRegression) Accuracy:", acc_lr)
print("Matriz de confusión:\n", cm_lr)

# ===============================
# Opción B — Regresión (Diabetes)
# ===============================
print("\n=== REGRESIÓN (Diabetes) ===")

# Objetivo: predecir la progresión de la enfermedad en pacientes con diabetes
diabetes = load_diabetes(as_frame=True)
X, y = diabetes.data, diabetes.target

# EDA mínimo
print("Shape:", X.shape)
print(X.describe().head())
print(y.describe())
X.hist(figsize=(10, 6))
plt.show()

# Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Baseline: DummyRegressor
dummy_reg = DummyRegressor(strategy="mean")
dummy_reg.fit(X_train, y_train)
y_pred_dummy = dummy_reg.predict(X_test)
mae_dummy = mean_absolute_error(y_test, y_pred_dummy)
rmse_dummy = np.sqrt(mean_squared_error(y_test, y_pred_dummy))
print("\nBaseline (DummyRegressor) -> MAE:", mae_dummy, "RMSE:", rmse_dummy)

# Modelo: Ridge Regresion
ridge = Ridge(alpha=1.0)
ridge.fit(X_train, y_train)
y_pred_ridge = ridge.predict(X_test)
mae_ridge = mean_absolute_error(y_test, y_pred_ridge)
rmse_ridge = np.sqrt(mean_squared_error(y_test, y_pred_ridge))
print("Modelo (Ridge) -> MAE:", mae_ridge, "RMSE:", rmse_ridge)
