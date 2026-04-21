import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# a) Datensatz generieren
X, y = make_classification(
    n_samples=100,
    n_features=2,
    n_informative=2,
    n_redundant=0,
    random_state=1
)

# b) Trainings- und Testdaten aufteilen
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# c) Standardisierung
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# d) Modell trainieren (logistische Regression mit lbfgs-Solver)
model = LogisticRegression(solver='lbfgs', C=1.0)
model.fit(X_train_scaled, y_train)

# e) Genauigkeit berechnen
y_pred = model.predict(X_test_scaled)
accuracy = accuracy_score(y_test, y_pred)
print(f"Test-Genauigkeit: {accuracy:.2f}")


# f) Entscheidungsgrenze visualisieren
def plot_decision_boundary(X, y, model, title):
    h = 0.02  # Auflösung des Gitters
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(
        np.arange(x_min, x_max, h),
        np.arange(y_min, y_max, h)
    )
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    plt.contourf(xx, yy, Z, alpha=0.3)
    plt.scatter(X[:, 0], X[:, 1], c=y, edgecolors='k', cmap=plt.cm.Paired)
    plt.title(title)
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.show()


# Visualisierung mit Trainingsdaten
plot_decision_boundary(X_train_scaled, y_train, model, "Trainingsdaten mit Entscheidungsgrenze")

# Visualisierung mit Testdaten
plot_decision_boundary(X_test_scaled, y_test, model, "Testdaten mit Entscheidungsgrenze")