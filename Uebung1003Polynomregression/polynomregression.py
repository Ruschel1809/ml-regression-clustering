import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

# Zufällige Startwerte (damit du reproduzierbare Ergebnisse bekommst)
np.random.seed(0)

# 30 Werte für X im Bereich [-3, 3]
X = np.random.uniform(-3, 3, 30)
X = X.reshape(-1, 1)  # sklearn erwartet 2D-Arrays für X

# Rauschen hinzufügen (Normalverteilung mit Mittel=0, Std=1)
noise = np.random.normal(0, 1, X.shape)

# Zielwerte berechnen
y = 1 + 2*X + X**2 + noise

# Daten visualisieren
plt.scatter(X, y, color="blue", label="Datenpunkte")
plt.xlabel("X")
plt.ylabel("y")
plt.title("Zufällige Daten für Polynomregression")
plt.legend()
plt.show()

# Erzeuge Polynomfeatures 2. Grades
poly = PolynomialFeatures(degree=2, include_bias=False)
X_poly = poly.fit_transform(X)

# Lineare Regression trainieren
model = LinearRegression()
model.fit(X_poly, y)

# Ausgabe der gelernten Koeffizienten
print("Koeffizienten:", model.coef_)
print("Achsenabschnitt (Intercept):", model.intercept_)

#Ergebnisse visualisieren

# Gleichmäßig verteilte X-Werte für die Modellvorhersage
X_plot = np.linspace(-3, 3, 100).reshape(-1, 1)
X_plot_poly = poly.transform(X_plot)

# Vorhersagen mit dem Modell
y_pred = model.predict(X_plot_poly)

# Plot
plt.scatter(X, y, color="blue", label="Originaldaten")
plt.plot(X_plot, y_pred, color="red", linewidth=2, label="Polynomfit (Grad 2)")
plt.xlabel("X")
plt.ylabel("y")
plt.title("Polynomregression 2. Grades")
plt.legend()
plt.show()

