import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler

# Datensatz
X = np.array([5, 4, 6, 3, 7]).reshape(-1, 1)  # Anzahl Zimmer
y = np.array([300, 250, 350, 200, 400]).reshape(-1, 1)  # Preis in Tsd. Euro

# Standardisierung
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Hyperparameter
alpha = 0.1  # Lernrate
iterations = 100
m = len(X_scaled)  # Anzahl der Datenpunkte

# Parameter initialisieren
w = 0
b = 0

# Liste zur Speicherung der Kosten
cost_history = []

# Gradientenabstieg
for i in range(iterations):
    # Vorhersage
    y_pred = w * X_scaled + b

    # Fehler
    error = y_pred - y

    # Gradienten berechnen
    dw = (2 / m) * np.sum(error * X_scaled)
    db = (2 / m) * np.sum(error)

    # Parameter aktualisieren
    w = w - alpha * dw
    b = b - alpha * db

    # Kosten speichern
    cost = (1 / m) * np.sum(error ** 2)
    cost_history.append(cost)

# Kostenfunktion visualisieren
# Wir erwarten, dass die Kosten mit jeder Iteration sinken, bis sie sich stabilisieren.
plt.plot(range(iterations), cost_history, color='blue')
plt.xlabel("Iteration")
plt.ylabel("Kosten (MSE)")
plt.title("Kostenfunktion über Iterationen")
plt.show()

# Modell visualisieren
# Vorhersage mit finalem w und b
y_pred_final = w * X_scaled + b

plt.scatter(X, y, color='red', label='Echte Daten')
plt.plot(X, y_pred_final, color='blue', label='Lineare Regression')
plt.xlabel("Zimmer")
plt.ylabel("Preis (Tsd. Euro)")
plt.title("Lineare Regression mittels Gradientenabstieg")
plt.legend()
plt.show()

print("Geschätzte Parameter: w =", w, ", b =", b)

# 1 Warum StandardScaler?
#
# Gradientenabstieg funktioniert besser, wenn die Features ähnliche Größenordnungen haben.
#
# In unserem Fall:
#
# X = Anzahl Zimmer (3–7)
#
# y = Preis (200–400)
#
# Ohne Standardisierung könnte der Lernprozess instabil sein oder sehr langsam konvergieren.
#
# StandardScaler transformiert die Daten so, dass sie Mittelwert 0 und Standardabweichung 1 haben:
#
# Xscaled=X−mean(X)std(X)
# X
# scaled
#
# =
# std(X)
# X−mean(X)
# 2. Regressionsgerade auf Originalskala zurücktransformieren
#
# Unser Gradientenabstieg hat Parameter für standardisierte X-Werte berechnet:
# y=w⋅Xscaled+b
# Um die Gerade in den Originalwerten zu plotten oder die Steigung in Tsd. Euro pro Zimmer zu interpretieren, müssen wir die Transformation rückgängig machen:
#
# y=w⋅X−μXσX+b=wσXX+(b−wμXσX)
#
# μX= Mittelwert von X
#
# σX= Standardabweichung von X
# Mittelwert und Standardabweichung
# mu_X = scaler.mean_[0]
# sigma_X = scaler.scale_[0]
#
# # Rücktransformierte Parameter
# w_original = w / sigma_X
# b_original = b - (w * mu_X / sigma_X)
#
# print("Parameter auf Originalskala: w =", w_original, ", b =", b_original)
#
# # Vorhersage auf Originaldaten
# y_pred_original = w_original * X + b_original
#
# # Plot
# plt.scatter(X, y, color='red', label='Echte Daten')
# plt.plot(X, y_pred_original, color='blue', label='Regressionsgerade Originalskala')
# plt.xlabel("Zimmer")
# plt.ylabel("Preis (Tsd. Euro)")
# plt.title("Lineare Regression auf Originalskala")
# plt.legend()
# plt.show()#