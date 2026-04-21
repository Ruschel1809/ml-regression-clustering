from sklearn.datasets import make_blobs
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier

# Datensatz generieren
# 100 Punkte, 2 Merkmale, 2 Klassen
X, y = make_blobs(n_samples=100, n_features=2, centers=2, cluster_std=1.0, random_state=42)

# Punkte visualisieren
plt.scatter(X[y==0,0], X[y==0,1], color='r', label='Klasse 0')
plt.scatter(X[y==1,0], X[y==1,1], color='b', label='Klasse 1')
plt.legend()
plt.title("Synthetischer Datensatz")
plt.show()

# 2b) Trainings- und Testdaten splitten
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# 2c) KNN implementieren
k = 5
knn = KNeighborsClassifier(n_neighbors=k)

# 2d) Modell trainieren
knn.fit(X_train, y_train)

# Vorhersagen auf Testdaten
y_pred = knn.predict(X_test)

# Accuracy berechnen
from sklearn.metrics import accuracy_score
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy auf Testdaten: {accuracy:.2f}")

# Meshgrid für die Fläche erstellen
h = 0.1  # Schrittweite
x_min, x_max = X[:,0].min() - 1, X[:,0].max() + 1
y_min, y_max = X[:,1].min() - 1, X[:,1].max() + 1
xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                     np.arange(y_min, y_max, h))

# Vorhersagen für jedes Gitterpunkt
Z = knn.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

# Plotten
plt.contourf(xx, yy, Z, alpha=0.2, cmap=plt.cm.Paired)
plt.scatter(X_train[y_train==0,0], X_train[y_train==0,1], color='r', label='Train Klasse 0')
plt.scatter(X_train[y_train==1,0], X_train[y_train==1,1], color='b', label='Train Klasse 1')
plt.scatter(X_test[y_test==0,0], X_test[y_test==0,1], color='r', marker='x', label='Test Klasse 0')
plt.scatter(X_test[y_test==1,0], X_test[y_test==1,1], color='b', marker='x', label='Test Klasse 1')
plt.legend()
plt.title(f"KNN (k={k}) Entscheidungsgrenze")
plt.show()

# Erklärung der Visualisierung
#
# Farbige Fläche → vorhergesagte Klasse der Punkte in diesem Bereich.
#
# Punkte → Trainingsdaten (Kreise) und Testdaten (Kreuze).
#
# Du siehst wie KNN die Fläche lokal in der Nähe der Nachbarn klassifiziert.
#
# Je nach k wird die Grenze glatter oder unruhiger: kleiner k → unruhiger, großer k → glatter.