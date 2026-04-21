import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans

# a) Datensatz erstellen
X, y_true = make_blobs(
    n_samples=200,       # 200 Punkte
    n_features=2,        # 2 Dimensionen (x, y)
    centers=4,           # 4 Cluster-Zentren
    cluster_std=0.60,    # Streuung innerhalb der Cluster
    random_state=42      # Reproduzierbare Ergebnisse
)

# Daten visualisieren
plt.figure(figsize=(8, 6))
plt.scatter(X[:, 0], X[:, 1],
            c='white', edgecolor='black', marker='o', s=80)
plt.title("Zufällige Datenpunkte (make_blobs)")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.show()

# c) K-Means-Modell erstellen und anpassen
kmeans = KMeans(n_clusters=4, random_state=42)
kmeans.fit(X)

# Zugehörigkeit jedes Punkts zum Cluster
labels = kmeans.labels_

# Clusterzentren
centers = kmeans.cluster_centers_

# Cluster und Zentren visualisieren
plt.figure(figsize=(8, 6))
plt.scatter(X[:, 0], X[:, 1],
            c=labels, s=80, cmap='viridis', edgecolor='black', marker='o')
plt.scatter(centers[:, 0], centers[:, 1],
            c='red', marker='s', s=200, label='Cluster-Zentren')
plt.title("K-Means Clustering mit 4 Clustern")
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.legend()
plt.show()

sse = kmeans.inertia_
print(f"Summe der quadrierten Abweichungen (SSE): {sse:.2f}")