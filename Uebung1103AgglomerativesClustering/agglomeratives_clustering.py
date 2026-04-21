# a) Importieren der benötigten Bibliotheken
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram, linkage, fcluster


# b) Synthetischen Datensatz erzeugen
X, y = make_blobs(n_samples=300, centers=3, random_state=42)

# c) Agglomeratives Clustering anwenden
clustering = AgglomerativeClustering(n_clusters=3)
labels = clustering.fit_predict(X)

# d) Clusterzentren berechnen (durch Mittelwert der Punkte im Cluster)
centers = np.array([X[labels == i].mean(axis=0) for i in range(3)])

# e) Visualisierung
plt.figure(figsize=(8, 6))
colors = ['red', 'green', 'blue']

for i, color in enumerate(colors):
    cluster_points = X[labels == i]
    plt.scatter(cluster_points[:, 0], cluster_points[:, 1], s=30, color=color, label=f'Cluster {i+1}')
    plt.scatter(centers[i, 0], centers[i, 1], color='black', marker='*', s=200)

plt.title('Agglomeratives Clustering (3 Cluster)')
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.legend()
plt.show()

#Matplotlib kennt viele Markerformen — hier sind einige nützliche Beispiele:
#
# Marker	Beschreibung	Beispiel
# 'o'	Kreis	🔵
# '^'	Dreieck (oben)	🔺
# 's'	Quadrat	⬛
# 'D'	Raute	🔷
# 'P'	Plus gefüllt	✚
# 'X'	Kreuz gefüllt	✖
# '*'	Stern	⭐

# Dendogramm
# a) Datensatz erzeugen
X, y = make_blobs(n_samples=50, centers=3, random_state=42)

# b) Hierarchisches Clustering durchführen
Z = linkage(X, method='ward')  # 'ward' minimiert die Varianz innerhalb der Cluster

# c) Dendrogramm zeichnen
plt.figure(figsize=(10, 5))
dendrogram(Z)
plt.title('Dendrogramm des agglomerativen Clusterings')
plt.xlabel('Datenpunkte')
plt.ylabel('Distanz')
plt.show()

# Dendogramm und Cluster nebeneinander
# a) Datensatz erzeugen
X, y_true = make_blobs(n_samples=100, centers=3, random_state=42)

# b) Hierarchisches Clustering
Z = linkage(X, method='ward')

# c) Cluster-Zuordnung für 3 Cluster
labels = fcluster(Z, t=3, criterion='maxclust') - 1  # -1, damit Labels bei 0 starten

# d) Zentren der Cluster berechnen
centers = np.array([X[labels == i].mean(axis=0) for i in range(3)])

# e) Plot: Dendrogramm und Clusterpunkte nebeneinander
fig, axs = plt.subplots(1, 2, figsize=(14, 5))

# Dendrogramm
dendrogram(Z, ax=axs[0])
axs[0].set_title('Dendrogramm')
axs[0].set_xlabel('Datenpunkte')
axs[0].set_ylabel('Distanz')

# Clusterpunkte
colors = ['red', 'green', 'blue']
for i, color in enumerate(colors):
    cluster_points = X[labels == i]
    axs[1].scatter(cluster_points[:, 0], cluster_points[:, 1], s=30, color=color, label=f'Cluster {i+1}')
    axs[1].scatter(centers[i, 0], centers[i, 1], color='black', marker='*', s=200)
axs[1].set_title('Agglomeratives Clustering')
axs[1].set_xlabel('Feature 1')
axs[1].set_ylabel('Feature 2')
axs[1].legend()

plt.tight_layout()
plt.show()

