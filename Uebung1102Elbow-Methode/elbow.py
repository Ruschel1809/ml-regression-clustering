# a) Bibliotheken importieren
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs


# Funktion zur Bestimmung des optimalen k
def find_optimal_k_elbow(max_k=10, random_state=42):
    """
    Bestimmt den optimalen k-Wert (Anzahl der Cluster) mithilfe der Elbow-Methode.

    Parameter:
        max_k (int): maximale Anzahl an Clustern, die getestet werden
        random_state (int): für Reproduzierbarkeit

    Gibt zurück:
        k_values (Liste): getestete Clusteranzahlen
        sse (Liste): Summe der quadrierten Abstände für jedes k
    """

    # a) Synthetische Daten erzeugen
    X, y = make_blobs(
        n_samples=300,  # 300 Punkte
        centers=3,  # 3 Cluster
        cluster_std=0.7,  # Streuung
        random_state=random_state
    )

    # b) SSE-Werte für verschiedene k berechnen
    sse = []
    k_values = range(1, max_k + 1)

    for k in k_values:
        kmeans = KMeans(n_clusters=k, random_state=random_state)
        kmeans.fit(X)
        sse.append(kmeans.inertia_)  # inertia_ = Summe der quadrierten Abstände (SSE)

    # c) Elbow-Plot
    plt.figure(figsize=(8, 5))
    plt.plot(k_values, sse, 'bo-', markersize=8)
    plt.title('Elbow-Methode zur Bestimmung des optimalen k')
    plt.xlabel('Anzahl der Cluster (k)')
    plt.ylabel('Summe der quadrierten Abstände (SSE)')
    plt.grid(True)
    plt.show()

    return k_values, sse


# Funktion aufrufen
k_values, sse = find_optimal_k_elbow()