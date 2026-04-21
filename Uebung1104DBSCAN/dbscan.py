#einfach zum Einstieg
from sklearn.datasets import make_blobs
from sklearn.cluster import DBSCAN
import matplotlib.pyplot as plt
import numpy as np

# 3 Cluster, unterschiedliche Dichte
# make_blobs erzeugt Punkte, die um bestimmte Zentren herum normalverteilt sind.
# n_samples=100 → insgesamt 100 Punkte
#
# centers=[(0,0), (5,5)] → zwei Cluster-Zentren
#
# cluster_std=[0.5, 1.0] → Streuung der Punkte um die Zentren
# Rückgabe:
# X, y = make_blobs(...)
#
#     X → Array mit den Koordinaten der Punkte
#
#         Form: (n_samples, n_features)
#
#         Beispiel: (100, 2) für 2D-Punkte
#
#     y → Array mit den Cluster-Labels
#
#         Gibt an, zu welchem Zentrum jeder Punkt gehört (0, 1, 2, …)
#
#         Nützlich zum Prüfen von Algorithmen oder für Visualisierung
X1, _ = make_blobs(n_samples=100, centers=[(0,0)], cluster_std=0.3)
X2, _ = make_blobs(n_samples=100, centers=[(5,5)], cluster_std=1.0)
X3, _ = make_blobs(n_samples=100, centers=[(10,0)], cluster_std=2.0)
X = np.vstack((X1, X2, X3))

# Einfaches DBSCAN ausprobieren
db = DBSCAN(eps=0.8, min_samples=5)  # Parameter bewusst festgelegt
labels = db.fit_predict(X)

# Plotten
plt.scatter(X[:,0], X[:,1], c=labels)
plt.show()

# schrittweise zum verstehen:
# Datensatz erzeugen
#
# Wir nehmen drei Cluster mit unterschiedlichen Dichten (dicht, mittel und locker.):
from sklearn.datasets import make_blobs
import matplotlib.pyplot as plt

# 3 Cluster, unterschiedliche Dichte
X1, _ = make_blobs(n_samples=50, centers=[(0,0)], cluster_std=0.3)   # dicht
X2, _ = make_blobs(n_samples=50, centers=[(5,5)], cluster_std=1.0)   # mittel
X3, _ = make_blobs(n_samples=50, centers=[(10,0)], cluster_std=2.0)  # locker
X = np.vstack((X1, X2, X3))

plt.scatter(X[:,0], X[:,1])
plt.title("Datensatz mit 3 Clustern unterschiedlicher Dichte")

# DBSCAN anwenden
#
# Jetzt wenden wir DBSCAN mit festen Parametern an:
# Punkte mit labels == -1 sind Rauschen.
#
# Andere Zahlen (0,1,2,…) sind die Cluster.
from sklearn.cluster import DBSCAN

# DBSCAN Parameter
eps = 0.8          # wie weit ein Punkt schauen soll
min_samples = 5    # wie viele Punkte mindestens im eps-Radius

db = DBSCAN(eps=eps, min_samples=min_samples)
labels = db.fit_predict(X)  # -1 = Rauschen

# Ergebnis plotten:
plt.scatter(X[:,0], X[:,1], c=labels, cmap='tab10')
plt.title(f"DBSCAN Ergebnis (eps={eps}, min_samples={min_samples})")
plt.show()

# kompliziert
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import DBSCAN

# -------------------------
# 1. Datensatz generieren
# -------------------------
n_points = 100  # Punkte pro Gruppe

# Drei Cluster mit unterschiedlichen Standardabweichungen (Dichte)
X1, _ = make_blobs(n_samples=n_points, centers=[(0,0)], cluster_std=0.3)  # hohe Dichte
X2, _ = make_blobs(n_samples=n_points, centers=[(5,5)], cluster_std=1.0)  # mittlere Dichte
X3, _ = make_blobs(n_samples=n_points, centers=[(10,0)], cluster_std=2.0) # niedrige Dichte

# Alle Punkte zusammenführen
X = np.vstack((X1, X2, X3))

# -------------------------
# 2. DBSCAN anwenden
# -------------------------
# Experimentiere mit eps und min_samples
dbscan = DBSCAN(eps=0.8, min_samples=5)
labels = dbscan.fit_predict(X)

# -------------------------
# 3. Ergebnisse plotten
# -------------------------
plt.figure(figsize=(8,6))
unique_labels = set(labels)
colors = [plt.cm.tab10(each) for each in range(len(unique_labels))]

for k, col in zip(unique_labels, colors):
    if k == -1:
        # Rauschen -> schwarz
        col = [0, 0, 0, 1]

    class_member_mask = (labels == k)
    xy = X[class_member_mask]
    plt.scatter(xy[:,0], xy[:,1], c=[col], label=f'Cluster {k}' if k != -1 else 'Noise', s=50)

plt.title('DBSCAN Clustering mit unterschiedlichen Dichten')
plt.xlabel('X1')
plt.ylabel('X2')
plt.legend()
plt.show()

#eps: kleiner Wert → viele Punkte als Rauschen, große Werte → Cluster verschmelzen.

# min_samples: höhere Werte → mehr Punkte werden als Rauschen klassifiziert.
#
# Für deinen Datensatz:
#
# Hohe Dichte → kleiner eps ausreichend
#
# Niedrige Dichte → größerer eps nötig
#
# Tipp: Wenn du alle drei Cluster sinnvoll erfassen willst, musst du eventuell einen Mittelwert für eps wählen und akzeptieren, dass der dichteste Cluster evtl. etwas „zusammengequetscht“ wirkt.
#

# eps anpassen
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import DBSCAN

# -------------------------
# 1. Datensatz generieren
# -------------------------
n_points = 100

X1, _ = make_blobs(n_samples=n_points, centers=[(0,0)], cluster_std=0.3)  # hohe Dichte
X2, _ = make_blobs(n_samples=n_points, centers=[(5,5)], cluster_std=1.0)  # mittlere Dichte
X3, _ = make_blobs(n_samples=n_points, centers=[(10,0)], cluster_std=2.0) # niedrige Dichte

X = np.vstack((X1, X2, X3))

# -------------------------
# 2. DBSCAN nacheinander
# -------------------------
# DBSCAN für dichten Cluster
db1 = DBSCAN(eps=0.5, min_samples=5)
labels1 = db1.fit_predict(X)

# Punkte, die noch als Rauschen markiert wurden
noise_idx = np.where(labels1 == -1)[0]
X_noise = X[noise_idx]

# DBSCAN für mittlere Dichte
db2 = DBSCAN(eps=1.0, min_samples=5)
labels2 = db2.fit_predict(X_noise)

# Rauschen nach dem zweiten Schritt
noise_idx2 = noise_idx[np.where(labels2 == -1)[0]]

# DBSCAN für niedrige Dichte
X_noise2 = X[noise_idx2]
db3 = DBSCAN(eps=2.0, min_samples=5)
labels3 = db3.fit_predict(X_noise2)

# -------------------------
# 3. Labels zusammenführen
# -------------------------
final_labels = np.full(X.shape[0], -1)

# Schritt 1
mask1 = labels1 != -1
final_labels[mask1] = labels1[mask1]

# Schritt 2
mask2 = labels2 != -1
final_labels[noise_idx[mask2]] = labels2[mask2] + final_labels.max() + 1

# Schritt 3
mask3 = labels3 != -1
final_labels[noise_idx2[mask3]] = labels3[mask3] + final_labels.max() + 1

# -------------------------
# 4. Plotten
# -------------------------
plt.figure(figsize=(8,6))
unique_labels = set(final_labels)
colors = [plt.cm.tab10(each) for each in range(len(unique_labels))]

for k, col in zip(unique_labels, colors):
    if k == -1:
        col = [0, 0, 0, 1]  # Rauschen schwarz
    xy = X[final_labels == k]
    plt.scatter(xy[:,0], xy[:,1], c=[col], label=f'Cluster {k}' if k != -1 else 'Noise', s=50)

plt.title('DBSCAN mit unterschiedlichen Dichten')
plt.xlabel('X1')
plt.ylabel('X2')
plt.legend()
plt.show()

# eps vollautomatisch anpassen
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors

# -------------------------
# 1. Datensatz generieren
# -------------------------
n_points = 100

X1, _ = make_blobs(n_samples=n_points, centers=[(0,0)], cluster_std=0.3)
X2, _ = make_blobs(n_samples=n_points, centers=[(5,5)], cluster_std=1.0)
X3, _ = make_blobs(n_samples=n_points, centers=[(10,0)], cluster_std=2.0)

X = np.vstack((X1, X2, X3))

# -------------------------
# 2. Automatische eps-Schätzung
# -------------------------
def estimate_eps(X, min_samples):
    # Abstände zum min_samples-ten Nachbarn berechnen
    neigh = NearestNeighbors(n_neighbors=min_samples)
    neigh.fit(X)
    distances, _ = neigh.kneighbors(X)
    k_distances = np.sort(distances[:, -1])
    # eps als 90%-Perzentil des k-ten Nachbarn wählen (anpassbar)
    eps_est = np.percentile(k_distances, 90)
    return eps_est

# -------------------------
# 3. DBSCAN nacheinander anwenden
# -------------------------
final_labels = np.full(X.shape[0], -1)
current_label = 0
remaining_idx = np.arange(X.shape[0])
min_samples = 5

while len(remaining_idx) > 0:
    X_remaining = X[remaining_idx]
    eps = estimate_eps(X_remaining, min_samples)
    db = DBSCAN(eps=eps, min_samples=min_samples)
    labels = db.fit_predict(X_remaining)

    # Alle gefundenen Cluster (außer Rauschen) zu final_labels hinzufügen
    for lbl in set(labels):
        if lbl == -1:
            continue
        cluster_mask = labels == lbl
        final_labels[remaining_idx[cluster_mask]] = current_label
        current_label += 1

    # Neue verbleibende Punkte (Rauschen)
    remaining_idx = remaining_idx[labels == -1]

# -------------------------
# 4. Ergebnisse plotten
# -------------------------
plt.figure(figsize=(8,6))
unique_labels = set(final_labels)
colors = [plt.cm.tab10(each) for each in range(len(unique_labels))]

for k, col in zip(unique_labels, colors):
    if k == -1:
        col = [0, 0, 0, 1]  # Rauschen schwarz
    xy = X[final_labels == k]
    plt.scatter(xy[:,0], xy[:,1], c=[col], label=f'Cluster {k}' if k != -1 else 'Noise', s=50)

plt.title('Automatisches DBSCAN für unterschiedliche Dichten')
plt.xlabel('X1')
plt.ylabel('X2')
plt.legend()
plt.show()

#robuste Version, die alle drei Dichten zuverlässig erkennt.
# Die Idee:
#
# Berechne für jeden Punkt die Dichte über den Abstand zum k-ten Nachbarn (min_samples).
#
# Sortiere die Punkte absteigend nach Dichte (dichteste Punkte zuerst).
#
# Wende iterativ DBSCAN auf die verbleibenden Punkte an, wobei eps automatisch anhand der Dichte dieser Teilmenge gewählt wird.
#
# Führe die Labels korrekt zusammen, sodass jeder Cluster eine eindeutige Nummer hat.

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors

# -------------------------
# 1. Datensatz generieren
# -------------------------
n_points = 100

# Cluster mit unterschiedlicher Dichte
X1, _ = make_blobs(n_samples=n_points, centers=[(0, 0)], cluster_std=0.3)  # hohe Dichte
X2, _ = make_blobs(n_samples=n_points, centers=[(5, 5)], cluster_std=1.0)  # mittlere Dichte
X3, _ = make_blobs(n_samples=n_points, centers=[(10, 0)], cluster_std=2.0)  # niedrige Dichte

# Alles zusammenführen
X = np.vstack((X1, X2, X3))

# -------------------------
# 2. Parameter
# -------------------------
min_samples = 5
final_labels = np.full(X.shape[0], -1)  # alle Punkte zunächst als Rauschen markieren
current_label = 0
remaining_idx = np.arange(X.shape[0])

# -------------------------
# 3. Iteratives DBSCAN
# -------------------------
while len(remaining_idx) > 0:
    X_remaining = X[remaining_idx]

    # n_neighbors darf nicht größer als die Anzahl verbleibender Punkte sein
    k = min(min_samples, len(X_remaining))

    # k-Nachbar-Abstände berechnen
    neigh = NearestNeighbors(n_neighbors=k)
    neigh.fit(X_remaining)
    distances, _ = neigh.kneighbors(X_remaining)
    k_dist_subset = distances[:, -1]  # Abstand zum k-ten Nachbarn

    # eps automatisch aus 80%-Perzentil der k-Distanzen
    eps = np.percentile(k_dist_subset, 80)

    # DBSCAN auf die aktuelle Teilmenge anwenden
    db = DBSCAN(eps=eps, min_samples=min_samples)
    labels = db.fit_predict(X_remaining)
    # Prüfen, ob neue Cluster gefunden wurden
    if np.all(labels == -1):
        # Alle Punkte bleiben Rauschen -> Schleife abbrechen
        break

    # Gefundene Cluster in final_labels eintragen
    for lbl in set(labels):
        if lbl == -1:
            continue
        mask = labels == lbl
        final_labels[remaining_idx[mask]] = current_label
        current_label += 1

    # Übrig gebliebene Punkte (Rauschen) für nächste Iteration
    remaining_idx = remaining_idx[labels == -1]

# -------------------------
# 4. Ergebnis plotten
# -------------------------
plt.figure(figsize=(8, 6))
unique_labels = set(final_labels)
colors = [plt.cm.tab10(each) for each in range(len(unique_labels))]

for k, col in zip(unique_labels, colors):
    if k == -1:
        col = [0, 0, 0, 1]  # Rauschen schwarz
    xy = X[final_labels == k]
    plt.scatter(xy[:, 0], xy[:, 1], c=[col], label=f'Cluster {k}' if k != -1 else 'Noise', s=50)

plt.title('Automatisches DBSCAN für unterschiedliche Dichten (robust)')
plt.xlabel('X1')
plt.ylabel('X2')
plt.legend()
plt.show()