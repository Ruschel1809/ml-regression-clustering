import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

# Seed für Reproduzierbarkeit
np.random.seed(42)

# Anzahl der Datensätze
n = 100

# Fiktive Daten generieren
data = pd.DataFrame({
    'CRIM': np.random.uniform(0, 10, n),       # Kriminalitätsrate 0-10
    'ZN': np.random.uniform(0, 100, n),        # Anteil Landparzellen
    'INDUS': np.random.uniform(0, 30, n),      # Anteil nicht-Einzelhandel
    'NOX': np.random.uniform(0.3, 0.8, n),     # Stickstoffmonoxid-Konzentration
    'RM': np.random.uniform(3, 9, n),          # Zimmeranzahl
    'AGE': np.random.uniform(0, 100, n),       # Anteil alte Eigenheime
    'DIS': np.random.uniform(1, 12, n),        # Entfernung zu Arbeitsvermittlungen
    'RAD': np.random.randint(1, 25, n),        # Zugänglichkeit
    'TAX': np.random.uniform(200, 700, n),     # Grundsteuer
    'PTRATIO': np.random.uniform(12, 22, n)    # Schüler-Lehrer-Verhältnis
})

data.head()

# Korrelationsmatrix berechnen
corr_matrix = data.corr()
print(corr_matrix)

# Heatmap erstellen
# annot=True → zeigt die Korrelationswerte in der Heatmap
# cmap='coolwarm' → Farbschema, Rot = negativ, Blau = positiv
plt.figure(figsize=(10, 8))
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Korrelationsmatrix der Wohnverhältnisse")
plt.show()