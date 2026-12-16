"""Génère un jeu de données synthétique (aucune donnée réelle).

Le but est seulement de disposer d'un petit tableau (~200 lignes) avec :
- des variables continues, certaines très asymétriques,
- des variables catégorielles,
- une cible positive, asymétrique, qui dépend en partie du groupe.
"""
import numpy as np
import pandas as pd

rng = np.random.default_rng(42)
n = 200

# Variables catégorielles
g1 = rng.choice(["A", "B", "C"], size=n, p=[0.5, 0.3, 0.2])
g2 = rng.choice([0, 1, 2], size=n, p=[0.6, 0.25, 0.15])

# Variables continues
x1 = rng.normal(10, 2, n)
x2 = rng.normal(50, 15, n)
x3 = rng.uniform(0, 1, n)
x4 = rng.lognormal(mean=1.0, sigma=0.8, size=n)   # asymétrique
x5 = rng.lognormal(mean=2.0, sigma=0.6, size=n)   # asymétrique
x6 = rng.normal(0, 1, n)                          # sans effet sur la cible

# Cible : positive et asymétrique (modèle log-linéaire bruité)
effet_g1 = pd.Series(g1).map({"A": 0.0, "B": 0.8, "C": 1.5}).to_numpy()
log_y = (0.5 + effet_g1 + 0.25 * (x1 - 10) + 0.02 * (x2 - 50)
         + 0.6 * x3 + 0.3 * np.log(x4) - 0.4 * (g2 == 2)
         + rng.normal(0, 0.5, n))
y = 2 * np.exp(log_y)

donnees = pd.DataFrame({"g1": g1, "g2": g2, "x1": x1, "x2": x2, "x3": x3,
                        "x4": x4, "x5": x5, "x6": x6, "y": y}).round(3)
donnees.to_csv("data/donnees_synthetiques.csv", index=False)
print(donnees.shape)
print(donnees["y"].describe().round(2))
