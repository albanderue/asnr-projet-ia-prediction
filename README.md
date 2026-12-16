# Projet IA pour l'ASNR : prédiction sur un petit jeu de données

Projet réalisé dans le cadre du pôle projet IA de CentraleSupélec, pour le client **ASNR**.
Objectif du projet : prédire une grandeur à partir d'un **petit tableau (environ 200 lignes)**, puis expliquer les prédictions.

> **À propos des données.** Les données du projet sont confidentielles et ne peuvent pas être publiées.
> Ce dépôt présente donc la **méthode** sur un jeu de données **synthétique** (`src/generate_data.py`), avec des variables anonymisées.
> Les chiffres affichés décrivent ce jeu fictif et ne disent rien des résultats du projet.

## Contenu du dépôt

Ce dépôt couvre ma partie du projet : exploration des données, protocole d'évaluation et premiers modèles.
Les autres modèles de prédiction du projet (réseaux de neurones, algorithmes génétiques) seront ajoutés ici.

| Étape | Contenu |
|---|---|
| Exploration | distribution de la cible, transformation `log(1 + y)`, comparaison par groupe, corrélations de Spearman |
| Préparation | encodage one-hot, `log(1 + x)` sur les variables asymétriques |
| ACP | projection 2D pour visualiser les groupes (exploration uniquement) |
| Protocole | découpage 80 / 20 stratifié, validation croisée à 5 plis |
| Modèles de référence | médiane globale, médiane par groupe |
| Ridge | modèle linéaire avec pénalité, réglage par `RidgeCV` |
| SVR + Optuna | recherche des réglages sur l'entraînement uniquement, jugement final unique sur le test |

Quelques choix de méthode, utiles quand les données sont rares :

- stratifier le découpage pour que les valeurs extrêmes soient présentes dans l'entraînement et dans le test ;
- fixer d'abord des **repères simples** (médianes, modèle linéaire) à battre avant un modèle plus complexe ;
- refaire la standardisation dans chaque pli (pipeline), pour éviter toute fuite d'information vers la validation ;
- garder le jeu de test pour un seul jugement final, et rappeler son manque de précision (40 lignes).

## Structure

```
.
├── data/donnees_synthetiques.csv
├── src/generate_data.py
├── notebooks/01_exploration_et_modeles.ipynb
├── requirements.txt
└── LICENSE
```

## Lancer le notebook

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 src/generate_data.py      # optionnel : régénère le CSV
jupyter notebook notebooks/
```

## Pistes pour la suite

Réseaux de neurones, régression symbolique (algorithmes génétiques), explicabilité avec SHAP, validation croisée répétée.
