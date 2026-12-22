# Détection de faux avis avec un GNN

Un modèle GraphSAGE classe des avis en **Real** (authentique) ou **Fake** (faux), et un tableau de bord affiche les résultats en temps réel.

## Installation

Il faut Python 3.11. Les commandes sont pour Windows, à lancer dans le dossier du projet.

1. Créer l'environnement et installer les bibliothèques :
   ```
   python -m venv .venv
   .venv\Scripts\python -m pip install -r requirements.txt
   ```
2. Ajouter le jeu de données : télécharger [YelpChi.zip](https://github.com/YingtongDou/CARE-GNN/blob/master/data/YelpChi.zip), le décompresser et placer `YelpChi.mat` dans le dossier du projet. Il est trop volumineux (208 Mo) pour être inclus ici.

## Lancer la démonstration

Le modèle est déjà entraîné (`model.pt`). Il faut deux terminaux :

1. Démarrer la plateforme, puis ouvrir http://localhost:8501 et attendre que le tableau de bord s'affiche :
   ```
   .venv\Scripts\python -m streamlit run app.py
   ```
2. Envoyer les 20 avis de démonstration, un toutes les 5 secondes :
   ```
   .venv\Scripts\python send_reviews.py
   ```

Pour aller plus vite, ajouter `--interval 1`. Avant de recommencer, cliquer sur « Réinitialiser » : un avis déjà reçu est refusé.

## Refaire les étapes (facultatif)

```
.venv\Scripts\python prepare_data.py
.venv\Scripts\python train_gnn.py
.venv\Scripts\python check_demo.py
```

- `prepare_data.py` garde le découpage existant et le vérifie.
- `train_gnn.py` prend environ 10 minutes sur un ordinateur sans carte graphique et remplace `model.pt` et `results.txt`.
- `check_demo.py` compare les prédictions aux vraies étiquettes des 20 avis.

## Résultats sur les 9 187 avis de test

| Modèle | AUC | Précision moyenne | F1 (fake) |
|---|---|---|---|
| GraphSAGE | 0,941 | 0,817 | **0,752** |
| Gradient boosting sans graphe | **0,948** | **0,828** | 0,740 |

Les deux modèles sont proches. GraphSAGE détecte environ 74 % des faux avis. Détails dans `results.txt`.

## Fichiers

| Fichier | Rôle |
|---|---|
| `prepare_data.py` | crée le découpage des données |
| `train_gnn.py` | entraîne et évalue le modèle |
| `predict.py` | contrôle et classe des avis |
| `receiver.py` | reçoit les avis envoyés à la plateforme |
| `app.py` | tableau de bord Streamlit |
| `send_reviews.py` | simule l'arrivée des avis |
| `check_demo.py` | vérifie les prédictions sur la démonstration |
| `data/` | découpage et avis de démonstration |
| `presentation_projet.docx` | présentation détaillée du projet |

## Limite

La plateforme classe uniquement des avis déjà présents dans le graphe YelpChi. Elle ne peut pas juger un nouveau texte.
