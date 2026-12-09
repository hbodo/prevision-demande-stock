# Prévision de la demande et décision de réapprovisionnement
 
Projet personnel : prévoir les ventes quotidiennes d'un produit dans un magasin, puis utiliser cette prévision pour décider des commandes à l'aide d'un programme linéaire en nombres entiers (MILP), et évaluer ces décisions en euros sur une année réelle.
 
## Données
 
Jeu Kaggle *Store Item Demand Forecasting Challenge* (`train.csv`) : ventes quotidiennes de 50 produits dans 10 magasins, du 1er janvier 2013 au 31 décembre 2017, soit 913 000 lignes (date, magasin, produit, ventes).
 
Le fichier `test.csv` de Kaggle n'est pas utilisé : il ne contient pas les ventes, il ne permet donc ni d'évaluer une prévision ni de simuler une décision de commande.
 
Les données ne contiennent aucune information économique (prix, coûts, stocks). Les paramètres de la partie décision sont donc des hypothèses.
 
## Organisation
 
```
data/raw/            données brutes (non versionnées)
data/processed/      fichiers produits par les notebooks (non versionnés)
notebooks/
  01-exploration.ipynb
  02-validation-baseline.ipynb
  03-mesure.ipynb      évaluation sur 2017, produit previsions_2017.csv
  04-stock.ipynb           décision de commande et simulation sur 2017
src/
  data.py            chargement, découpage et construction des variables
```
 
Les notebooks présentent la démarche, `src/` contient le code réutilisé. Ils s'exécutent dans l'ordre : le notebook 4 lit le fichier de prévisions produit par le notebook 3.


## Installation et exécution

Le projet utilise [uv](https://docs.astral.sh/uv/) pour gérer l'environnement Python.

1. Installer les dépendances :

    ```
    uv sync
    ```

2. Télécharger `train.csv` depuis la page Kaggle de la compétition
[Store Item Demand Forecasting Challenge](https://www.kaggle.com/c/demand-forecasting-kernels-only/data)
(un compte Kaggle est nécessaire), et le placer dans `data/raw/`.

3. Exécuter les notebooks dans l'ordre :
- `01-exploration.ipynb`
- `02-validation-baseline.ipynb`
- `03-mesure.ipynb` : produit `data/processed/previsions_2017.csv`
- `04-stock.ipynb` : lit ce fichier

Le noyau à utiliser est celui de l'environnement du projet (`.venv`).

   
## Plan
 
1. Exploration de la série 
2. Prévision déterministe 
3. Décision de commande déterministe (MILP)
 
Le projet porte sur une seule série : le produit 4 du magasin 3.
 
## Étape 1 — Exploration
 
- Les 500 séries (10 magasins × 50 produits) sont complètes : 1826 jours chacune, sans doublon ni valeur manquante.
- Une seule vente à 0 sur 913 000 lignes (magasin 6, produit 4). Les données ne permettent pas d'en connaître la raison ; elle est conservée.
- L'année 2017 est mise de côté avant l'analyse de la série, qui porte donc sur 2013-2016.
 
Pour le produit 4 du magasin 3 :
 
- **Tendance** à la hausse : de 21 à 27 ventes par jour en moyenne entre 2013 et 2016.
- **Saisonnalité annuelle** : creux en hiver, pic en été. L'écart entre les mois représente environ 20 % du niveau chaque année.
- **Effet du jour de la semaine** : hausse progressive du lundi (19,5) au dimanche (29,3). Profil stable d'une année à l'autre.
- Les deux saisonnalités sont proportionnelles au niveau des ventes.
- L'autocorrélation montre des cycles de 7 et 365 jours, et un lien entre les ventes d'un jour et celles des jours précédents.
 
## Étape 2 — Prévision
 
**Horizon de prévision : 14 jours.** Hypothèse de réapprovisionnement court ; elle impose de n'utiliser que des ventes passées d'au moins 14 jours.
 
**Validation.**
 
- Test : 2017, utilisé une seule fois, à la fin.
- Choix du modèle : validation croisée chronologique (`TimeSeriesSplit`, 3 plis) sur 2013-2016, chaque pli de validation couvrant une année.
- Mesure : erreur absolue moyenne (MAE), en ventes par jour.
 
**Baseline** : la vente du même jour, un an plus tôt (décalage de 365 jours).
 
**Variables construites** :
 
| Variable | Rôle |
|---|---|
| `jour` | jour de la semaine (0 à 6) |
| `cpt_jour` | nombre de jours depuis le 1er janvier 2013 (tendance) |
| `sin_an`, `cos_an` | position dans l'année, sous forme d'une vague de période 365,25 jours |
| `retard_14` | ventes 14 jours plus tôt |
 
L'encodage sinus / cosinus remplace le jour de l'année brut : une régression linéaire ne peut pas représenter un pic en été avec une variable qui va de 1 à 366.
 
Effet des variables sur la régression linéaire (MAE en validation croisée) :
 
| Variables | MAE |
|---|---|
| jour, jour de l'année, compteur | 5,86 |
| + sinus / cosinus à la place du jour de l'année | 4,64 |
| + retard de 14 jours | 4,55 |
 
Comparaison des modèles, avec toutes les variables (colonnes mises à l'échelle) :
 
| Modèle | MAE moyenne |
|---|---|
| Lasso (`alpha = 0,1`) | 4,43 |
| Ridge | 4,54 |
| Régression linéaire | 4,55 |
| HistGradientBoosting | 4,59 |
| Baseline | 6,53 |
 
**Modèle retenu : Lasso, `alpha = 0,1`**, précédé d'une mise à l'échelle des variables. Le réglage d'`alpha` n'apporte pas de gain : les scores varient peu entre 0,03 et 0,3. Les écarts entre modèles restent faibles et viennent surtout du premier pli.
 
**Résultat sur 2017** : MAE de 7,34 contre 5,65 pour la baseline, soit 36 % d'erreur en moins.
 
Rapportée au niveau des ventes, l'erreur du modèle est stable : environ 17 % en validation comme en test.
 
## Étape 3 — Décision de commande
 
### Hypothèses
 
Non calibrées sur un magasin réel, choisies pour rendre les arbitrages visibles :
 
| Paramètre | Valeur |
|---|---|
| Prix d'achat / prix de vente | 10 € / 15 € |
| Coût d'une vente perdue | 5 € (marge perdue, vente non reportée) |
| Coût de possession | 0,05 € par unité et par nuit |
| Coût fixe de commande | 20 € |
| Délai de livraison | 2 jours |
| Stock de départ | 60 unités |
| Capacité de stockage | aucune limite |
 
Avec ces valeurs, la quantité économique de commande vaut environ 150 unités, soit une commande tous les 5 jours environ.
 
### Modèle
 
Sur un horizon de 14 jours, le MILP minimise la somme des coûts fixes de commande, des coûts de possession et des coûts de ventes perdues. Variables par jour : quantité commandée (entière), décision de commander (binaire), stock du soir, ventes perdues. Contraintes : bilan de stock avec livraison deux jours après la commande, ventes perdues bornées par la demande prévue, et liaison entre quantité commandée et décision de commander (contrainte « grand M »).
 
Le modèle a été construit par étapes (sans délai, puis avec délai, puis avec ventes perdues) et testé en faisant varier le coût d'une vente perdue (5 €, 1 €, 0 €) : les décisions évoluent comme attendu. Solveur : HiGHS, appelé depuis PuLP.
 
### Horizon glissant
 
Chaque jour de 2017, le MILP planifie les commandes des 14 jours suivants à partir de la prévision. Seule la commande du jour est appliquée. La journée est ensuite simulée avec les **ventes réelles** : livraison, ventes servies dans la limite du stock, ventes perdues, stock du soir. Le calcul recommence le lendemain. Aucune commande n'est en cours au 1er janvier ; l'horizon raccourcit en fin d'année.
 
La même procédure est appliquée avec la prévision du modèle et avec celle de la baseline.
 
### Résultats sur 2017
 
| | Prévision du modèle | Baseline |
|---|---|---|
| Commandes | 67 (1 340 €) | 71 (1 420 €) |
| Ventes perdues | 38 (190 €) | 218 (1 090 €) |
| Stockage | 1 389 € | 1 231 € |
| **Coût total** | **2 919 €** | **3 741 €** |
| Part de la demande servie | 99,6 % | 97,9 % |
 
Avec la prévision du modèle, le coût est inférieur de 22 %. Le gain vient presque entièrement des ventes perdues. La baseline recopie 2016 et sous-estime la demande de 2017 : elle garde un peu moins de stock, mais manque plus souvent de produits.
 
Il reste 38 ventes perdues. Le MILP suppose que les ventes seront égales aux prévisions : il planifie de vider le stock juste avant chaque livraison, sans réserve. Les jours où la demande réelle dépasse la prévision, il manque des produits. C'est l'objet du prolongement 5.
 
## Outils
 
Python, pandas, NumPy, Matplotlib, scikit-learn. PuLP et HiGHS (`highspy`) pour l'optimisation.
 
## Utilisation de l'IA générative
 
J'ai utilisé un assistant d'IA générative (Claude) comme tuteur et relecteur au long du projet.
 
**Ce que l'IA a apporté :**
 
- des explications sur des notions que je découvrais : validation chronologique, fuite de données, encodage cyclique, autocorrélation, contrainte « grand M », horizon glissant, politiques de réapprovisionnement ;
- la relecture de mon code et de mes textes, en signalant les erreurs sans les corriger à ma place ;
- la proposition des hypothèses économiques de l'étape 3, que le jeu de données ne fournit pas ;
- une première version de ce README, que j'ai relue et complétée.
 
**Ce que j'ai fait :** l'exploration des données, les choix de modélisation (série étudiée, horizon de 14 jours, année 2017 mise de côté, encodage par sinus et cosinus, modèle retenu, abandon de la transformation logarithmique), la formulation du MILP, l'écriture de la simulation sur 2017, l'exécution de tout le code et la vérification des résultats.
 
L'IA s'est parfois trompée (versions de bibliothèques, interprétation de certains résultats) : chaque résultat présenté ici vient de l'exécution du code.
 