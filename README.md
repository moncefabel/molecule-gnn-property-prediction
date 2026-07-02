# molecule-gnn-property-prediction

Prototype de recherche personnel : prédiction d'une propriété physico-chimique
de petites molécules (solubilité aqueuse) à partir de leur structure SMILES,
en comparant un GNN (PyTorch Geometric) à une baseline classique
(Random Forest sur fingerprints de Morgan).

## Contexte et objectif

Ce projet est un exercice d'apprentissage personnel réalisé en préparation
d'une **candidature de thèse CIFRE sur les modèles de fondation multimodaux
pour la découverte de polymères**. Il ne prétend pas démontrer une expertise
déjà acquise sur le sujet, mais sert à :

- me familiariser concrètement avec la représentation de molécules sous
  forme de graphes et l'entraînement de GNNs (PyTorch Geometric) ;
- comparer honnêtement cette approche à une baseline classique reconnue en
  chémoinformatique (fingerprints + modèle d'ensemble d'arbres) ;
- poser les bases méthodologiques (featurisation, split, métriques,
  reproductibilité) qui seront réutilisées et étendues vers des données de
  polymères dans le cadre de la thèse visée.

Le lien avec le sujet de thèse est **prospectif** : ESOL est un jeu de
petites molécules organiques, pas de polymères. Voir la section
[Limites](#limites-honnêtes) et [Perspectives](#perspectives) ci-dessous.

## Dataset

[ESOL (Delaney, 2004)](https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/delaney-processed.csv) :
1128 molécules organiques avec leur solubilité aqueuse mesurée
(`measured log solubility in mols per litre`), à partir de leur SMILES.

## Structure du projet

```
molecule-gnn-property-prediction/
├── data/
│   └── download.py          # télécharge et sauvegarde le CSV ESOL localement
├── src/
│   ├── featurize.py         # SMILES -> torch_geometric.data.Data (RDKit)
│   ├── model.py             # GNN : GINConv x3, global mean pool, tête MLP
│   ├── train.py              # split 80/10/10 (seed=42), entraînement, early stopping
│   └── baseline_rf.py        # Morgan fingerprints + RandomForestRegressor
├── tests/                    # tests unitaires (pytest)
├── notebooks/
│   └── analysis.ipynb        # scatter pred vs réel, molécules les plus mal prédites
└── results/
    ├── metrics.json           # RMSE / MAE / R² du GNN et de la baseline (mêmes splits)
    ├── gnn_checkpoint.pt       # poids du meilleur modèle GNN (early stopping)
    └── scatter_pred_vs_true.png
```

## Installation

Le projet a été développé et testé avec un environnement **CPU-only**
(pas de GPU disponible sur la machine de développement). torch et
torch_geometric sont donc installés en version CPU — si vous avez un GPU
CUDA disponible, installez la version CUDA correspondante de PyTorch avant
`torch_geometric` pour bénéficier de l'accélération matérielle.

```bash
python3 -m venv .venv
source .venv/bin/activate

# torch doit être installé séparément en CPU-only via l'index PyTorch dédié
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.3.1

pip install -r requirements.txt
```

**Note de compatibilité numpy/rdkit** : les roues `rdkit` antérieures à la
série 2024.x ont été compilées contre l'ABI numpy 1.x et plantent
silencieusement (imports qui échouent avec des tracebacks numpy) si numpy 2.x
est installé. Ce projet épingle `rdkit==2024.9.6`, qui est compatible avec
numpy 2.x — ne pas downgrader numpy pour "corriger" ce problème, car
`scikit-learn`/`scipy` récents exigent numpy ≥ 2.0.

## Exécution

```bash
# 1. Télécharger le dataset
python data/download.py

# 2. (optionnel) Vérifier la featurisation
python src/featurize.py

# 3. Entraîner le GNN (split 80/10/10, early stopping, sauvegarde metrics.json + checkpoint)
python -m src.train --epochs 300 --patience 30 --seed 42

# 4. Entraîner et évaluer la baseline Random Forest (même split, même seed)
python -m src.baseline_rf --seed 42

# 5. Lancer les tests
pytest tests/ -v
```

Tous les scripts principaux acceptent des arguments CLI (`--epochs`, `--seed`,
`--hidden-dim`, `--n-estimators`, etc. — voir `--help` sur chaque script).

## Résultats (réels, test set, seed=42)

Split identique pour les deux modèles : 902 train / 113 val / 113 test
(80 % / 10 % / 10 %, seed=42).

| Modèle                          | RMSE   | MAE    | R²     |
|----------------------------------|--------|--------|--------|
| GNN (GINConv, 3 couches)         | 0.818  | 0.606  | 0.872  |
| Baseline (RF + Morgan FP)        | 1.198  | 0.929  | 0.725  |

Chiffres extraits de [`results/metrics.json`](results/metrics.json), issus
d'un entraînement réel (early stopping déclenché à l'epoch 134, aucune
métrique n'a été modifiée ou arrondie favorablement). Le GNN surpasse la
baseline sur ce jeu de données, ce qui est cohérent avec la littérature sur
ESOL — mais avec seulement 113 molécules dans le test set, ces chiffres
restent sensibles au split et ne doivent pas être sur-interprétés.

Voir `notebooks/analysis.ipynb` pour les scatter plots prédiction vs réel et
la liste des molécules les plus mal prédites par chaque modèle.

## Limites honnêtes

- **Pas de gestion de la polymérisation** : ce prototype travaille sur des
  SMILES classiques représentant des petites molécules figées, pas sur des
  notations de polymères comme **BigSMILES** (qui encodent la répétition de
  monomères, les points de branchement, la stochasticité de la chaîne). Un
  polymère n'est pas juste "une grosse molécule" — sa distribution de masse
  moléculaire, sa répétition structurale et son désordre configurationnel
  n'ont pas d'équivalent ici.
- **Dataset de petites molécules, pas de polymères** : ESOL (1128 molécules
  organiques) sert de banc d'essai méthodologique, pas de données de
  polymères réelles.
- **Featurisation atomique simple** : pas de features 3D (conformation),
  pas de features de liaison (type de liaison, conjugaison), pas de
  descripteurs globaux de la molécule.
- **Taille du test set** : 113 molécules seulement — les métriques ont une
  variance non négligeable d'un split à l'autre.
- **Un seul GNN, une seule baseline** : pas de comparaison à d'autres
  architectures (GAT, MPNN, transformers de graphes) ni à d'autres
  fingerprints (MACCS, RDKit descriptors).

## Perspectives

Ce prototype est une première étape méthodologique. Les extensions
naturelles vers le sujet de thèse visé (modèles de fondation multimodaux
pour la découverte de polymères) seraient :

- **BigSMILES** : adapter la featurisation pour parser et représenter des
  notations de polymères (unités répétées, points de branchement,
  terminaisons de chaîne) plutôt que des SMILES classiques.
- **PI1M** (Polymer Informatics 1 Million) ou des jeux de données similaires
  de polymères réels, en remplacement d'ESOL, pour entraîner sur des
  structures effectivement polymériques.
- **Modèles de fondation** : pré-entraînement auto-supervisé sur un grand
  corpus de structures (masquage d'atomes/sous-graphes, contrastif) avant
  fine-tuning sur des propriétés spécifiques, plutôt qu'un entraînement
  supervisé from-scratch comme ici.
- **Multimodalité** : combiner la structure (graphe/BigSMILES) avec d'autres
  modalités pertinentes pour les polymères (conditions de synthèse, données
  spectroscopiques, texte de littérature scientifique).

## Tests

```bash
pytest tests/ -v
```

- `test_featurize.py` : vérifie la featurisation SMILES -> graphe PyG
  (dimensions des features, nombre de nœuds/arêtes, gestion des SMILES
  invalides et des molécules à un seul atome).
- `test_model.py` : vérifie la forme de sortie du forward pass du GNN.
- `test_train.py` : smoke test d'entraînement sur un sous-échantillon de
  20 molécules (1 epoch), pour vérifier que le pipeline complet s'exécute
  sans erreur.
