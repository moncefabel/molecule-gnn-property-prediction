"""Convertit des SMILES en graphes moléculaires (torch_geometric.data.Data) via RDKit.

Features atomiques (par nœud) :
  - numéro atomique (one-hot, éléments courants + "autre")
  - degré (one-hot, 0 à 5)
  - charge formelle (valeur brute)
  - hybridation (one-hot : SP, SP2, SP3, SP3D, SP3D2, autre)
  - aromaticité (binaire)
  - nombre d'hydrogènes portés (one-hot, 0 à 4)

Arêtes : une arête par liaison chimique (graphe non orienté, donc chaque liaison
produit deux entrées dans edge_index, une dans chaque sens).
"""

import argparse
from pathlib import Path

import pandas as pd
import torch
from rdkit import Chem
from torch_geometric.data import Data

# Éléments les plus fréquents dans des jeux de données de petites molécules
# (dont ESOL). Tout autre élément tombe dans la case "autre".
ATOM_LIST = ["C", "N", "O", "F", "P", "S", "Cl", "Br", "I"]
DEGREE_LIST = [0, 1, 2, 3, 4, 5]
NUM_H_LIST = [0, 1, 2, 3, 4]
HYBRIDIZATION_LIST = [
    Chem.HybridizationType.SP,
    Chem.HybridizationType.SP2,
    Chem.HybridizationType.SP3,
    Chem.HybridizationType.SP3D,
    Chem.HybridizationType.SP3D2,
]

# Chaque one-hot ci-dessous réserve une colonne supplémentaire pour les
# valeurs hors liste (cf. _one_hot), d'où le "+1" systématique.
NUM_ATOM_FEATURES = (
    (len(ATOM_LIST) + 1)  # numéro atomique
    + (len(DEGREE_LIST) + 1)  # degré
    + 1  # charge formelle (valeur brute, pas one-hot)
    + (len(HYBRIDIZATION_LIST) + 1)  # hybridation
    + 1  # aromaticité (binaire)
    + (len(NUM_H_LIST) + 1)  # nombre d'hydrogènes portés
)


def _one_hot(value, choices) -> list:
    """One-hot encoding avec une case supplémentaire pour les valeurs hors liste."""
    encoding = [0.0] * (len(choices) + 1)
    if value in choices:
        encoding[choices.index(value)] = 1.0
    else:
        encoding[-1] = 1.0
    return encoding


def atom_features(atom: Chem.Atom) -> list:
    """Construit le vecteur de features pour un atome RDKit."""
    features = []
    features += _one_hot(atom.GetSymbol(), ATOM_LIST)
    features += _one_hot(min(atom.GetDegree(), max(DEGREE_LIST)), DEGREE_LIST)
    features.append(float(atom.GetFormalCharge()))
    features += _one_hot(atom.GetHybridization(), HYBRIDIZATION_LIST)
    features.append(1.0 if atom.GetIsAromatic() else 0.0)
    features += _one_hot(min(atom.GetTotalNumHs(), max(NUM_H_LIST)), NUM_H_LIST)
    return features


def smiles_to_graph(smiles: str, target: float = None) -> Data:
    """Convertit un SMILES en objet torch_geometric.data.Data.

    Lève une ValueError si RDKit ne parvient pas à parser le SMILES.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"SMILES invalide : {smiles!r}")

    node_features = [atom_features(atom) for atom in mol.GetAtoms()]
    x = torch.tensor(node_features, dtype=torch.float)

    edge_indices = []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        edge_indices.append((i, j))
        edge_indices.append((j, i))

    if edge_indices:
        edge_index = torch.tensor(edge_indices, dtype=torch.long).t().contiguous()
    else:
        # Molécule à un seul atome (pas de liaison) : graphe sans arêtes.
        edge_index = torch.empty((2, 0), dtype=torch.long)

    data = Data(x=x, edge_index=edge_index)
    data.smiles = smiles
    if target is not None:
        data.y = torch.tensor([target], dtype=torch.float)
    return data


def dataset_to_graphs(
    csv_path: Path,
    smiles_col: str = "smiles",
    target_col: str = "measured log solubility in mols per litre",
) -> list:
    """Charge le CSV ESOL et convertit chaque molécule en graphe PyG.

    Les SMILES que RDKit ne parvient pas à parser sont ignorés (avec un
    avertissement), afin que le pipeline reste robuste sans jamais fabriquer
    de données.
    """
    df = pd.read_csv(csv_path)
    graphs = []
    skipped = 0
    for _, row in df.iterrows():
        try:
            graphs.append(smiles_to_graph(row[smiles_col], row[target_col]))
        except ValueError:
            skipped += 1
    if skipped:
        print(f"Attention : {skipped} SMILES n'ont pas pu être parsés et ont été ignorés.")
    return graphs


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convertit le CSV ESOL en graphes PyG et affiche des statistiques"
    )
    parser.add_argument(
        "--csv",
        type=str,
        default=str(Path(__file__).parent.parent / "data" / "delaney-processed.csv"),
    )
    args = parser.parse_args()

    graphs = dataset_to_graphs(Path(args.csv))
    print(f"{len(graphs)} graphes construits.")
    print(f"Dimension des features atomiques : {graphs[0].x.shape[1]}")
    n_nodes = [g.num_nodes for g in graphs]
    print(f"Nombre de nœuds : min={min(n_nodes)}, max={max(n_nodes)}, moyenne={sum(n_nodes)/len(n_nodes):.1f}")


if __name__ == "__main__":
    main()
