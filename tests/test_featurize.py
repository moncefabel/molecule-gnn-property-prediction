"""Vérifie que la featurisation SMILES -> graphe PyG produit des objets valides."""

import pytest
import torch

from src.featurize import (
    ATOM_LIST,
    DEGREE_LIST,
    HYBRIDIZATION_LIST,
    NUM_ATOM_FEATURES,
    smiles_to_graph,
)


def test_ethanol_graph_shape():
    """L'éthanol (CCO) a 3 atomes lourds (2 C, 1 O) et 2 liaisons."""
    data = smiles_to_graph("CCO", target=-0.77)

    assert data.x.shape == (3, NUM_ATOM_FEATURES)
    # 2 liaisons -> 4 entrées dans edge_index (graphe non orienté)
    assert data.edge_index.shape == (2, 4)
    assert data.y.item() == pytest.approx(-0.77)
    assert data.smiles == "CCO"


def test_benzene_graph_aromaticity():
    """Le benzène (c1ccccc1) a 6 atomes de carbone tous aromatiques."""
    data = smiles_to_graph("c1ccccc1")

    assert data.x.shape[0] == 6
    # 6 liaisons dans le cycle -> 12 entrées dans edge_index
    assert data.edge_index.shape == (2, 12)

    # La colonne d'aromaticité vient juste après : atome, degré, charge, hybridation.
    aromatic_col = (len(ATOM_LIST) + 1) + (len(DEGREE_LIST) + 1) + 1 + (len(HYBRIDIZATION_LIST) + 1)
    assert torch.all(data.x[:, aromatic_col] == 1.0)


def test_invalid_smiles_raises():
    try:
        smiles_to_graph("not_a_valid_smiles!!")
        assert False, "Une ValueError aurait dû être levée"
    except ValueError:
        pass


def test_single_atom_no_edges():
    """Un unique atome (ex : méthane simplifié en 'C') ne doit pas planter."""
    data = smiles_to_graph("C")
    assert data.x.shape[0] == 1
    assert data.edge_index.shape == (2, 0)
