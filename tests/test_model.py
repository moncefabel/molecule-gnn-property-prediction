"""Vérifie que le forward pass du GNN produit la bonne forme de sortie."""

import torch
from torch_geometric.data import Batch, Data

from src.model import MoleculeGNN


def _make_batch(num_node_features: int, sizes: list) -> Batch:
    graphs = []
    for n in sizes:
        edges = [[i, i + 1] for i in range(n - 1)] + [[i + 1, i] for i in range(n - 1)]
        edge_index = (
            torch.tensor(edges, dtype=torch.long).t().contiguous()
            if edges
            else torch.empty((2, 0), dtype=torch.long)
        )
        graphs.append(Data(x=torch.randn(n, num_node_features), edge_index=edge_index))
    return Batch.from_data_list(graphs)


def test_forward_output_shape_matches_batch_size():
    num_node_features = 31
    batch = _make_batch(num_node_features, sizes=[4, 6, 2])

    model = MoleculeGNN(num_node_features=num_node_features, hidden_dim=16, num_layers=3)
    out = model(batch.x, batch.edge_index, batch.batch)

    assert out.shape == (3,)
    assert torch.isfinite(out).all()


def test_forward_single_graph():
    num_node_features = 31
    batch = _make_batch(num_node_features, sizes=[5])

    model = MoleculeGNN(num_node_features=num_node_features, hidden_dim=8, num_layers=2)
    out = model(batch.x, batch.edge_index, batch.batch)

    assert out.shape == (1,)


def test_variable_num_layers():
    num_node_features = 31
    batch = _make_batch(num_node_features, sizes=[3, 3])

    model = MoleculeGNN(num_node_features=num_node_features, hidden_dim=16, num_layers=4)
    out = model(batch.x, batch.edge_index, batch.batch)

    assert out.shape == (2,)
    assert len(model.convs) == 4
