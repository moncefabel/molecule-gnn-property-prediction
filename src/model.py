"""GNN minimal pour la régression de propriété moléculaire.

Architecture : plusieurs couches GINConv (Graph Isomorphism Network),
suivies d'un global mean pooling puis d'une tête MLP qui produit une
valeur scalaire (la propriété prédite, ex : log-solubilité).

GIN est choisi plutôt que GCN car il est théoriquement plus expressif
(il distingue plus de structures de graphes), tout en restant simple à
implémenter avec torch_geometric.
"""

import torch
import torch.nn.functional as F
from torch.nn import BatchNorm1d, Linear, ReLU, Sequential
from torch_geometric.nn import GINConv, global_mean_pool


class MoleculeGNN(torch.nn.Module):
    def __init__(
        self,
        num_node_features: int,
        hidden_dim: int = 64,
        num_layers: int = 3,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.dropout = dropout

        self.convs = torch.nn.ModuleList()
        self.batch_norms = torch.nn.ModuleList()

        in_dim = num_node_features
        for _ in range(num_layers):
            mlp = Sequential(
                Linear(in_dim, hidden_dim),
                ReLU(),
                Linear(hidden_dim, hidden_dim),
            )
            self.convs.append(GINConv(mlp))
            self.batch_norms.append(BatchNorm1d(hidden_dim))
            in_dim = hidden_dim

        # Tête MLP de régression : pooling -> scalaire
        self.head = Sequential(
            Linear(hidden_dim, hidden_dim),
            ReLU(),
            Linear(hidden_dim, 1),
        )

    def forward(self, x, edge_index, batch):
        for conv, bn in zip(self.convs, self.batch_norms):
            x = conv(x, edge_index)
            x = bn(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        x = global_mean_pool(x, batch)  # [num_graphs, hidden_dim]
        out = self.head(x)  # [num_graphs, 1]
        return out.squeeze(-1)


if __name__ == "__main__":
    # Petit test manuel : forward pass sur un batch aléatoire.
    from torch_geometric.data import Batch, Data

    num_node_features = 31
    graphs = [
        Data(
            x=torch.randn(5, num_node_features),
            edge_index=torch.tensor([[0, 1, 1, 2], [1, 0, 2, 1]], dtype=torch.long),
        ),
        Data(
            x=torch.randn(3, num_node_features),
            edge_index=torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
        ),
    ]
    batch = Batch.from_data_list(graphs)

    model = MoleculeGNN(num_node_features=num_node_features)
    out = model(batch.x, batch.edge_index, batch.batch)
    print(f"Sortie forward pass : {out.shape} -> {out}")
