"""Entraîne le GNN sur ESOL : split train/val/test (80/10/10), early stopping
sur la loss de validation, sauvegarde des métriques et du checkpoint.
"""

import argparse
import json
from pathlib import Path

import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from torch_geometric.loader import DataLoader

from src.featurize import dataset_to_graphs
from src.model import MoleculeGNN

ROOT = Path(__file__).parent.parent


def split_dataset(graphs: list, seed: int = 42):
    """Split 80/10/10 (train/val/test), déterministe via seed."""
    train_val, test = train_test_split(graphs, test_size=0.10, random_state=seed)
    train, val = train_test_split(train_val, test_size=1 / 9, random_state=seed)
    # 1/9 de 90% = 10% de l'ensemble total -> 80/10/10 exact
    return train, val, test


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    preds, targets = [], []
    total_loss = 0.0
    n = 0
    for batch in loader:
        batch = batch.to(device)
        out = model(batch.x, batch.edge_index, batch.batch)
        loss = torch.nn.functional.mse_loss(out, batch.y, reduction="sum")
        total_loss += loss.item()
        n += batch.num_graphs
        preds.extend(out.cpu().tolist())
        targets.extend(batch.y.cpu().tolist())
    return total_loss / n, preds, targets


def compute_metrics(preds, targets) -> dict:
    rmse = mean_squared_error(targets, preds) ** 0.5
    mae = mean_absolute_error(targets, preds)
    r2 = r2_score(targets, preds)
    return {"rmse": rmse, "mae": mae, "r2": r2}


def train(
    epochs: int = 200,
    seed: int = 42,
    lr: float = 1e-3,
    hidden_dim: int = 64,
    num_layers: int = 3,
    batch_size: int = 32,
    patience: int = 20,
    csv_path: Path = ROOT / "data" / "delaney-processed.csv",
    output_dir: Path = ROOT / "results",
    limit: int = None,
    save_outputs: bool = True,
):
    """Entraîne le GNN. Si `limit` est fourni, ne garde que les `limit` premières
    molécules (utile pour des smoke tests rapides, pas pour un vrai entraînement)."""
    torch.manual_seed(seed)
    device = torch.device("cpu")

    graphs = dataset_to_graphs(csv_path)
    if limit is not None:
        graphs = graphs[:limit]
    train_graphs, val_graphs, test_graphs = split_dataset(graphs, seed=seed)
    print(f"Split : train={len(train_graphs)}, val={len(val_graphs)}, test={len(test_graphs)}")

    train_loader = DataLoader(train_graphs, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_graphs, batch_size=batch_size)
    test_loader = DataLoader(test_graphs, batch_size=batch_size)

    num_node_features = graphs[0].x.shape[1]
    model = MoleculeGNN(num_node_features, hidden_dim=hidden_dim, num_layers=num_layers).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val_loss = float("inf")
    best_state = None
    epochs_without_improvement = 0
    history = []

    if save_outputs:
        output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "gnn_checkpoint.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            out = model(batch.x, batch.edge_index, batch.batch)
            loss = torch.nn.functional.mse_loss(out, batch.y)
            loss.backward()
            optimizer.step()

        train_loss, _, _ = evaluate(model, train_loader, device)
        val_loss, _, _ = evaluate(model, val_loader, device)
        history.append({"epoch": epoch, "train_mse": train_loss, "val_mse": val_loss})

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epoch % 10 == 0 or epoch == 1:
            print(f"Epoch {epoch:03d} | train MSE={train_loss:.4f} | val MSE={val_loss:.4f}")

        if epochs_without_improvement >= patience:
            print(f"Early stopping à l'epoch {epoch} (pas d'amélioration depuis {patience} epochs).")
            break

    model.load_state_dict(best_state)

    train_loss, train_preds, train_targets = evaluate(model, train_loader, device)
    val_loss, val_preds, val_targets = evaluate(model, val_loader, device)
    test_loss, test_preds, test_targets = evaluate(model, test_loader, device)

    metrics = {
        "gnn": {
            "train": compute_metrics(train_preds, train_targets),
            "val": compute_metrics(val_preds, val_targets),
            "test": compute_metrics(test_preds, test_targets),
            "best_val_mse": best_val_loss,
            "epochs_trained": len(history),
        }
    }

    if save_outputs:
        torch.save(best_state, checkpoint_path)

        metrics_path = output_dir / "metrics.json"
        if metrics_path.exists():
            existing = json.loads(metrics_path.read_text())
            existing.update(metrics)
            metrics = existing
        metrics_path.write_text(json.dumps(metrics, indent=2))

        print(f"\nCheckpoint sauvegardé : {checkpoint_path}")
        print(f"Métriques sauvegardées : {metrics_path}")
        print(f"Test set -> RMSE={metrics['gnn']['test']['rmse']:.4f} | "
              f"MAE={metrics['gnn']['test']['mae']:.4f} | R²={metrics['gnn']['test']['r2']:.4f}")

    return metrics, (train_graphs, val_graphs, test_graphs)


def main():
    parser = argparse.ArgumentParser(description="Entraîne le GNN sur ESOL")
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--num-layers", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--patience", type=int, default=20)
    args = parser.parse_args()

    train(
        epochs=args.epochs,
        seed=args.seed,
        lr=args.lr,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        batch_size=args.batch_size,
        patience=args.patience,
    )


if __name__ == "__main__":
    main()
