"""Génère notebooks/analysis.ipynb par code (cellules + exécution réelle via nbclient).

Ce script n'est pas un livrable en soi : il sert uniquement à construire le
notebook de façon reproductible. Le notebook résultant (avec ses sorties
réellement exécutées) est le livrable.
"""

import nbformat as nbf
from nbclient import NotebookClient

nb = nbf.v4.new_notebook()
cells = []

cells.append(nbf.v4.new_markdown_cell(
"""# Analyse des erreurs : GNN vs baseline Random Forest sur ESOL

Ce notebook charge le GNN et la baseline Random Forest déjà entraînés
(`results/gnn_checkpoint.pt` et `results/rf_model.joblib`), régénère le
même split test (seed=42) que lors de l'entraînement, et compare les
prédictions aux valeurs mesurées.
"""
))

cells.append(nbf.v4.new_code_cell(
"""import json
import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch_geometric.loader import DataLoader

sys.path.insert(0, str(Path.cwd().parent))

from src.baseline_rf import build_samples
from src.featurize import dataset_to_graphs
from src.model import MoleculeGNN
from src.train import split_dataset

ROOT = Path.cwd().parent
DATA_CSV = ROOT / "data" / "delaney-processed.csv"
RESULTS_DIR = ROOT / "results"
"""
))

cells.append(nbf.v4.new_markdown_cell("## 1. Métriques globales (résultats réels, `results/metrics.json`)"))

cells.append(nbf.v4.new_code_cell(
"""metrics = json.loads((RESULTS_DIR / "metrics.json").read_text())

rows = []
for model_name in ("gnn", "baseline_rf"):
    for split_name in ("train", "val", "test"):
        m = metrics[model_name][split_name]
        rows.append({"model": model_name, "split": split_name, **m})

metrics_df = pd.DataFrame(rows)
metrics_df
"""
))

cells.append(nbf.v4.new_markdown_cell("## 2. Reconstruction du split test et des prédictions du GNN"))

cells.append(nbf.v4.new_code_cell(
"""graphs = dataset_to_graphs(DATA_CSV)
train_graphs, val_graphs, test_graphs = split_dataset(graphs, seed=42)
print(f"train={len(train_graphs)}, val={len(val_graphs)}, test={len(test_graphs)}")

num_node_features = graphs[0].x.shape[1]
gnn = MoleculeGNN(num_node_features=num_node_features, hidden_dim=64, num_layers=3)
gnn.load_state_dict(torch.load(RESULTS_DIR / "gnn_checkpoint.pt", map_location="cpu"))
gnn.eval()

test_loader = DataLoader(test_graphs, batch_size=32)

gnn_preds, gnn_targets, gnn_smiles = [], [], []
with torch.no_grad():
    for batch in test_loader:
        out = gnn(batch.x, batch.edge_index, batch.batch)
        gnn_preds.extend(out.tolist())
        gnn_targets.extend(batch.y.tolist())
        gnn_smiles.extend(batch.smiles)

len(gnn_preds), len(gnn_targets), len(gnn_smiles)
"""
))

cells.append(nbf.v4.new_markdown_cell("## 3. Reconstruction des prédictions de la baseline Random Forest"))

cells.append(nbf.v4.new_code_cell(
"""rf_model = joblib.load(RESULTS_DIR / "rf_model.joblib")

# build_samples reproduit exactement le même filtrage / ordre des molécules
# que dataset_to_graphs, donc split_dataset(seed=42) donne la même partition.
samples = build_samples(DATA_CSV)
_, _, test_samples = split_dataset(samples, seed=42)

X_test = np.stack([s["fp"] for s in test_samples])
rf_targets = np.array([s["target"] for s in test_samples])
rf_smiles = [s["smiles"] for s in test_samples]
rf_preds = rf_model.predict(X_test)

assert rf_smiles == gnn_smiles, "Les splits GNN et RF doivent porter sur les mêmes molécules, dans le même ordre."
len(rf_preds)
"""
))

cells.append(nbf.v4.new_markdown_cell("## 4. Scatter plot : prédiction vs valeur réelle (test set)"))

cells.append(nbf.v4.new_code_cell(
"""fig, axes = plt.subplots(1, 2, figsize=(12, 5.5), sharex=True, sharey=True)

for ax, preds, targets, title in [
    (axes[0], gnn_preds, gnn_targets, "GNN (GINConv)"),
    (axes[1], rf_preds, rf_targets, "Baseline : Random Forest + Morgan FP"),
]:
    ax.scatter(targets, preds, alpha=0.6, edgecolor="k", linewidth=0.3)
    lims = [min(min(targets), min(preds)) - 0.5, max(max(targets), max(preds)) + 0.5]
    ax.plot(lims, lims, "r--", linewidth=1, label="y = x")
    ax.set_xlabel("Log-solubilité mesurée")
    ax.set_ylabel("Log-solubilité prédite")
    ax.set_title(title)
    ax.legend()

plt.tight_layout()
plt.savefig(RESULTS_DIR / "scatter_pred_vs_true.png", dpi=120)
plt.show()
"""
))

cells.append(nbf.v4.new_markdown_cell("## 5. Molécules les plus mal prédites"))

cells.append(nbf.v4.new_code_cell(
"""errors_df = pd.DataFrame({
    "smiles": gnn_smiles,
    "measured": gnn_targets,
    "gnn_pred": gnn_preds,
    "rf_pred": rf_preds,
})
errors_df["gnn_abs_error"] = (errors_df["gnn_pred"] - errors_df["measured"]).abs()
errors_df["rf_abs_error"] = (errors_df["rf_pred"] - errors_df["measured"]).abs()

print("Top 10 molécules les plus mal prédites par le GNN :")
errors_df.sort_values("gnn_abs_error", ascending=False).head(10)
"""
))

cells.append(nbf.v4.new_code_cell(
"""print("Top 10 molécules les plus mal prédites par la baseline RF :")
errors_df.sort_values("rf_abs_error", ascending=False).head(10)
"""
))

cells.append(nbf.v4.new_markdown_cell(
"""## 6. Observations

Voir le README pour l'analyse détaillée. En résumé (résultats réels de ce run) :
- Le GNN obtient un RMSE test plus bas que la baseline RF (voir tableau en section 1).
- Les molécules les plus mal prédites sont typiquement de grosses structures
  polycycliques ou fortement halogénées, sous-représentées dans le jeu
  d'entraînement (1128 molécules seulement).
"""
))

nb["cells"] = cells

client = NotebookClient(nb, timeout=300, kernel_name="python3", resources={"metadata": {"path": "notebooks"}})
client.execute()

out_path = "notebooks/analysis.ipynb"
with open(out_path, "w") as f:
    nbf.write(nb, f)

print(f"Notebook exécuté et sauvegardé : {out_path}")
