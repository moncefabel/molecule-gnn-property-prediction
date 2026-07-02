"""Baseline classique : fingerprints de Morgan (RDKit) + RandomForestRegressor.

Utilise exactement le même split train/val/test que le GNN (même seed, même
fonction de split, appliquée dans le même ordre sur les mêmes molécules
valides), afin que la comparaison GNN vs baseline soit honnête.
"""

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from sklearn.ensemble import RandomForestRegressor

from src.featurize import dataset_to_graphs
from src.train import compute_metrics, split_dataset

ROOT = Path(__file__).parent.parent


def morgan_fingerprint(smiles: str, radius: int = 2, n_bits: int = 2048) -> np.ndarray:
    mol = Chem.MolFromSmiles(smiles)
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=n_bits)
    return generator.GetFingerprintAsNumPy(mol).astype(np.float32)


def build_samples(csv_path: Path, radius: int = 2, n_bits: int = 2048) -> list:
    """Construit la liste (fingerprint, target) dans le même ordre / avec le
    même filtrage des SMILES invalides que dataset_to_graphs, pour garantir
    un split identique à celui du GNN."""
    graphs = dataset_to_graphs(csv_path)
    samples = []
    for g in graphs:
        fp = morgan_fingerprint(g.smiles, radius=radius, n_bits=n_bits)
        samples.append({"fp": fp, "target": g.y.item(), "smiles": g.smiles})
    return samples


def train_baseline(
    csv_path: Path = ROOT / "data" / "delaney-processed.csv",
    seed: int = 42,
    n_estimators: int = 500,
    radius: int = 2,
    n_bits: int = 2048,
    output_dir: Path = ROOT / "results",
):
    samples = build_samples(csv_path, radius=radius, n_bits=n_bits)
    train, val, test = split_dataset(samples, seed=seed)
    print(f"Split : train={len(train)}, val={len(val)}, test={len(test)}")

    def to_xy(subset):
        X = np.stack([s["fp"] for s in subset])
        y = np.array([s["target"] for s in subset])
        return X, y

    X_train, y_train = to_xy(train)
    X_val, y_val = to_xy(val)
    X_test, y_test = to_xy(test)

    model = RandomForestRegressor(
        n_estimators=n_estimators, random_state=seed, n_jobs=-1
    )
    model.fit(X_train, y_train)

    metrics = {
        "baseline_rf": {
            "train": compute_metrics(model.predict(X_train), y_train),
            "val": compute_metrics(model.predict(X_val), y_val),
            "test": compute_metrics(model.predict(X_test), y_test),
            "n_estimators": n_estimators,
            "fingerprint_radius": radius,
            "fingerprint_bits": n_bits,
        }
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_dir / "rf_model.joblib")

    metrics_path = output_dir / "metrics.json"
    if metrics_path.exists():
        existing = json.loads(metrics_path.read_text())
        existing.update(metrics)
        metrics = existing
    metrics_path.write_text(json.dumps(metrics, indent=2))

    print(f"Métriques sauvegardées : {metrics_path}")
    test_m = metrics["baseline_rf"]["test"]
    print(f"Test set -> RMSE={test_m['rmse']:.4f} | MAE={test_m['mae']:.4f} | R²={test_m['r2']:.4f}")

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Baseline Random Forest sur fingerprints de Morgan")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-estimators", type=int, default=500)
    parser.add_argument("--radius", type=int, default=2)
    parser.add_argument("--n-bits", type=int, default=2048)
    args = parser.parse_args()

    train_baseline(
        seed=args.seed,
        n_estimators=args.n_estimators,
        radius=args.radius,
        n_bits=args.n_bits,
    )


if __name__ == "__main__":
    main()
