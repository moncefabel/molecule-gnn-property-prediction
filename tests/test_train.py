"""Smoke test : l'entraînement doit tourner sans erreur sur un petit
sous-échantillon (20 molécules, 1 epoch). Ne vérifie pas la qualité des
métriques, seulement que le pipeline s'exécute de bout en bout."""

from src.train import train


def test_training_smoke_run():
    metrics, splits = train(
        epochs=1,
        seed=42,
        limit=20,
        patience=1,
        batch_size=4,
        save_outputs=False,
    )

    assert "gnn" in metrics
    for split_name in ("train", "val", "test"):
        for metric_name in ("rmse", "mae", "r2"):
            assert metric_name in metrics["gnn"][split_name]

    train_graphs, val_graphs, test_graphs = splits
    assert len(train_graphs) + len(val_graphs) + len(test_graphs) == 20
