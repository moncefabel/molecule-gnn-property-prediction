"""Télécharge le dataset ESOL (solubilité aqueuse) et le sauvegarde localement.

Source : DeepChem (https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/delaney-processed.csv)
Colonnes utiles : "smiles" et "measured log solubility in mols per litre".
"""

import argparse
from pathlib import Path

import requests

ESOL_URL = (
    "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/delaney-processed.csv"
)


def download_esol(output_path: Path, url: str = ESOL_URL) -> Path:
    """Télécharge le CSV ESOL et l'écrit sur disque. Retourne le chemin du fichier."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    response = requests.get(url, timeout=30)
    response.raise_for_status()

    output_path.write_bytes(response.content)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Télécharge le dataset ESOL")
    parser.add_argument(
        "--output",
        type=str,
        default=str(Path(__file__).parent / "delaney-processed.csv"),
        help="Chemin de sortie du CSV",
    )
    parser.add_argument("--url", type=str, default=ESOL_URL, help="URL source du CSV")
    args = parser.parse_args()

    output_path = Path(args.output)
    path = download_esol(output_path, args.url)
    print(f"Dataset téléchargé : {path} ({path.stat().st_size} octets)")


if __name__ == "__main__":
    main()
