"""Rohdaten von Kaggle holen, falls kein Zugriff auf das DVC-Remote besteht (öffentlich, ohne Login)."""
import shutil
from pathlib import Path

import kagglehub

from common import ROOT, load_params

DATASET = "automarketapicom/european-used-car-market-dataset-100k-listings"


def main():
    target = ROOT / load_params()["data"]["raw"]
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(Path(kagglehub.dataset_download(DATASET)) / target.name, target)
    print("gespeichert:", target, "\nPrüfen mit: uv run dvc status (Hash muss zur .dvc-Datei passen)")


if __name__ == "__main__":
    main()
