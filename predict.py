"""Prediction function shared by the platform (app.py) and check_demo.py.

It never retrains and never reads the true labels.
Usage from the command line: python predict.py data/demo_reviews.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.io import loadmat

from train_gnn import GraphSAGE, mean_adj

ROOT = Path(__file__).parent
FEATURES = [f"feature_{i}" for i in range(32)]
COLUMNS = ["review_id"] + FEATURES


def load_resources():
    """Load the model and the graph. Slow, so do it only once."""
    saved = torch.load(ROOT / "model.pt", map_location="cpu")
    model = GraphSAGE(len(FEATURES), saved["hidden"], len(saved["relations"]))
    model.load_state_dict(saved["model"])
    model.eval()  # turns dropout off

    # The labels are in this file too, but we do not ask for them
    mat = loadmat(ROOT / "YelpChi.mat", variable_names=["features", *saved["relations"]])
    return {
        "model": model,
        "adjs": [mean_adj(mat[r]) for r in saved["relations"]],
        "features": mat["features"].toarray().astype(np.float32),
        "mean": saved["mean"].numpy(),
        "scale": saved["scale"].numpy(),
        "threshold": saved["seuil"],
    }


def check_file(df, n_reviews):
    """Return a clean table, or raise ValueError with a message for the user."""
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Colonnes manquantes : {', '.join(missing)}")
    if df.empty:
        raise ValueError("Le fichier ne contient aucun avis.")

    # Text and empty cells become NaN, so one test finds every bad value
    clean = df[COLUMNS].apply(pd.to_numeric, errors="coerce").astype(float)
    bad = [c for c in COLUMNS if not np.isfinite(clean[c]).all()]
    if bad:
        raise ValueError(f"Valeurs vides ou non numériques dans : {', '.join(bad)}")

    ids = clean["review_id"]
    unknown = ids[(ids % 1 != 0) | (ids < 0) | (ids >= n_reviews)]
    if len(unknown):
        raise ValueError("review_id inconnus : "
                         + ", ".join(f"{i:g}" for i in unknown[:10]))
    repeated = ids[ids.duplicated()].unique()
    if len(repeated):
        raise ValueError("review_id en double : "
                         + ", ".join(f"{i:.0f}" for i in repeated[:10]))
    clean["review_id"] = ids.astype(int)
    return clean


def predict(df, res):
    """Classify the reviews of a table. Returns review_id, prediction, proba_fake."""
    df = check_file(df, len(res["features"]))
    ids = df["review_id"].to_numpy()

    # The reviews to classify take their features from the file;
    # the other reviews of the graph (their neighbours) keep those of the dataset
    x = res["features"].copy()
    x[ids] = df[FEATURES].to_numpy(dtype=np.float32)
    x = ((x - res["mean"]) / res["scale"]).astype(np.float32)  # scaler fitted on train

    with torch.no_grad():
        logits = res["model"](torch.from_numpy(x), res["adjs"])
    proba = torch.sigmoid(logits).numpy()[ids]
    return pd.DataFrame({
        "review_id": ids,
        "prediction": np.where(proba >= res["threshold"], "Fake", "Real"),
        "proba_fake": proba,
    })


if __name__ == "__main__":
    print(predict(pd.read_csv(sys.argv[1]), load_resources()).to_string(index=False))
