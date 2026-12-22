"""Step 1: create the demo set and the train / validation / test split.

The split is made ONCE (seed 42) and saved in data/splits.json.
If that file already exists, the script does not touch it: it only
reloads the saved files, prints the report and checks them again.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat
from sklearn.model_selection import train_test_split

SEED = 42
N_REVIEWS = 45954
N_DEMO = 20
ROOT = Path(__file__).parent
DATA = ROOT / "data"
SPLITS = DATA / "splits.json"
DEMO_REVIEWS = DATA / "demo_reviews.csv"
DEMO_LABELS = DATA / "demo_labels.csv"


def check(ok, message):
    """Print the result of a check, and stop the script if it fails."""
    print(f"  [{'OK' if ok else 'FAILED'}] {message}")
    if not ok:
        raise SystemExit("Check failed, stopping.")


def load_dataset():
    mat = loadmat(ROOT / "YelpChi.mat")
    features = mat["features"].toarray()  # one row of 32 numbers per review
    labels = mat["label"].ravel()         # 0 = real, 1 = fake
    return features, labels


def create_split(features, labels):
    """Draw the parts. 'stratify' keeps the same % of fake in each part."""
    ids = np.arange(len(labels))  # review_id = row index in YelpChi.mat

    # 1. Take out the 20 demo reviews before anything else
    rest, demo = train_test_split(
        ids, test_size=N_DEMO, stratify=labels, random_state=SEED)
    # 2. Split the remaining reviews: 80% train, 20% test
    train_full, test = train_test_split(
        rest, test_size=0.20, stratify=labels[rest], random_state=SEED)
    # 3. Take 10% of the train part as validation
    train, val = train_test_split(
        train_full, test_size=0.10, stratify=labels[train_full], random_state=SEED)

    # IDs are sorted, so their order says nothing about the labels
    parts = {"train": train, "val": val, "test": test, "demo": demo}
    parts = {name: np.sort(p).tolist() for name, p in parts.items()}

    DATA.mkdir(exist_ok=True)
    demo = parts["demo"]
    table = pd.DataFrame(features[demo],
                         columns=[f"feature_{i}" for i in range(features.shape[1])])
    table.insert(0, "review_id", demo)
    table.to_csv(DEMO_REVIEWS, index=False)  # no label column
    pd.DataFrame({"review_id": demo, "label": labels[demo]}).to_csv(
        DEMO_LABELS, index=False)

    # splits.json is written last: if it exists, the step was completed
    SPLITS.write_text(json.dumps({"seed": SEED, **parts}))


def report(labels, parts):
    print(f"\n{'Part':<8}{'Reviews':>9}{'Real':>9}{'Fake':>9}{'% fake':>9}")
    for name, ids in [*parts.items(), ("TOTAL", sum(parts.values(), []))]:
        fake = int(labels[ids].sum())
        print(f"{name:<8}{len(ids):>9}{len(ids) - fake:>9}{fake:>9}"
              f"{100 * fake / len(ids):>8.2f}%")


def verify(features, labels, parts):
    """Check the files saved on disk, not the variables used to create them."""
    print("\nNo review is in two parts:")
    names = list(parts)
    for name in names:
        check(len(parts[name]) == len(set(parts[name])), f"{name}: no repeated ID")
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            common = len(set(parts[a]) & set(parts[b]))
            check(common == 0, f"{a} and {b}: {common} review(s) in common")
    all_ids = sum(parts.values(), [])
    check(len(all_ids) == len(set(all_ids)) == N_REVIEWS,
          f"{len(all_ids)} IDs in total, {len(set(all_ids))} distinct")
    check(set(all_ids) == set(range(N_REVIEWS)),
          "every review of the dataset is in exactly one part")

    print("\nDemo files:")
    reviews = pd.read_csv(DEMO_REVIEWS)
    truth = pd.read_csv(DEMO_LABELS)
    demo = parts["demo"]
    expected_columns = ["review_id"] + [f"feature_{i}" for i in range(32)]
    check(list(reviews.columns) == expected_columns,
          "demo_reviews.csv: review_id + 32 features, no label column")
    check(reviews["review_id"].tolist() == demo and truth["review_id"].tolist() == demo,
          "both files contain exactly the 20 demo IDs")
    check(np.array_equal(reviews.iloc[:, 1:].to_numpy(), features[demo]),
          "demo features are identical to YelpChi.mat")
    check(np.array_equal(truth["label"], labels[demo]),
          "demo labels are identical to YelpChi.mat")


def main():
    features, labels = load_dataset()
    print("Dataset:")
    check(features.shape == (N_REVIEWS, 32), f"{features.shape[0]} reviews, "
          f"{features.shape[1]} features")
    check(0.14 < labels.mean() < 0.15, f"{100 * labels.mean():.2f}% fake")

    if SPLITS.exists():
        print("\ndata/splits.json already exists: kept unchanged.")
    else:
        create_split(features, labels)
        print("\nSplit created and saved in data/.")

    saved = json.loads(SPLITS.read_text())
    parts = {name: saved[name] for name in ("train", "val", "test", "demo")}
    report(labels, parts)
    verify(features, labels, parts)


if __name__ == "__main__":
    main()
