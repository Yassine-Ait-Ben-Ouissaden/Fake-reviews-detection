"""Compare the predictions on the 20 demo reviews with their true labels.

20 reviews are only a demonstration: the real performance is the score
on the test set, in results.txt.
"""
import pandas as pd

from predict import ROOT, load_resources, predict


def main():
    # 1. Predict without the labels, exactly as the platform does
    res = load_resources()
    result = predict(pd.read_csv(ROOT / "data" / "demo_reviews.csv"), res)

    # 2. Only now read the true labels, and match them by review_id
    truth = pd.read_csv(ROOT / "data" / "demo_labels.csv")
    result = result.merge(truth, on="review_id", validate="one_to_one")
    result["truth"] = result.pop("label").map({0: "Real", 1: "Fake"})
    result["correct"] = (result["prediction"] == result["truth"]).map(
        {True: "yes", False: "NO"})

    print(f"Decision threshold: {res['threshold']:.3f}\n")
    print(result.to_string(index=False, float_format="%.3f"))
    print(f"\nCorrect: {(result['correct'] == 'yes').sum()} / {len(result)}")
    for label in ("Real", "Fake"):
        part = result[result["truth"] == label]
        print(f"  {label}: {(part['correct'] == 'yes').sum()} / {len(part)} found")


if __name__ == "__main__":
    main()
