"""Simulates new reviews: sends one review to the platform every 5 seconds.

Start the platform first and open its page, then run:
    .venv\\Scripts\\python send_reviews.py
By default it sends the 20 demo reviews (no true label is sent). Ctrl+C to stop.
"""
import argparse
import time
from pathlib import Path

import pandas as pd
import requests

URL = "http://127.0.0.1:8502"
DEMO = Path(__file__).parent / "data" / "demo_reviews.csv"


def send(review):
    """Send one review. If the platform is not ready, wait and try again."""
    while True:
        try:
            return requests.post(URL, json=review, timeout=30)
        except requests.exceptions.RequestException:
            print("Plateforme non disponible : lancez app.py et ouvrez la page. "
                  "Nouvel essai dans 5 s...", flush=True)
            time.sleep(5)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", default=DEMO, help="CSV of reviews to send")
    parser.add_argument("--interval", type=float, default=5, help="seconds between reviews")
    args = parser.parse_args()

    # The file is sorted by review_id: shuffle it (always the same order, seed 42)
    reviews = pd.read_csv(args.file).sample(frac=1, random_state=42).to_dict("records")
    for i, review in enumerate(reviews, start=1):
        start = time.monotonic()
        response = send(review)
        answer = response.json()
        if response.ok:
            text = f"{answer['prediction']} (proba fake : {answer['proba_fake']:.1%})"
        else:
            text = answer["error"]
        print(f"[{i}/{len(reviews)}] avis {review['review_id']} -> {text}", flush=True)
        if i < len(reviews):
            time.sleep(max(0, args.interval - (time.monotonic() - start)))
    print("Tous les avis ont été envoyés.")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nEnvoi arrêté.")
