"""Receives the reviews sent to the platform and classifies them.

A small HTTP server runs in the background, inside the platform (app.py).
send_reviews.py sends one review at a time, in JSON, to http://localhost:8502.
The classified reviews are kept in memory, and the dashboard displays them.
"""
import json
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pandas as pd

from predict import load_resources, predict

PORT = 8502
MAX_BYTES = 100_000  # a review is about 1 KB, anything huge is refused


class ReviewStore:
    """The model, and the list of the reviews classified so far."""

    def __init__(self):
        self.resources = load_resources()
        self.events = []
        # Number of links of every review, for each of the 3 relations
        self.links = [a.crow_indices().diff().numpy() for a in self.resources["adjs"]]
        self.lock = threading.Lock()  # one review at a time

    def add(self, review):
        """Classify one review (a dictionary). Returns (HTTP code, answer)."""
        with self.lock:
            start = time.perf_counter()
            try:
                result = predict(pd.DataFrame([review]), self.resources).iloc[0]
            except (ValueError, TypeError) as error:
                return 400, {"error": f"Avis invalide. {error}"}
            duration_ms = 1000 * (time.perf_counter() - start)
            review_id = int(result["review_id"])
            # The same review is never counted twice in the statistics
            if any(e["review_id"] == review_id for e in self.events):
                return 409, {"error": f"Avis {review_id} déjà reçu."}
            event = {
                "time": datetime.now().isoformat(timespec="milliseconds"),
                "review_id": review_id,
                "prediction": str(result["prediction"]),
                "proba_fake": round(float(result["proba_fake"]), 4),
                "duration_ms": round(duration_ms),
                "links": [int(n[review_id]) for n in self.links],
            }
            self.events.append(event)
            return 200, event

    def list_events(self):
        with self.lock:
            return list(self.events)

    def clear(self):
        with self.lock:
            self.events.clear()


class Server(ThreadingHTTPServer):
    allow_reuse_address = False  # on Windows, True would let two servers share the port
    daemon_threads = True


def start_receiver():
    """Load the model and start listening. Called only once by the platform."""
    store = ReviewStore()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            size = int(self.headers.get("Content-Length") or 0)
            if self.headers.get_content_type() != "application/json" or size > MAX_BYTES:
                return self.answer(400, {"error": "Un avis au format JSON est attendu."})
            try:
                review = json.loads(self.rfile.read(size))
            except ValueError:
                review = None
            if not isinstance(review, dict):
                return self.answer(400, {"error": "Un avis au format JSON est attendu."})
            self.answer(*store.add(review))

        def answer(self, code, content):
            body = json.dumps(content).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass  # keep the terminal quiet

    # "localhost" only: other computers cannot send reviews
    server = Server(("127.0.0.1", PORT), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return store
