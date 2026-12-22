# Fake review detection with a GNN

## Goal
1. Train a GraphSAGE model that classifies reviews as real (0) or fake (1).
2. Build a live platform that receives reviews one by one and classifies each one as Real or Fake.

## Dataset
- File: `YelpChi.mat`. Each node is a review with 32 numeric features. There is no review text.
- Relations: `net_rur` (same user), `net_rtr` (same product, same month), `net_rsr` (same product, same rating).
- Expected: 45,954 reviews, about 14.5% fake. Stop and tell us if this does not match.

## Data split (do this first, once, with seed 42)
1. **Demo set: 20 random reviews**, stratified to keep the dataset's proportions (about 17 real, 3 fake).
   Remove them from the dataset before anything else.
   - `data/demo_reviews.csv`: `review_id` and the 32 features. NO label column.
   - `data/demo_labels.csv`: `review_id` and the true label. Used only to check the demo at the end.
2. **Remaining 45,934 reviews**: stratified split, 80% train and 20% test.
   - Take 10% of the train part as validation, to choose the best epoch and the decision threshold.
3. Save all the review IDs in `data/splits.json`. Every script loads this file and never makes its own split.

`review_id` is the row index of the review in `YelpChi.mat`.

## Rules against data leakage
- The demo reviews are never used for training, validation, test, scaling or tuning.
- Training sees only train reviews and the links between them.
- The scaler is fitted on train reviews only.
- Test labels are used only for the final evaluation, never to improve the model.
- Demo and test reviews join the graph only at prediction time, without their labels.

## Model
- GraphSAGE, 2 layers, one weight matrix per relation. Start from `train_gnn.py` and adapt it to `data/splits.json`.
- Compensate for class imbalance in the loss.
- Compare with gradient boosting without the graph, on the same split.
- Metrics: AUC, average precision, F1 of the fake class, confusion matrix. Never accuracy alone.
- Save the weights, scaler and threshold in `model.pt`, and the printed results in `results.txt`.

## Platform (live dashboard, Streamlit)
- `send_reviews.py` simulates new reviews: it sends one review every 5 seconds, in JSON, to `http://localhost:8502`. By default it sends the 20 demo reviews, in a fixed random order (seed 42), without labels.
- `receiver.py` runs inside the platform and listens on port 8502 (this computer only). It starts when the page is first opened.
- Each review is checked: columns present, numeric values, known `review_id`, not already received. An invalid or repeated review is refused with a clear error and not counted.
- It uses `review_id` to find the review's links in the graph, takes the features from the received review, and runs the saved model. It never retrains.
- The dashboard (`app.py`) refreshes itself every second and shows:
  - key figures: total reviews received, real, fake, percentage of fake, reviews per minute, average analysis time;
  - live graphs (Altair, dark theme like Grafana): fake probability of each review with the threshold, total per class, percentage of fake over time compared with the dataset (14.5%), distribution of the probabilities, and links of the latest review in the graph;
  - real-time events, newest first: time, `review_id`, **Real** or **Fake**, and the probability of being fake;
  - a button to download the results as CSV, and a button to reset.
- Colors: Real is always blue and Fake always orange (readable by color-blind people).
- The received reviews are kept in memory only: they are lost when the platform stops.
- It never reads `demo_labels.csv` or shows true labels.
- Load the model and graph once, with caching.
- Interface text in French.

To run it, use two terminals:
1. `.venv\Scripts\python -m streamlit run app.py`, then open http://localhost:8501
2. `.venv\Scripts\python send_reviews.py`

## Files
- `prepare_data.py`: creates the demo set and the split
- `train_gnn.py`: trains and evaluates
- `predict.py`: prediction function shared by the platform and the checks
- `receiver.py`: receives the reviews sent to the platform and classifies them
- `app.py`: the platform (live dashboard)
- `send_reviews.py`: sends one review to the platform every 5 seconds
- `check_demo.py`: compares predictions on the 20 demo reviews with `demo_labels.csv`

## How to work
- Do one step at a time and run the code before saying it works.
- Never invent results: report only what the code printed.
- 20 reviews are only a demonstration. The real performance is the score on the 20% test set.
- Do not pick different demo reviews because the model gets some wrong.
- Keep the code simple and commented: we must explain it to a jury.